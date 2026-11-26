"""Run untrusted parser code in a separate, restricted Python process.

Generated (and stored) parsers are **never** imported or ``exec``-ed in the
host process. Each run starts a fresh interpreter (``python -I -B``) with an
empty environment and a temporary working directory, sends the code and the
inputs over stdin, and reads one JSON result back. Inside the child,
:mod:`parsemend._runner` applies resource limits, network isolation where the
OS allows it, an audit hook and restricted builtins before the candidate runs.

On macOS the child is additionally wrapped in ``sandbox-exec`` with a profile
that denies all network access, all file writes, process forking, and reads of
the user's home directory outside the Python installation.

See SECURITY.md for the full threat model and what is *not* protected.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import SandboxUnavailable
from .policy import DEFAULT_ALLOWED_IMPORTS

RUNNER = Path(__file__).with_name("_runner.py")


@dataclass(frozen=True)
class SandboxLimits:
    """Resource limits for one sandboxed run (all inputs together)."""

    timeout: float = 10.0
    """Wall-clock seconds before the process group is killed."""
    memory_mb: int = 512
    """Address-space limit. Enforced on Linux only (macOS ignores RLIMIT_AS)."""
    max_output_bytes: int = 16 * 1024 * 1024
    max_records: int = 100_000


@dataclass(frozen=True)
class InputOutcome:
    """What ``parse()`` did with one input."""

    ok: bool
    records: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class SandboxResult:
    """Result of running candidate code in the sandbox."""

    outcomes: list[InputOutcome]
    error: str | None = None
    """Process-level failure: timeout, crash, module body raised, bad output."""
    blocked: list[str] = field(default_factory=list)
    """Operations the audit hook denied (even if the candidate caught the error)."""
    stdout: str = ""
    duration: float = 0.0
    isolation: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and not self.blocked


def _macos_profile(read_allow: Iterable[str]) -> str:
    home = os.path.realpath(os.path.expanduser("~"))
    allows = "".join(f' (subpath "{_sb_escape(p)}")' for p in sorted(set(read_allow)))
    return (
        "(version 1)"
        "(allow default)"
        "(deny network*)"
        "(deny process-fork)"
        '(deny file-write* (require-not (literal "/dev/null")))'
        f'(deny file-read-data (subpath "{_sb_escape(home)}"))'
        f"(allow file-read-data{allows})"
    )


def _sb_escape(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def sandbox_capabilities() -> dict[str, str]:
    """Describe which isolation layers are available on this machine.

    Keys: ``process`` (always), ``rlimits``, ``network`` and ``filesystem``.
    Linux network isolation depends on unprivileged user namespaces, which some
    distributions and container runtimes disable; the runner reports what it
    actually got in :attr:`SandboxResult.isolation`.
    """
    caps = {"process": "subprocess (python -I -B, empty env, temp cwd, new session)"}
    if sys.platform == "darwin":
        sb = shutil.which("sandbox-exec")
        caps["rlimits"] = "cpu, fsize, nproc, core (no memory limit on macOS)"
        caps["network"] = "sandbox-exec deny network*" if sb else "audit hook only"
        caps["filesystem"] = (
            "sandbox-exec: no writes, no reads of $HOME outside Python" if sb else "audit hook only"
        )
    elif sys.platform.startswith("linux"):
        caps["rlimits"] = "cpu, address space, fsize, nproc, core"
        caps["network"] = "user+net namespace when permitted, else audit hook only"
        caps["filesystem"] = "audit hook only (reads limited to the Python installation)"
    else:
        caps["rlimits"] = "unavailable"
        caps["network"] = "audit hook only"
        caps["filesystem"] = "audit hook only"
    return caps


class Sandbox:
    """Runs parser code in a restricted subprocess.

    Args:
        limits: time, memory and output limits.
        allowed_imports: modules the candidate may import (see
            :data:`parsemend.policy.DEFAULT_ALLOWED_IMPORTS`).
        python: interpreter to use. Defaults to the current one, which must be
            able to import the allowed modules (e.g. ``bs4``).
        strict: if True, refuse to run unless OS-level network isolation is
            available (sandbox-exec on macOS; on Linux, checked per run).
    """

    def __init__(
        self,
        limits: SandboxLimits | None = None,
        allowed_imports: Iterable[str] = DEFAULT_ALLOWED_IMPORTS,
        python: str | None = None,
        strict: bool = False,
    ) -> None:
        self.limits = limits or SandboxLimits()
        self.allowed_imports = sorted(set(allowed_imports))
        self.python = python or sys.executable
        self.strict = strict
        if sys.platform == "win32" and strict:
            raise SandboxUnavailable("strict sandboxing is not supported on Windows")

    # ------------------------------------------------------------------ setup

    def command(self) -> list[str]:
        cmd = [self.python, "-I", "-B", str(RUNNER)]
        if sys.platform == "darwin":
            sb = shutil.which("sandbox-exec")
            if sb:
                return [sb, "-p", _macos_profile(self._read_roots()), *cmd]
            if self.strict:
                raise SandboxUnavailable("sandbox-exec not found; cannot isolate network")
        return cmd

    def _read_roots(self) -> list[str]:
        roots = {str(RUNNER.parent), sys.prefix, sys.base_prefix, sys.exec_prefix}
        roots.update(p for p in sys.path if p and os.path.isabs(p))
        roots.add(os.path.dirname(os.path.realpath(self.python)))
        return [os.path.realpath(r) for r in roots]

    def _request(self, code: str, inputs: Sequence[str], nonce: str) -> bytes:
        return json.dumps(
            {
                "nonce": nonce,
                "code": code,
                "inputs": list(inputs),
                "allowed_imports": self.allowed_imports,
                "entrypoint": "parse",
                "isolate_network": True,
                "limits": {
                    "cpu_seconds": max(1, int(self.limits.timeout)),
                    "memory_mb": self.limits.memory_mb,
                    "max_output_bytes": self.limits.max_output_bytes,
                    "max_records": self.limits.max_records,
                },
            }
        ).encode("utf-8")

    def _env(self) -> dict[str, str]:
        env = {"PATH": os.defpath, "LC_ALL": "C.UTF-8", "PYTHONUTF8": "1"}
        if sys.platform == "win32":  # the interpreter needs SYSTEMROOT to start
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "C:\\Windows")
        return env

    # -------------------------------------------------------------------- run

    def run(self, code: str, inputs: Sequence[str]) -> SandboxResult:
        """Run ``parse(raw)`` from ``code`` on every input, synchronously."""
        nonce = secrets.token_hex(16)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="parsemend-") as cwd:
            proc = subprocess.Popen(
                self.command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=self._env(),
                start_new_session=True,
                close_fds=True,
            )
            try:
                out, err = proc.communicate(self._request(code, inputs, nonce), self.limits.timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc.pid)
                proc.kill()
                proc.communicate()
                return SandboxResult(
                    outcomes=[],
                    error=f"timed out after {self.limits.timeout:g}s",
                    duration=time.monotonic() - start,
                )
        return self._finish(out, err, proc.returncode, nonce, len(inputs), time.monotonic() - start)

    async def arun(self, code: str, inputs: Sequence[str]) -> SandboxResult:
        """Async version of :meth:`run`."""
        nonce = secrets.token_hex(16)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="parsemend-") as cwd:
            proc = await asyncio.create_subprocess_exec(
                *self.command(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=self._env(),
                start_new_session=True,
                close_fds=True,
            )
            try:
                out, err = await asyncio.wait_for(
                    proc.communicate(self._request(code, inputs, nonce)), self.limits.timeout
                )
            except asyncio.TimeoutError:
                _kill_group(proc.pid)
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                return SandboxResult(
                    outcomes=[],
                    error=f"timed out after {self.limits.timeout:g}s",
                    duration=time.monotonic() - start,
                )
        rc = proc.returncode if proc.returncode is not None else -1
        return self._finish(out, err, rc, nonce, len(inputs), time.monotonic() - start)

    def _finish(
        self, out: bytes, err: bytes, returncode: int, nonce: str, n_inputs: int, duration: float
    ) -> SandboxResult:
        text = out.decode("utf-8", errors="replace")
        marker = text.rfind(nonce)
        if marker < 0:
            why = _describe_exit(returncode)
            tail = err.decode("utf-8", errors="replace").strip().splitlines()[-3:]
            detail = f"; stderr: {' | '.join(tail)}" if tail else ""
            return SandboxResult(outcomes=[], error=f"{why}{detail}", duration=duration)
        try:
            data = json.loads(text[marker + len(nonce) :])
        except json.JSONDecodeError as e:
            return SandboxResult(
                outcomes=[], error=f"unreadable sandbox output: {e}", duration=duration
            )
        outcomes = [
            InputOutcome(ok=True, records=item["records"])
            if item.get("ok")
            else InputOutcome(ok=False, error=item.get("error", "unknown error"))
            for item in data.get("inputs", [])
        ]
        error = data.get("fatal")
        if error is None and len(outcomes) != n_inputs:
            error = f"sandbox returned {len(outcomes)} results for {n_inputs} inputs"
        isolation = {"network": data.get("network", "unknown"), "limits": data.get("limits", {})}
        if sys.platform == "darwin" and self.command()[0].endswith("sandbox-exec"):
            isolation["network"] = "sandbox-exec"
        if self.strict and isolation["network"] not in ("sandbox-exec", "namespace"):
            error = error or f"strict mode: network isolation unavailable ({isolation['network']})"
        return SandboxResult(
            outcomes=outcomes,
            error=error,
            blocked=list(data.get("blocked", [])),
            stdout=data.get("stdout", ""),
            duration=duration,
            isolation=isolation,
        )


def _kill_group(pid: int) -> None:
    if sys.platform == "win32":
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)


def _describe_exit(returncode: int) -> str:
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = str(-returncode)
        hints = {
            "SIGXCPU": " (CPU time limit)",
            "SIGKILL": " (killed; possibly the memory limit)",
            "SIGSEGV": " (crashed)",
        }
        return f"sandbox process died with {name}{hints.get(name, '')}"
    return f"sandbox process exited with code {returncode} without a result"
