"""Sandbox child process. Runs one untrusted parser against a list of inputs.

This file is executed as a *script* by :mod:`parsemend.sandbox`::

    python -I -B _runner.py   < request.json   > nonce + result.json

It must stay self-contained (stdlib only, no ``parsemend`` imports): ``-I``
keeps the script's directory, the working directory, ``PYTHONPATH`` and user
site-packages off ``sys.path``.

Order of operations matters:

1. read the request from stdin;
2. pre-import the allow-listed modules and warm up their lazy imports, while
   file access is still possible;
3. drop privileges: rlimits (CPU, address space, file size, processes, core
   dumps), and on Linux a fresh user + network namespace when the kernel
   allows unprivileged namespaces;
4. install an audit hook (PEP 578) that denies file opens outside the Python
   installation, sockets, subprocesses, ctypes, frame introspection and so on.
   Audit hooks cannot be removed once installed;
5. execute the candidate with a reduced ``__builtins__`` and an import function
   that only admits allow-listed modules;
6. call ``parse(raw)`` on every input, convert results to plain JSON, and write
   ``nonce + json`` to the real stdout. The nonce is never visible to the
   candidate, so it cannot forge a result by printing.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import sys
from collections.abc import Callable
from typing import Any

CANDIDATE_FILENAME = "<candidate>"

SAFE_BUILTIN_DENY = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
    "copyright",
    "credits",
    "license",
    "__import__",
    "__loader__",
    "__spec__",
}

# Audit events that are always denied once the hook is armed. A prefix ending in
# "." matches every event in that family.
DENIED_EVENT_PREFIXES = (
    "os.",
    "subprocess.",
    "socket.",
    "ctypes.",
    "shutil.",
    "winreg.",
    "msvcrt.",
    "_winapi.",
    "marshal.",
    "pickle.",
    "urllib.",
    "http.client.",
    "ftplib.",
    "smtplib.",
    "poplib.",
    "imaplib.",
    "nntplib.",
    "telnetlib.",
    "webbrowser.",
    "mmap.",
    "fcntl.",
    "signal.",
    "resource.",
    "sqlite3.",
    "pty.",
    "syslog.",
    "tempfile.",
    "glob.",
    "cpython.",
    "gc.get_",
    "sys._current_frames",
    "sys._current_exceptions",
    "sys.settrace",
    "sys.setprofile",
    "sys.monitoring",
    "object.__getattr__",
    "object.__setattr__",
    "object.__delattr__",
    "function.__new__",
    "code.__new__",
    "builtins.input",
    "exec",
    "compile",
    "import",
)

# Stdlib modules that allowed code may import lazily (codecs, date parsing).
SAFE_LAZY_IMPORTS = ("encodings.", "_strptime", "unicodedata", "_datetime", "_decimal", "_json")

LINUX_CLONE_NEWUSER = 0x10000000
LINUX_CLONE_NEWNET = 0x40000000


def module_allowed(module: str, allowed: list[str]) -> bool:
    # Keep in sync with parsemend.policy.module_allowed (tests check parity).
    return any(module == entry or module.startswith(entry + ".") for entry in allowed)


def preload(allowed: list[str]) -> list[str]:
    """Import allow-listed modules and trigger their lazy imports up front."""
    loaded = []
    for name in sorted(allowed):
        try:
            __import__(name)
            loaded.append(name)
        except Exception:
            pass
    # Lazy imports that would otherwise happen after file access is denied.
    for name in ("_strptime", "encodings.idna", "html.parser", "json.decoder", "unicodedata"):
        with contextlib.suppress(Exception):
            __import__(name)
    if "datetime" in loaded:
        import datetime

        datetime.datetime.strptime("2020-01-02", "%Y-%m-%d")
    if module_allowed("bs4", allowed) or "bs4" in loaded:
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup("<div class='a'><p id='x'>x</p></div>", "html.parser")
            soup.select("div.a > p#x")
            soup.select_one("p")
            soup.get_text(" ", strip=True)
        except Exception:
            pass
        for parser in ("lxml", "html5lib"):
            if module_allowed(parser, allowed):
                with contextlib.suppress(Exception):
                    BeautifulSoup("<p>x</p>", parser)
    return loaded


def apply_limits(limits: dict[str, Any]) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    try:
        import resource
    except ImportError:  # Windows
        return {"rlimits": "unavailable"}

    def setlimit(name: str, value: int) -> None:
        res = getattr(resource, name, None)
        if res is None:
            applied[name] = "unsupported"
            return
        try:
            _soft, hard = resource.getrlimit(res)
            if hard != resource.RLIM_INFINITY and value > hard:
                value = hard
            resource.setrlimit(res, (value, value))
            applied[name] = value
        except (ValueError, OSError) as e:
            applied[name] = f"failed: {e}"

    cpu = int(limits.get("cpu_seconds", 10)) + 1
    setlimit("RLIMIT_CPU", cpu)
    setlimit("RLIMIT_CORE", 0)
    setlimit("RLIMIT_FSIZE", 0)
    if sys.platform.startswith("linux"):
        # macOS does not enforce RLIMIT_AS and refuses to lower it in many setups.
        setlimit("RLIMIT_AS", int(limits.get("memory_mb", 512)) * 1024 * 1024)
    setlimit("RLIMIT_NPROC", 0)
    try:
        import signal

        # Exceeding RLIMIT_FSIZE should raise OSError, not kill the process.
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    except (AttributeError, ValueError, OSError):
        pass
    return applied


def isolate_network() -> str:
    """On Linux, move into new user + network namespaces (no interfaces)."""
    if not sys.platform.startswith("linux"):
        return "not-applicable"
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.unshare(LINUX_CLONE_NEWUSER | LINUX_CLONE_NEWNET) != 0:
            err = ctypes.get_errno()
            return f"unavailable: unshare failed ({os.strerror(err)})"
        return "namespace"
    except Exception as e:
        return f"unavailable: {type(e).__name__}: {e}"
    finally:
        forget_modules("ctypes", "_ctypes")


def forget_modules(*names: str) -> None:
    """Drop modules (and their submodules) the runner used before arming the hook.

    The audit hook sees an ``import`` event only when a module is actually
    loaded. Anything left in ``sys.modules`` would be handed to candidate code
    without the hook being consulted, so trusted setup must not leave
    dangerous modules cached.
    """
    for key in [
        k for k in sys.modules if k in names or k.startswith(tuple(n + "." for n in names))
    ]:
        del sys.modules[key]


class Guard:
    """Handle on the audit hook, held by the runner.

    The hook's policy state (exec allowance, read roots, allow-list) lives
    only in the closure of the hook function, which nothing in Python can
    reach: there is no API to list audit hooks, and ``gc.get_referrers``/
    ``gc.get_objects`` are denied. Candidate code that walks frames (bs4 needs
    ``sys._getframe`` for warnings, so it is permitted) can reach this handle,
    but all it can do with it is clear the ``blocked`` record or let
    traceback attributes be read; it cannot switch the hook off.
    """

    def __init__(self, blocked: list[str], set_trusted: Callable[[bool], None]) -> None:
        self.blocked = blocked
        self.set_trusted = set_trusted


def install_guard(read_roots: list[str], allowed: list[str]) -> Guard:
    """Install the audit hook (it can never be removed) and return its handle."""
    blocked: list[str] = []
    roots = tuple(r.rstrip(os.sep) + os.sep for r in read_roots if r)
    allowed_t = tuple(allowed)
    exec_tokens = [1]  # our own exec() of the candidate module
    trusted = [False]

    def deny(what: str) -> None:
        if len(blocked) < 50:
            blocked.append(what)
        raise PermissionError(f"parsemend sandbox: {what} is not permitted")

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if (
            trusted[0]
            and event == "object.__getattr__"
            and args[1:2] in (("tb_frame",), ("f_code",))
        ):
            return
        if event == "exec" and exec_tokens[0] > 0:
            exec_tokens[0] -= 1
            return
        if event == "open":
            path, mode = ((*args, None, None))[:2]
            if isinstance(path, (str, bytes)):
                spath = os.fsdecode(path)
                readonly = mode is None or (
                    isinstance(mode, str) and "r" in mode and not set("wax+") & set(mode)
                )
                if readonly and os.path.realpath(spath).startswith(roots):
                    return
            deny(f"open({path!r}, {mode!r})")
        if event == "import" and args and isinstance(args[0], str):
            name = args[0]
            if module_allowed(name, list(allowed_t)) or name.startswith(SAFE_LAZY_IMPORTS):
                return
            deny(f"import {name}")
        if event in ("os.listdir", "os.scandir") and args:
            target = args[0]
            if isinstance(target, (str, bytes)) and os.path.realpath(
                os.fsdecode(target)
            ).startswith(roots):
                return  # the import system scanning the Python installation
        if event.startswith(DENIED_EVENT_PREFIXES):
            if event.startswith("object.") and len(args) > 1:
                deny(f"{event}({args[1]!r})")
            deny(event)

    def set_trusted(flag: bool) -> None:
        trusted[0] = flag

    sys.addaudithook(hook)
    return Guard(blocked, set_trusted)


_DATE_TYPES: tuple[type, ...] = ()
_DECIMAL_TYPE: type | None = None


def to_jsonable(value: object, depth: int = 0) -> object:
    """Convert a record value to plain JSON using *exact* type checks.

    Exact checks matter: a subclass could override ``items()`` or ``__str__``
    and run code here. Unknown types are rejected rather than ``str()``-ed.
    """
    if depth > 20:
        raise ValueError("record nesting is too deep")
    t = type(value)
    if value is None or t in (bool, int, str):
        return value
    if t is float:
        return None if value != value else value  # NaN -> null
    if t is dict:
        out: dict[str, object] = {}
        items: Any = dict.items(value)  # type: ignore[arg-type]
        for k, v in items:
            if type(k) is not str:
                raise TypeError("record keys must be strings")
            out[k] = to_jsonable(v, depth + 1)
        return out
    if t in (list, tuple):
        return [to_jsonable(v, depth + 1) for v in value]  # type: ignore[attr-defined]
    if t in _DATE_TYPES:
        return t.isoformat(value)  # type: ignore[attr-defined]
    if _DECIMAL_TYPE is not None and t is _DECIMAL_TYPE:
        return str(value)
    raise TypeError(
        "record values must be str, int, float, bool, None, list, dict, date/datetime or Decimal"
    )


def describe_exception(exc: BaseException, guard: Guard, source_lines: list[str]) -> str:
    """Summarise an exception raised by candidate code.

    The message is computed while the guard is fully armed (it may call
    candidate code). Only the walk over traceback objects, which runs no
    candidate code, is done inside the guard's trusted section.
    """
    try:
        head = f"{type(exc).__name__}: {exc}"[:500]
    except Exception:
        head = "exception (unprintable)"
    frames: list[str] = []
    guard.set_trusted(True)
    try:
        tb = exc.__traceback__
        while tb is not None:
            code = tb.tb_frame.f_code
            if code.co_filename == CANDIDATE_FILENAME:
                line = tb.tb_lineno
                text = source_lines[line - 1].strip() if 0 < line <= len(source_lines) else ""
                frames.append(f"line {line} in {code.co_name}: {text}")
            tb = tb.tb_next
    except Exception:
        pass
    finally:
        guard.set_trusted(False)
    return head + ("\n  " + "\n  ".join(frames[-3:]) if frames else "")


def main() -> int:
    real_stdout = sys.stdout
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    nonce: str = request["nonce"]
    allowed: list[str] = list(request["allowed_imports"])
    limits: dict[str, Any] = request.get("limits", {})
    max_records = int(limits.get("max_records", 100_000))
    max_output = int(limits.get("max_output_bytes", 16 * 1024 * 1024))

    preload(allowed)
    global _DATE_TYPES, _DECIMAL_TYPE
    import datetime
    import decimal

    _DATE_TYPES = (datetime.date, datetime.datetime, datetime.time)
    _DECIMAL_TYPE = decimal.Decimal
    source_lines = request["code"].splitlines()
    code_obj = compile(request["code"], CANDIDATE_FILENAME, "exec")
    network = isolate_network() if request.get("isolate_network", True) else "disabled"
    applied = apply_limits(limits)

    read_roots = sorted(
        {p for p in sys.path if p and os.path.isabs(p)} | {sys.prefix, sys.base_prefix}
    )
    real_roots = [os.path.realpath(p) for p in read_roots]

    real_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if level:
            raise ImportError("relative imports are not allowed in the sandbox")
        subs = [f"{name}.{f}" for f in (fromlist or ()) if f != "*"]
        ok = (
            module_allowed(name, allowed)
            or (bool(subs) and all(module_allowed(s, allowed) for s in subs))
            # C code (e.g. datetime.strptime) imports its helpers through the
            # caller's __import__; those helpers were preloaded.
            or (name.startswith(SAFE_LAZY_IMPORTS) and name in sys.modules)
        )
        if not ok:
            raise ImportError(f"import of {name!r} is not allowed in the sandbox")
        module = real_import(name, globals, locals, fromlist, level)
        # `from bs4 import sys`: a fromlist name is an attribute lookup on an
        # allowed module, so it must not be private or another module.
        for item in () if name.startswith(SAFE_LAZY_IMPORTS) else (fromlist or ()):
            if item.startswith("_") or item == "*":
                raise ImportError(f"importing {item!r} from {name!r} is not allowed in the sandbox")
            value = vars(module).get(item)
            if type(value) is type(sys) and not module_allowed(value.__name__, allowed):
                raise ImportError(
                    f"importing module {value.__name__!r} is not allowed in the sandbox"
                )
        return module

    safe_builtins = {k: v for k, v in vars(builtins).items() if k not in SAFE_BUILTIN_DENY}
    safe_builtins["__import__"] = guarded_import
    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "parsemend_candidate"}

    captured = io.StringIO()
    sys.stdout = captured
    sys.stderr = captured

    result: dict[str, Any] = {"inputs": [], "network": network, "limits": applied}
    guard = install_guard(real_roots, allowed)
    try:
        exec(code_obj, namespace)
        parse = namespace.get(request.get("entrypoint", "parse"))
        if not callable(parse):
            raise TypeError("module does not define a callable parse()")
        total = 0
        for raw in request["inputs"]:
            try:
                out = parse(raw)
                if out is None:
                    raise TypeError("parse() returned None; return a list (empty if no records)")
                if type(out) not in (list, tuple):
                    raise TypeError("parse() must return a list of dicts")
                records = []
                for i, rec in enumerate(out):
                    if type(rec) is not dict:
                        raise TypeError(f"record {i} is not a dict; each record must be a dict")
                    records.append(to_jsonable(rec))
                    total += 1
                    if total > max_records:
                        raise ValueError(f"more than {max_records} records")
                result["inputs"].append({"ok": True, "records": records})
            except Exception as e:
                result["inputs"].append(
                    {"ok": False, "error": describe_exception(e, guard, source_lines)}
                )
    except BaseException as e:  # module body failed (SyntaxError at runtime, SystemExit, ...)
        result["fatal"] = describe_exception(e, guard, source_lines)

    result["blocked"] = guard.blocked
    result["stdout"] = captured.getvalue()[:2000]
    payload = json.dumps(result, ensure_ascii=False)
    if len(payload) > max_output:
        payload = json.dumps(
            {
                "fatal": f"output is {len(payload)} bytes; limit is {max_output}",
                "inputs": [],
                "blocked": guard.blocked,
                "network": network,
                "limits": applied,
            }
        )
    data = payload.encode("utf-8")
    # Frame: "<nonce> <length>\n<payload>". The host reads exactly <length> bytes
    # after the first header line that starts with the nonce.
    real_stdout.buffer.write(f"{nonce} {len(data)}\n".encode() + data)
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
