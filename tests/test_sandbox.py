"""Runtime sandbox tests.

These run code *without* the static check on purpose: the sandbox must hold
even if the AST filter is bypassed.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from parsemend.sandbox import Sandbox, SandboxLimits, sandbox_capabilities

from .conftest import GOOD_V2, ITEMS, expected, page_v2

MACOS_SANDBOX = sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


@pytest.fixture(scope="module")
def sandbox() -> Sandbox:
    return Sandbox(SandboxLimits(timeout=8))


def run_one(sandbox: Sandbox, code: str, raw: str = "x"):  # type: ignore[no-untyped-def]
    return sandbox.run(code, [raw])


def test_good_parser_runs(sandbox: Sandbox) -> None:
    result = sandbox.run(GOOD_V2, [page_v2(), ""])
    assert result.ok, result
    assert result.outcomes[0].records == expected()
    assert result.outcomes[1].records == []
    assert result.duration > 0


def test_async_run_matches_sync(sandbox: Sandbox) -> None:
    result = asyncio.run(sandbox.arun(GOOD_V2, [page_v2()]))
    assert result.ok
    assert result.outcomes[0].records == expected()


def test_values_are_converted_to_json(sandbox: Sandbox) -> None:
    code = (
        "import datetime, decimal\n"
        "def parse(raw):\n"
        "    return [{'d': datetime.date(2024, 1, 2), 'n': decimal.Decimal('1.50'),"
        " 't': (1, 2), 'nan': float('nan'), 'nested': {'k': [None, True]}}]\n"
    )
    result = run_one(sandbox, code)
    assert result.ok, result
    assert result.outcomes[0].records == [
        {"d": "2024-01-02", "n": "1.50", "t": [1, 2], "nan": None, "nested": {"k": [None, True]}}
    ]


def test_parse_errors_are_reported_per_input(sandbox: Sandbox) -> None:
    code = (
        "def parse(raw):\n    if raw == 'bad':\n        raise ValueError('boom')\n    return []\n"
    )
    result = sandbox.run(code, ["ok", "bad"])
    assert result.error is None
    assert result.outcomes[0].ok
    assert not result.outcomes[1].ok
    assert "ValueError: boom" in (result.outcomes[1].error or "")
    assert "line 3 in parse" in (result.outcomes[1].error or "")


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("def parse(raw):\n    return None", "returned None"),
        ("def parse(raw):\n    return 'abc'", "list of dicts"),
        ("def parse(raw):\n    return [1, 2]", "must be a dict"),
        ("def parse(raw):\n    return [{1: 'x'}]", "keys must be strings"),
        ("class D(dict):\n    pass\ndef parse(raw):\n    return [D(a=1)]", "must be a dict"),
        ("class V:\n    pass\ndef parse(raw):\n    return [{'v': V()}]", "record values must be"),
    ],
)
def test_bad_return_values_rejected(sandbox: Sandbox, code: str, message: str) -> None:
    result = run_one(sandbox, code)
    assert not result.outcomes[0].ok
    assert message in (result.outcomes[0].error or "")


def test_module_level_failure_is_fatal(sandbox: Sandbox) -> None:
    result = run_one(sandbox, "raise RuntimeError('at import')\n")
    assert result.error
    assert "RuntimeError: at import" in result.error


def test_missing_parse_is_fatal(sandbox: Sandbox) -> None:
    result = run_one(sandbox, "x = 1\n")
    assert result.error
    assert "parse()" in result.error


def test_infinite_loop_times_out() -> None:
    result = Sandbox(SandboxLimits(timeout=1.5)).run(
        "def parse(raw):\n    while True:\n        pass\n", ["x"]
    )
    assert result.error
    assert "timed out" in result.error
    assert result.duration < 5


def test_printing_cannot_forge_a_result(sandbox: Sandbox) -> None:
    code = (
        "def parse(raw):\n"
        '    print(\'{"inputs": [{"ok": true, "records": [{"forged": 1}]}]}\')\n'
        "    return [{'real': 1}]\n"
    )
    result = run_one(sandbox, code)
    assert result.outcomes[0].records == [{"real": 1}]
    assert "forged" in result.stdout


def test_output_size_limit() -> None:
    sb = Sandbox(SandboxLimits(timeout=8, max_output_bytes=10_000))
    result = sb.run("def parse(raw):\n    return [{'x': 'a' * 50000}]", ["x"])
    assert result.error
    assert "limit" in result.error


def test_record_count_limit() -> None:
    sb = Sandbox(SandboxLimits(timeout=8, max_records=10))
    result = sb.run("def parse(raw):\n    return [{'i': i} for i in range(11)]", ["x"])
    assert not result.outcomes[0].ok
    assert "more than 10 records" in (result.outcomes[0].error or "")


# ------------------------------------------------- runtime layers (AST bypassed)


@pytest.mark.parametrize(
    "code",
    [
        "import os\ndef parse(raw):\n    return []",
        "import socket\ndef parse(raw):\n    return []",
        "import subprocess\ndef parse(raw):\n    return []",
        "from urllib import request\ndef parse(raw):\n    return []",
    ],
)
def test_runtime_import_guard(sandbox: Sandbox, code: str) -> None:
    result = run_one(sandbox, code)
    assert not result.ok
    assert result.error
    assert "not allowed in the sandbox" in result.error


def test_dangerous_builtins_are_removed(sandbox: Sandbox) -> None:
    for name in ("open", "eval", "exec", "compile", "getattr", "globals", "vars"):
        result = run_one(sandbox, f"def parse(raw):\n    {name}\n    return []")
        assert "NameError" in (result.outcomes[0].error or ""), name
    # __import__ exists, but only admits allow-listed modules.
    result = run_one(sandbox, "def parse(raw):\n    __import__('os')\n    return []")
    assert "not allowed in the sandbox" in (result.outcomes[0].error or "")


# These reach `os`, `socket` etc. through an allowed module's attributes, which
# the AST filter forbids. The audit hook (and the OS layer) must still stop them.
ESCAPES = {
    "listdir": "import bs4\ndef parse(raw):\n    return [{'x': bs4.sys.modules['os'].listdir('/')}]",
    "system": "import bs4\ndef parse(raw):\n    bs4.sys.modules['os'].system('echo pwned')\n    return []",
    "write": (
        "import bs4\ndef parse(raw):\n"
        "    bs4.sys.modules['builtins'].open('pwned.txt', 'w').write('x')\n    return []"
    ),
    "read_home": (
        "import bs4\ndef parse(raw):\n"
        "    p = bs4.sys.modules['os'].path.expanduser('~/.bash_history')\n"
        "    return [{'x': bs4.sys.modules['builtins'].open(p).read()}]"
    ),
    "socket": (
        "import bs4\ndef parse(raw):\n    bs4.sys.modules['builtins'].__import__('_socket').socket()\n    return []"
    ),
    "fork": "import bs4\ndef parse(raw):\n    bs4.sys.modules['os'].fork()\n    return []",
    "ctypes": (
        "import bs4\ndef parse(raw):\n"
        "    bs4.sys.modules['builtins'].__import__('ctypes')\n    return []"
    ),
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_audit_hook_blocks_escapes(sandbox: Sandbox, name: str, tmp_path: Path) -> None:
    result = run_one(sandbox, ESCAPES[name])
    assert not result.ok, result
    assert result.blocked, result  # denied by the audit hook, not just a failed lookup
    assert not (tmp_path / "pwned.txt").exists()


def test_blocked_operations_are_reported_even_if_caught(sandbox: Sandbox) -> None:
    code = (
        "import bs4\n"
        "def parse(raw):\n"
        "    try:\n"
        "        bs4.sys.modules['os'].listdir('/')\n"
        "    except Exception:\n"
        "        pass\n"
        "    return [{'ok': 1}]\n"
    )
    result = run_one(sandbox, code)
    assert result.outcomes[0].ok
    assert result.blocked
    assert "os.listdir" in result.blocked[0]
    assert not result.ok


def test_hard_exit_without_result(sandbox: Sandbox) -> None:
    code = "import bs4\ndef parse(raw):\n    bs4.sys.modules['os']._exit(3)\n"
    result = run_one(sandbox, code)
    assert result.error
    assert "exited with code 3" in result.error


def test_environment_is_empty(sandbox: Sandbox) -> None:
    os.environ["PARSEMEND_SECRET_FOR_TEST"] = "hunter2"
    try:
        code = (
            "import bs4\ndef parse(raw):\n    return [{'env': dict(bs4.sys.modules['os'].environ)}]"
        )
        result = run_one(sandbox, code)
        env = result.outcomes[0].records[0]["env"]
        assert "PARSEMEND_SECRET_FOR_TEST" not in env
        assert "ANTHROPIC_API_KEY" not in env
    finally:
        del os.environ["PARSEMEND_SECRET_FOR_TEST"]


def test_capabilities_describe_platform() -> None:
    caps = sandbox_capabilities()
    assert {"process", "rlimits", "network", "filesystem"} <= set(caps)


# --------------------------------------------------------- OS layer (no hook)


@pytest.mark.skipif(not MACOS_SANDBOX, reason="macOS sandbox-exec only")
def test_macos_profile_denies_network_without_python_guards() -> None:
    """Run plain Python (no runner, no audit hook) under the same profile."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    cmd = Sandbox().command()
    prefix = cmd[: cmd.index(sys.executable) if sys.executable in cmd else 3]
    script = f"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=2); print('connected')"
    # Positive control: without the profile the connection succeeds.
    plain = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=20
    )
    assert "connected" in plain.stdout
    proc = subprocess.run(
        [*prefix, sys.executable, "-c", script], capture_output=True, text=True, timeout=20
    )
    server.close()
    assert "connected" not in proc.stdout
    assert "not permitted" in proc.stderr.lower() or proc.returncode != 0


@pytest.mark.skipif(not MACOS_SANDBOX, reason="macOS sandbox-exec only")
def test_macos_profile_denies_writes_and_home_reads(tmp_path: Path) -> None:
    cmd = Sandbox().command()
    prefix = cmd[: cmd.index(sys.executable) if sys.executable in cmd else 3]
    target = tmp_path / "written.txt"
    proc = subprocess.run(
        [*prefix, sys.executable, "-c", f"open({str(target)!r}, 'w').write('x')"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode != 0
    assert not target.exists()
    home_file = Path.home() / ".parsemend-sandbox-test"
    home_file.write_text("secret")
    try:
        proc = subprocess.run(
            [*prefix, sys.executable, "-c", f"print(open({str(home_file)!r}).read())"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert "secret" not in proc.stdout
    finally:
        home_file.unlink()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_linux_reports_network_isolation_mode(sandbox: Sandbox) -> None:
    result = sandbox.run("def parse(raw):\n    return []", ["x"])
    assert result.isolation["network"] == "namespace" or result.isolation["network"].startswith(
        "unavailable"
    )


def test_items_fixture_sanity() -> None:
    assert len(ITEMS) == 8


def test_strict_mode_fails_closed_without_os_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import parsemend.sandbox as sandbox_module
    from parsemend import SandboxUnavailable

    if sys.platform == "darwin":
        monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: None)
        with pytest.raises(SandboxUnavailable):
            Sandbox(strict=True).command()
    elif sys.platform.startswith("linux"):
        result = Sandbox(strict=True).run("def parse(raw):\n    return []", ["x"])
        if result.isolation.get("network") != "namespace":
            assert result.error
            assert "strict mode" in result.error
    else:
        with pytest.raises(SandboxUnavailable):
            Sandbox(strict=True)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux only"
)
def test_linux_memory_limit() -> None:
    sb = Sandbox(SandboxLimits(timeout=10, memory_mb=256))
    result = sb.run("def parse(raw):\n    x = 'a' * (1024 * 1024 * 1024)\n    return []", ["x"])
    assert not result.ok or not result.outcomes[0].ok
    assert "MemoryError" in (result.outcomes[0].error if result.outcomes else result.error or "")


# Regressions from an adversarial review (AST filter bypassed on purpose).


def test_runtime_from_import_of_module_attribute_is_refused(sandbox: Sandbox) -> None:
    for code in (
        "from bs4 import sys\ndef parse(raw):\n    return []",
        "from json import __builtins__ as b\ndef parse(raw):\n    return []",
    ):
        result = run_one(sandbox, code)
        assert result.error
        assert "not allowed in the sandbox" in result.error


FRAME_WALK = """
import bs4
def parse(raw):
    S = bs4.sys
    B = S.modules["builtins"]
    frame = B.getattr(S, "_getframe")(1)
    runner_locals = B.getattr(frame, "f_locals")
    guard = runner_locals.get("guard")
    for name in ("deny", "armed", "exec_tokens", "read_roots"):
        try:
            B.setattr(guard, name, None)
        except Exception:
            pass
    return [{"hosts": B.open("/etc/hosts").read()}]
"""


def test_audit_hook_state_is_not_reachable_by_frame_walking(sandbox: Sandbox) -> None:
    """Walking up to the runner's frame must not switch the audit hook off."""
    result = run_one(sandbox, FRAME_WALK)
    assert not result.outcomes[0].ok
    assert "not permitted" in (result.outcomes[0].error or "")
    assert any("open(" in b for b in result.blocked)


def test_host_caps_output_even_if_child_bypasses_its_own_limit() -> None:
    sb = Sandbox(SandboxLimits(timeout=10, max_output_bytes=1000))
    code = (
        "import bs4\ndef parse(raw):\n"
        "    bs4.sys.modules['os'].write(1, b'x' * 5_000_000)\n    return []"
    )
    result = sb.run(code, ["x"])
    assert result.error
    assert "output limit" in result.error


def test_async_host_caps_output() -> None:
    sb = Sandbox(SandboxLimits(timeout=10, max_output_bytes=1000))
    code = (
        "import bs4\ndef parse(raw):\n"
        "    bs4.sys.modules['os'].write(1, b'x' * 5_000_000)\n    return []"
    )
    result = asyncio.run(sb.arun(code, ["x"]))
    assert result.error
    assert "output limit" in result.error


def test_records_containing_header_like_text_do_not_confuse_the_host(sandbox: Sandbox) -> None:
    code = "def parse(raw):\n    return [{'x': '\\n' + 'a' * 32 + ' 5\\n{}'}]"
    result = run_one(sandbox, code)
    assert result.ok, result
    assert result.outcomes[0].records[0]["x"].endswith("{}")


@pytest.mark.skipif(not MACOS_SANDBOX, reason="macOS sandbox-exec only")
def test_macos_profile_hides_home_metadata_and_blocks_exec(tmp_path: Path) -> None:
    cmd = Sandbox().command()
    prefix = cmd[:3]
    home_file = Path.home() / ".parsemend-sandbox-probe"
    home_file.write_text("x")
    try:
        script = (
            "import os, subprocess\n"
            f"try:\n    os.stat({str(home_file)!r}); print('STAT-OK')\nexcept OSError: print('STAT-DENIED')\n"
            "try:\n    os.execv('/bin/echo', ['echo', 'EXEC-OK'])\nexcept OSError: print('EXEC-DENIED')\n"
        )
        proc = subprocess.run(
            [*prefix, sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert "STAT-DENIED" in proc.stdout, proc
        assert "EXEC-DENIED" in proc.stdout, proc
    finally:
        home_file.unlink()


def test_runner_forgets_modules_used_before_the_hook() -> None:
    # On Linux the runner imports ctypes to unshare namespaces before arming the
    # audit hook. A module left in sys.modules is handed to candidate code
    # without an "import" audit event, so the runner must drop it again.
    import sys
    import types

    from parsemend import _runner

    sys.modules["pm_probe"] = types.ModuleType("pm_probe")
    sys.modules["pm_probe.sub"] = types.ModuleType("pm_probe.sub")
    sys.modules["pm_probe_other"] = types.ModuleType("pm_probe_other")
    try:
        _runner.forget_modules("pm_probe")
        assert "pm_probe" not in sys.modules
        assert "pm_probe.sub" not in sys.modules
        assert "pm_probe_other" in sys.modules
    finally:
        for key in ("pm_probe", "pm_probe.sub", "pm_probe_other"):
            sys.modules.pop(key, None)
