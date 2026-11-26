"""Static checks for generated parser code.

This is the first of several layers (see SECURITY.md). It is a *filter*, not a
sandbox: Python is too dynamic for an AST check to be a complete defence, so
every candidate that passes it still runs only inside the subprocess sandbox.
What the filter buys is (a) cheap early rejection of obviously dangerous code
and (b) a precise, explainable reason that is fed back to the model.

Policy, in short:

* imports must be on the allow-list (matched by full dotted name, so allowing
  ``urllib.parse`` does not allow ``urllib.request``);
* no dynamic-code or introspection builtins (``eval``, ``exec``, ``open``,
  ``getattr``, ``globals`` ...);
* no attribute that starts with an underscore and no ``__dunder`` name (blocks ``__class__``,
  ``__subclasses__``, ``__globals__``, ``_time`` and friends);
* no attribute that names a dangerous module (``bs4.sys``, ``datetime.sys``);
* no ``str.format`` / ``format_map`` (format strings can walk attributes);
* the module must define ``parse(raw)`` at top level.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass

#: Modules a generated parser may import by default. Entries match the module
#: itself and its submodules (``bs4`` allows ``bs4.element``).
DEFAULT_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "bs4",
        "collections",
        "datetime",
        "decimal",
        "functools",
        "html",
        "itertools",
        "json",
        "math",
        "re",
        "typing",
        "unicodedata",
        "urllib.parse",
    }
)

#: Builtins that give code execution, file access or arbitrary attribute access.
BANNED_NAMES: frozenset[str] = frozenset(
    {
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
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)

#: Attribute names that would reach a dangerous module through an allowed one
#: (for example ``bs4.sys`` or ``datetime.sys``), or a frame/code object.
BANNED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "builtins",
        "importlib",
        "socket",
        "shutil",
        "ctypes",
        "pathlib",
        "io",
        "posix",
        "nt",
        "signal",
        "threading",
        "multiprocessing",
        "pickle",
        "marshal",
        "gc",
        "inspect",
        "codecs",
        "tempfile",
        "request",
        "urlopen",
        "format",
        "format_map",
        "mro",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_back",
        "f_builtins",
        "tb_frame",
        "tb_next",
        "func_globals",
    }
)

#: Upper bound on candidate size. Real parsers are a few hundred lines.
MAX_SOURCE_CHARS = 100_000


@dataclass(frozen=True)
class PolicyViolation:
    """One reason a candidate was rejected by the static check."""

    line: int
    message: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.message}"


def module_allowed(module: str, allowed: Iterable[str]) -> bool:
    """True if ``module`` (a full dotted name) is covered by the allow-list.

    An entry allows itself and anything below it: ``"bs4"`` allows
    ``"bs4.element"``; ``"urllib.parse"`` allows ``"urllib.parse"`` but not
    ``"urllib"`` or ``"urllib.request"``.
    """
    return any(module == entry or module.startswith(entry + ".") for entry in allowed)


def check_source(
    code: str,
    allowed_imports: Iterable[str] = DEFAULT_ALLOWED_IMPORTS,
    entrypoint: str = "parse",
) -> list[PolicyViolation]:
    """Return every policy violation in ``code`` (empty list means it passed)."""
    allowed = frozenset(allowed_imports)
    if len(code) > MAX_SOURCE_CHARS:
        return [PolicyViolation(0, f"source is {len(code)} chars; limit is {MAX_SOURCE_CHARS}")]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [PolicyViolation(e.lineno or 0, f"syntax error: {e.msg}")]

    problems: list[PolicyViolation] = []

    def add(node: ast.AST, message: str) -> None:
        problems.append(PolicyViolation(getattr(node, "lineno", 0), message))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not module_allowed(alias.name, allowed):
                    add(node, f"import of {alias.name!r} is not allowed")
                if alias.asname and alias.asname.startswith("__"):
                    add(
                        node,
                        f"names starting with '__' are not allowed ({alias.asname!r})",
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                add(node, "relative imports are not allowed")
                continue
            module = node.module or ""
            for alias in node.names:
                # `from bs4 import sys` is an attribute lookup on an allowed module:
                # it gets the same checks as `bs4.sys`.
                if alias.name == "*":
                    add(node, "star imports are not allowed")
                elif alias.name.startswith("_"):
                    add(node, f"importing private names is not allowed ({alias.name!r})")
                elif alias.name in BANNED_ATTRIBUTES:
                    add(node, f"importing {alias.name!r} from {module!r} is not allowed")
                elif not (
                    module_allowed(module, allowed)
                    # `from urllib import parse` is fine when "urllib.parse" is allowed.
                    or module_allowed(f"{module}.{alias.name}", allowed)
                ):
                    add(node, f"import of {module}.{alias.name!r} is not allowed")
                if alias.asname and alias.asname.startswith("__"):
                    add(
                        node,
                        f"names starting with '__' are not allowed ({alias.asname!r})",
                    )
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                add(node, f"use of {node.id!r} is not allowed")
            elif node.id.startswith("__"):
                # Single-underscore names (`_`, `_parse_price`) are the
                # candidate's own variables and harmless. Dunder names reach
                # module internals (`__builtins__`, `__loader__`, ...).
                add(node, f"names starting with '__' are not allowed ({node.id!r})")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                add(node, f"attributes starting with an underscore are not allowed (.{node.attr})")
            elif node.attr in ("format", "format_map"):
                add(node, f".{node.attr}() is not allowed; use f-strings instead")
            elif node.attr in BANNED_ATTRIBUTES:
                add(node, f"attribute .{node.attr} is not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__") and node.name.endswith("__"):
                add(node, f"defining dunder {node.name!r} is not allowed")
        elif isinstance(node, ast.arg):
            if node.arg.startswith("__"):
                add(node, f"argument names starting with '__' are not allowed ({node.arg!r})")
        elif isinstance(node, ast.MatchClass):
            # `case object(__class__=x)` performs attribute lookups by name.
            for name in node.kwd_attrs:
                if name.startswith("_") or name in BANNED_ATTRIBUTES:
                    add(node, f"match patterns on attribute {name!r} are not allowed")

    entry = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entrypoint
    ]
    if not entry:
        problems.append(
            PolicyViolation(0, f"module must define a top-level {entrypoint}() function")
        )
    elif isinstance(entry[0], ast.AsyncFunctionDef):
        add(entry[0], f"{entrypoint}() must be a plain (non-async) function")
    elif not (entry[0].args.args or entry[0].args.posonlyargs or entry[0].args.vararg):
        add(entry[0], f"{entrypoint}() must accept the raw input as its first argument")

    problems.sort(key=lambda p: p.line)
    return problems
