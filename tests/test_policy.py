from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from parsemend.policy import DEFAULT_ALLOWED_IMPORTS, MAX_SOURCE_CHARS, check_source, module_allowed

from .conftest import GOOD_V2

OK_PREFIX = "def parse(raw):\n    return []\n"


def problems(code: str) -> list[str]:
    return [p.message for p in check_source(code)]


def test_good_parser_passes() -> None:
    assert check_source(GOOD_V2) == []


def test_realistic_parser_with_allowed_imports_passes() -> None:
    code = """
from __future__ import annotations
import json
import re
from datetime import date, datetime
from decimal import Decimal
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from typing import Any

PRICE = re.compile(r"[\\d.,]+")

def to_price(text: str) -> float:
    m = PRICE.search(text)
    return float(m.group(0).replace(",", "")) if m else 0.0

def parse(raw: str) -> list[dict[str, Any]]:
    if raw.lstrip().startswith("{"):
        return [{"sku": p["id"], "price": p["price"]} for p in json.loads(raw)["products"]]
    soup = BeautifulSoup(raw, "html.parser")
    rows = []
    for tr in soup.select("table tr")[1:]:
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        rows.append({"sku": cells[0], "price": to_price(cells[1]), "url": urljoin("https://x.test", "/a")})
    return rows
"""
    assert check_source(code) == []


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import os\n" + OK_PREFIX, "import of 'os'"),
        ("import subprocess\n" + OK_PREFIX, "import of 'subprocess'"),
        ("from os import path\n" + OK_PREFIX, "os.'path'"),
        ("import urllib\n" + OK_PREFIX, "import of 'urllib'"),
        ("from urllib import request\n" + OK_PREFIX, "'request'"),
        ("import urllib.request\n" + OK_PREFIX, "import of 'urllib.request'"),
        ("import importlib\n" + OK_PREFIX, "import of 'importlib'"),
        ("import ctypes\n" + OK_PREFIX, "import of 'ctypes'"),
        ("from . import x\n" + OK_PREFIX, "relative imports"),
        ("def parse(raw):\n    return eval(raw)", "'eval'"),
        ("def parse(raw):\n    exec(raw)\n    return []", "'exec'"),
        ("def parse(raw):\n    return compile(raw, 'x', 'exec')", "'compile'"),
        ("def parse(raw):\n    return [open('/etc/passwd').read()]", "'open'"),
        ("def parse(raw):\n    return getattr(raw, 'x')", "'getattr'"),
        ("def parse(raw):\n    setattr(raw, 'x', 1)\n    return []", "'setattr'"),
        ("def parse(raw):\n    return globals()", "'globals'"),
        ("def parse(raw):\n    return vars()", "'vars'"),
        ("def parse(raw):\n    return __import__('os')", "'__import__'"),
        ("def parse(raw):\n    return __builtins__", "'__builtins__'"),
        ("def parse(raw):\n    return ().__class__.__base__.__subclasses__()", "underscore"),
        ("def parse(raw):\n    return parse.__globals__", "underscore"),
        ("def parse(raw):\n    return raw._private", "underscore"),
        ("import bs4\ndef parse(raw):\n    return bs4.sys.modules", ".sys"),
        ("import datetime\ndef parse(raw):\n    return datetime.sys", ".sys"),
        ("import json\ndef parse(raw):\n    return json.codecs", ".codecs"),
        ("def parse(raw):\n    return '{0.__class__}'.format(raw)", ".format()"),
        ("def parse(raw):\n    return '{x}'.format_map({})", ".format_map()"),
        ("def parse(raw):\n    return f'{raw.__class__}'", "underscore"),
        ("def parse(raw):\n    g = (i for i in [])\n    return g.gi_frame", ".gi_frame"),
        ("def parse(raw):\n    return raw.f_back", ".f_back"),
        ("def parse(raw):\n    __x = 1\n    return []", "'__x'"),
        ("class __X__:\n    pass\n" + OK_PREFIX, "dunder"),
        ("def parse(__raw):\n    return []", "'__raw'"),
        (
            "def parse(raw):\n    match raw:\n        case str(_x=1):\n            return []\n    return []",
            "attribute '_x'",
        ),
        ("from json import __builtins__ as B\n" + OK_PREFIX, "private names"),
        ("from bs4 import sys\n" + OK_PREFIX, "importing 'sys' from 'bs4'"),
        ("from datetime import sys as s\n" + OK_PREFIX, "importing 'sys'"),
        ("from json import *\n" + OK_PREFIX, "star imports"),
        ("import re as __re\n" + OK_PREFIX, "'__re'"),
        (
            "import bs4\ndef parse(raw):\n    match bs4:\n        case object(sys=s):\n            return []\n    return []",
            "attribute 'sys'",
        ),
        (
            "def parse(raw):\n    match raw:\n        case str(format=f):\n            return []\n    return []",
            "attribute 'format'",
        ),
        ("def other(raw):\n    return []", "parse()"),
        ("async def parse(raw):\n    return []", "non-async"),
        ("def parse():\n    return []", "first argument"),
        ("def parse(raw):\n    return [", "syntax error"),
        ("def parse(raw):\n    return breakpoint()", "'breakpoint'"),
        ("def parse(raw):\n    return memoryview(b'x')", "'memoryview'"),
    ],
)
def test_escapes_are_rejected(code: str, expected: str) -> None:
    found = problems(code)
    assert found, f"accepted: {code!r}"
    assert any(expected in p for p in found), found


def test_oversized_source_rejected() -> None:
    code = OK_PREFIX + "#" * MAX_SOURCE_CHARS
    assert "limit" in problems(code)[0]


def test_violations_report_line_numbers() -> None:
    code = "import json\n\nimport os\n" + OK_PREFIX
    (violation,) = check_source(code)
    assert violation.line == 3
    assert str(violation).startswith("line 3:")


def test_custom_allow_list() -> None:
    code = "import lxml\n" + OK_PREFIX
    assert check_source(code) != []
    assert check_source(code, allowed_imports={"lxml"}) == []


def test_module_allowed_matches_dotted_prefixes_only() -> None:
    allowed = {"bs4", "urllib.parse"}
    assert module_allowed("bs4", allowed)
    assert module_allowed("bs4.element", allowed)
    assert module_allowed("urllib.parse", allowed)
    assert not module_allowed("urllib", allowed)
    assert not module_allowed("urllib.request", allowed)
    assert not module_allowed("bs4x", allowed)


def _runner_module():  # type: ignore[no-untyped-def]
    path = Path(__file__).parents[1] / "src" / "parsemend" / "_runner.py"
    spec = importlib.util.spec_from_file_location("parsemend_runner_for_tests", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _runner_module()
names = st.from_regex(r"[a-z_]{1,6}(\.[a-z_]{1,6}){0,2}", fullmatch=True)


@given(name=names, allowed=st.lists(names, max_size=5))
def test_runner_allow_list_matches_policy(name: str, allowed: list[str]) -> None:
    """The sandbox child re-implements module_allowed; both must agree."""
    assert RUNNER.module_allowed(name, allowed) == module_allowed(name, allowed)


def test_default_allow_list_is_conservative() -> None:
    for dangerous in ("os", "sys", "subprocess", "socket", "importlib", "ctypes", "builtins", "io"):
        assert not module_allowed(dangerous, DEFAULT_ALLOWED_IMPORTS)


def test_dunder_strings_are_data_not_code() -> None:
    """Regression: JSON islands are keyed by strings like "__NEXT_DATA__".

    Found by the json_in_script benchmark scenario. Strings are harmless on
    their own: everything that could turn one into an attribute lookup
    (getattr, str.format, format_map, vars) is banned separately.
    """
    code = 'def parse(raw):\n    marker = "__NEXT_DATA__"\n    return []\n'
    assert check_source(code) == []


def test_single_underscore_names_are_allowed() -> None:
    """Regression from live runs: models write `for _ in ...` and private
    helpers like `_parse_price`. Those are the candidate's own names; only
    underscore *attributes* and dunder names reach anything dangerous."""
    code = (
        "def _price(text):\n    return float(text)\n\n"
        "def parse(raw):\n    _rows = [1, 2]\n    for _ in _rows:\n        pass\n"
        "    return [{'p': _price('1')}]\n"
    )
    assert check_source(code) == []
