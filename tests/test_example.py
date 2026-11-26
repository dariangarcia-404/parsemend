"""The shop example must keep working offline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[1] / "examples" / "shop"


@pytest.fixture
def demo():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(EXAMPLE))
    spec = importlib.util.spec_from_file_location("shop_demo", EXAMPLE / "demo.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path.remove(str(EXAMPLE))


def test_demo_heals_offline(demo, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:  # type: ignore[no-untyped-def]
    assert demo.main(["--store", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "parse_products(v2) -> 0 records" in out
    assert "repair attempt 1: rejected - agreement" in out
    assert "repair attempt 2: accepted" in out
    assert "parser v0001: ok" in out
    meta = json.loads((tmp_path / "kettle-and-leaf" / "parsers" / "v0001.json").read_text())
    assert meta["agreement"]["recall"] == 1.0
    assert meta["model"] == "scripted"


def test_scripted_responses_are_labelled() -> None:
    data = json.loads((EXAMPLE / "scripted_responses.json").read_text())
    assert data["note"].startswith("SCRIPTED, NOT RECORDED")
    assert {e["model"] for e in data["entries"]} == {"scripted"}
