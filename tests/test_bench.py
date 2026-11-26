"""The benchmark harness itself must work offline, and its scenarios must be
meaningful: every drift breaks the v1 parser, the oracle heals all of them on
held-out data, and a do-nothing repair heals none."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).parents[1] / "benchmarks"


@pytest.fixture(scope="module")
def bench():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(BENCH))
    module = importlib.import_module("run")
    yield module
    sys.path.remove(str(BENCH))


def test_scenarios_break_v1_and_oracle_heals_all(bench) -> None:  # type: ignore[no-untyped-def]
    rows = [bench.run_scenario(s, bench.backend_for("oracle", s, None), 3) for s in bench.SCENARIOS]
    assert len(rows) == 10
    assert all(r.v1_parser_broken for r in rows), [
        r.scenario for r in rows if not r.v1_parser_broken
    ]
    assert all(r.healed for r in rows), [
        (r.scenario, r.attempt_failures, r.failure) for r in rows if not r.healed
    ]
    assert all(r.slim_sku_coverage == 1.0 for r in rows)
    summary = bench.summarize(rows)
    assert summary["heal_success_rate"] == 1.0
    assert summary["cost_per_heal_usd"] is None  # fakes have no cost; never invent one


@pytest.mark.parametrize("name", ["table_to_cards", "json_api"])
def test_null_repair_heals_nothing(bench, name: str) -> None:  # type: ignore[no-untyped-def]
    scenario = next(s for s in bench.SCENARIOS if s.name == name)
    row = bench.run_scenario(scenario, bench.backend_for("null", scenario, None), 2)
    assert not row.healed
    assert row.status == "extracted"
    assert row.attempts == 2


def test_heldout_catalog_differs(bench) -> None:  # type: ignore[no-untyped-def]
    train, heldout = bench.truth(bench.TRAIN_SEED), bench.truth(bench.HELDOUT_SEED)
    assert {r["sku"] for r in train}.isdisjoint({r["sku"] for r in heldout})


@pytest.mark.parametrize(
    "recording",
    [
        "openai-compat-gpt-oss-20b__gpt-oss-20b-20261126T104903Z.json",
        "openai-compat-gpt-oss-20b__qwen3-coder-next-latest-20261126T105437Z.json",
    ],
)
def test_live_recordings_replay_offline(bench, recording: str) -> None:  # type: ignore[no-untyped-def]
    """The committed local-model runs replay without a server and give the
    same result: the recorded replies go through the real gates and sandbox."""
    from parsemend import ReplayLLM

    replay = ReplayLLM(BENCH / "recordings" / recording)
    rows = [bench.run_scenario(s, replay, 3) for s in bench.SCENARIOS]
    assert sum(r.healed for r in rows) == 10
