"""Heal control: cooldown with backoff, fingerprint dedupe, budget, and locking.

Time is an injected clock, so no test sleeps to wait out a cooldown. The
concurrency tests use FakeLLM's ``delay`` so that callers really overlap.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import threading
from pathlib import Path
from typing import Any

import pytest

from parsemend import (
    FakeLLM,
    FileStore,
    HealError,
    HealPolicy,
    HealState,
    LLMError,
    MemoryStore,
    Mender,
    MendResult,
    in_range,
    min_records,
    unique,
)
from parsemend._locks import HealLock
from parsemend.llm.base import LLMRequest, LLMResponse
from parsemend.store import LastGood, StoredParser

from .conftest import GOOD_V2, ITEMS, Product, expected, hand_parser, page_v1, page_v2

VALIDATORS = [min_records(3), unique("sku"), in_range("price", 0.01, 1000)]
BAD = "import os\ndef parse(raw):\n    return []\n"  # rejected by the static gate
OTHER_ITEMS = [(f"Q{i:03d}", f"Other {i}", i * 2.5) for i in range(1, 7)]


def page_v3(items: list[tuple[str, str, float]] = ITEMS) -> str:
    """A third layout (a table), so a new fingerprint."""
    rows = "".join(f'<tr data-k="{s}"><td>{n}</td><td>{p}</td></tr>' for s, n, p in items)
    return f"<html><body><table>{rows}</table></body></html>"


class Clock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> Clock:
    return Clock()


def policy(clock: Clock, **kw: Any) -> HealPolicy:
    options: dict[str, Any] = {
        "cooldown": 60.0,
        "backoff_factor": 2.0,
        "max_cooldown": 600.0,
        "jitter": 0.0,
        "clock": clock,
        "random": lambda: 0.5,
    }
    options.update(kw)
    return HealPolicy(**options)


def make(store: Any, llm: Any, heal_policy: HealPolicy, **kw: Any) -> Mender[Product]:
    kw.setdefault("raise_on_failure", False)
    return Mender(
        "shop",
        Product,
        parser=hand_parser,
        validators=VALIDATORS,
        store=store,
        llm=llm,
        heal_policy=heal_policy,
        **kw,
    )


def failing_llm(**kw: Any) -> FakeLLM:
    """Extraction works, every repair is rejected: each heal ends 'extracted'."""
    return FakeLLM(extract=expected(), repairs=[BAD], **kw)


def repair_calls(llm: FakeLLM) -> int:
    return sum(1 for c in llm.calls if c.purpose == "repair")


# ------------------------------------------------------------------ backoff


def test_backoff_formula() -> None:
    p = HealPolicy(cooldown=10, backoff_factor=3, max_cooldown=200, jitter=0.0)
    assert [p.backoff(n) for n in range(6)] == [0, 10, 30, 90, 200, 200]
    low = HealPolicy(cooldown=100, jitter=0.25, random=lambda: 0.0)
    high = HealPolicy(cooldown=100, jitter=0.25, random=lambda: 0.999999)
    assert low.backoff(1) == pytest.approx(75)
    assert high.backoff(1) == pytest.approx(125, abs=1e-3)
    assert HealPolicy(cooldown=0).backoff(5) == 0


def test_policy_validation() -> None:
    for bad in (
        {"cooldown": -1},
        {"backoff_factor": 0.5},
        {"jitter": 1.0},
        {"max_heals": -1},
        {"max_cost_usd": -0.01},
        {"budget_window": 0},
        {"lock_timeout": -1},
    ):
        with pytest.raises(ValueError):
            HealPolicy(**bad)


def test_failed_heal_backs_off_exponentially(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(store, llm, policy(clock, dedupe_fingerprints=False), max_attempts=1)

    first = mender.run(page_v2())
    assert first.status == "extracted"  # data fresh; the repair failed
    assert first.skipped is None
    assert repair_calls(llm) == 1
    state = mender.heal_state()
    assert state.consecutive_failures == 1
    assert state.next_heal_at == clock.now + 60

    # During the cooldown: no LLM call, last good (the extracted records) served.
    clock.advance(59)
    second = mender.run(page_v2())
    assert second.status == "skipped"
    assert not second.ok
    assert second.skipped is not None
    assert second.skipped.reason == "cooldown"
    assert second.skipped.retry_at == state.next_heal_at
    assert [p.model_dump() for p in second.records] == expected()
    assert repair_calls(llm) == 1
    assert "heal skipped (cooldown): 1 consecutive failed heal;" in second.explain()
    assert "serving last good data" in second.explain()

    # Each further failure doubles the wait, up to max_cooldown.
    waits = []
    for _ in range(5):
        clock.advance(mender.heal_state().next_heal_at - clock.now)  # type: ignore[operator]
        assert mender.run(page_v2()).status == "extracted"
        state = mender.heal_state()
        waits.append(state.next_heal_at - clock.now)  # type: ignore[operator]
        clock.advance(waits[-1] - 1)
        assert mender.run(page_v2()).skipped is not None  # one second early: still waiting
    assert waits == [120, 240, 480, 600, 600]
    assert mender.heal_state().consecutive_failures == 6
    assert repair_calls(llm) == 6


def test_jitter_is_applied_once_and_persisted(store: MemoryStore, clock: Clock) -> None:
    mender = make(
        store,
        failing_llm(),
        policy(clock, jitter=0.5, random=lambda: 0.0, dedupe_fingerprints=False),
        max_attempts=1,
    )
    mender.run(page_v2())
    assert mender.heal_state().next_heal_at == clock.now + 30  # 60 * (1 - 0.5)
    clock.advance(30)
    assert mender.run(page_v2()).skipped is None


def test_working_parser_resets_the_cooldown(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(store, llm, policy(clock), max_attempts=1)
    mender.run(page_v2())
    assert mender.heal_state().troubled

    assert mender.run(page_v1()).status == "parsed"  # the site rolled back
    state = mender.heal_state()
    assert state.consecutive_failures == 0
    assert state.next_heal_at is None
    assert state.last_success_at == clock.now

    # A new break heals at once instead of waiting out the old cooldown.
    assert mender.run(page_v3()).skipped is None
    assert repair_calls(llm) == 2


def test_successful_heal_resets_failures(store: MemoryStore, clock: Clock) -> None:
    llm = FakeLLM(extract=expected(), repairs=[BAD, GOOD_V2])
    mender = make(store, llm, policy(clock, dedupe_fingerprints=False), max_attempts=1)
    assert mender.run(page_v2()).status == "extracted"
    clock.advance(60)
    healed = mender.run(page_v2())
    assert healed.status == "repaired"
    state = mender.heal_state()
    assert state.consecutive_failures == 0
    assert state.next_heal_at is None
    assert state.last_outcome == "repaired"


# -------------------------------------------------------------- fingerprints


def test_known_bad_layout_is_not_healed_again(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(store, llm, policy(clock, fingerprint_ttl=3600), max_attempts=1)
    mender.run(page_v2())
    clock.advance(61)  # cooldown over

    # Same layout, different data: still a known failure.
    again = mender.run(page_v2(OTHER_ITEMS))
    assert again.status == "skipped"
    assert again.skipped is not None
    assert again.skipped.reason == "fingerprint"
    assert "a heal already failed on this layout (1m ago)" in again.skipped.detail
    assert again.skipped.retry_at == clock.now - 61 + 3600
    assert "heal skipped (fingerprint)" in again.explain()
    assert repair_calls(llm) == 1

    # A different layout is healed.
    assert mender.run(page_v3()).skipped is None
    assert repair_calls(llm) == 2

    # Once the TTL has passed, the first layout may be tried again.
    clock.advance(3600)
    assert mender.run(page_v2()).skipped is None
    assert repair_calls(llm) == 3


def test_fingerprint_memory_survives_until_reset(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(store, llm, policy(clock, fingerprint_ttl=None), max_attempts=1)
    mender.run(page_v2())
    clock.advance(365 * 86400)
    skipped = mender.run(page_v2()).skipped
    assert skipped is not None
    assert skipped.reason == "fingerprint"
    assert "until reset" in skipped.detail
    mender.reset_heal_state()
    assert mender.heal_state().failed_fingerprints == {}
    assert mender.run(page_v2()).skipped is None


def test_backend_errors_do_not_mark_the_layout(store: MemoryStore, clock: Clock) -> None:
    class Down:
        def complete(self, request: LLMRequest) -> LLMResponse:
            raise LLMError("503 overloaded")

    mender = make(store, Down(), policy(clock))
    result = mender.run(page_v2())
    assert result.status == "stale"
    state = mender.heal_state()
    assert state.consecutive_failures == 1  # backs off...
    assert state.failed_fingerprints == {}  # ...but the layout is not blamed
    clock.advance(60)
    assert mender.run(page_v2()).skipped is None


def test_repair_errors_only_from_backend_do_not_mark_the_layout(
    store: MemoryStore, clock: Clock
) -> None:
    class RepairDown:
        inner = FakeLLM(extract=expected())

        def complete(self, request: LLMRequest) -> LLMResponse:
            if request.purpose == "repair":
                raise LLMError("refused")
            return self.inner.complete(request)

    mender = make(store, RepairDown(), policy(clock))
    assert mender.run(page_v2()).status == "extracted"
    assert mender.heal_state().failed_fingerprints == {}
    assert mender.heal_state().consecutive_failures == 1


def test_explicit_heal_ignores_cooldown_and_fingerprint(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(store, llm, policy(clock), max_attempts=1)
    mender.run(page_v2())
    assert mender.run(page_v2()).skipped is not None
    assert mender.heal(page_v2()).skipped is None
    assert repair_calls(llm) == 2


# -------------------------------------------------------------------- budget


def test_max_heals_per_window(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm()
    mender = make(
        store,
        llm,
        HealPolicy.disabled(max_heals=2, budget_window=3600, clock=clock),
        max_attempts=1,
    )
    assert mender.run(page_v2()).skipped is None
    clock.advance(10)
    assert mender.run(page_v2()).skipped is None
    clock.advance(10)
    third = mender.run(page_v2())
    assert third.status == "skipped"
    assert third.skipped is not None
    assert third.skipped.reason == "budget"
    assert third.skipped.detail == "2 of 2 heals used in the last 1h"
    assert third.skipped.retry_at == clock.now - 20 + 3600
    assert "heal skipped (budget): 2 of 2 heals used in the last 1h" in third.explain()
    # Explicit heal() does not bypass the budget.
    assert mender.heal(page_v2()).skipped is not None
    assert repair_calls(llm) == 2

    clock.advance(3600 - 20 + 1)  # the first heal leaves the window
    assert mender.run(page_v2()).skipped is None
    assert repair_calls(llm) == 3


def test_max_cost_per_window_is_predictive(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm(cost_usd=0.01)  # 1 extract + 3 repairs = $0.04 per heal
    mender = make(store, llm, HealPolicy.disabled(max_cost_usd=0.10, clock=clock))
    first = mender.run(page_v2())
    assert first.heal is not None
    assert first.heal.cost_usd == pytest.approx(0.04)
    assert mender.run(page_v2()).skipped is None  # $0.04 + ~$0.04 <= $0.10
    third = mender.run(page_v2())  # $0.08 + ~$0.04 > $0.10: would overshoot
    assert third.skipped is not None
    assert third.skipped.reason == "budget"
    assert "est. $0.0800 of $0.1000 spent in the last 1d" in third.skipped.detail
    assert "another heal would cost about $0.0400" in third.skipped.detail
    assert len(llm.calls) == 8
    ledger = mender.heal_state().ledger
    assert [e.cost_usd for e in ledger] == pytest.approx([0.04, 0.04])
    assert [e.outcome for e in ledger] == ["extracted", "extracted"]


def test_budget_skip_raises_heal_error_with_last_good(store: MemoryStore, clock: Clock) -> None:
    mender = make(
        store,
        failing_llm(),
        HealPolicy.disabled(max_heals=0, clock=clock),
        raise_on_failure=True,
    )
    mender.run(page_v1())  # some last good data
    with pytest.raises(HealError) as info:
        mender.run(page_v2())
    err = info.value
    assert "every parser failed and healing was skipped: heal skipped (budget)" in str(err)
    assert "Falling back to 8 last good records" in str(err)
    assert err.result.status == "skipped"
    assert [p.model_dump() for p in err.last_good] == expected()


def test_extract_during_cooldown_keeps_data_fresh(store: MemoryStore, clock: Clock) -> None:
    def records(request: LLMRequest) -> list[dict[str, Any]]:
        return expected(OTHER_ITEMS) if "Q001" in request.prompt else expected()

    llm = FakeLLM(extract=records, repairs=[BAD], cost_usd=0.01)
    mender = make(
        store,
        llm,
        policy(clock, extract_during_cooldown=True, max_cost_usd=1.0),
        max_attempts=1,
    )
    mender.run(page_v2())
    calls = len(llm.calls)
    result = mender.run(page_v2(OTHER_ITEMS))  # prices changed; layout is known-bad
    assert result.status == "extracted"
    assert result.ok
    assert result.skipped is not None
    assert result.skipped.reason == "fingerprint"
    assert [p.model_dump() for p in result.records] == expected(OTHER_ITEMS)
    assert [c.purpose for c in llm.calls[calls:]] == ["extract"]  # no repair call
    assert "heal skipped (fingerprint)" in result.explain()
    assert "extract: 6 records" in result.explain()
    state = mender.heal_state()
    assert [(e.kind, e.outcome) for e in state.ledger] == [
        ("heal", "extracted"),
        ("extract", "extracted"),
    ]
    assert state.consecutive_failures == 1  # an extraction is not a heal attempt


def test_extract_during_cooldown_respects_the_dollar_budget(
    store: MemoryStore, clock: Clock
) -> None:
    llm = failing_llm(cost_usd=0.01)
    mender = make(
        store,
        llm,
        policy(clock, extract_during_cooldown=True, max_cost_usd=0.045),
        max_attempts=3,
    )
    mender.run(page_v2())  # $0.04
    calls = len(llm.calls)
    result = mender.run(page_v2())
    assert result.status == "skipped"
    assert len(llm.calls) == calls


# ---------------------------------------------------------------- persistence


def test_state_is_shared_through_a_file_store(tmp_path: Path, clock: Clock) -> None:
    llm = failing_llm()
    make(FileStore(tmp_path), llm, policy(clock), max_attempts=1).run(page_v2())
    assert (tmp_path / "shop" / "heal_state.json").is_file()
    other = make(FileStore(tmp_path), llm, policy(clock), max_attempts=1)  # e.g. a new process
    skipped = other.run(page_v2()).skipped
    assert skipped is not None
    assert skipped.reason == "fingerprint"
    assert repair_calls(llm) == 1


def test_heal_state_round_trip_and_tolerance() -> None:
    state = HealState.from_dict(
        {
            "consecutive_failures": 2,
            "next_heal_at": 5,
            "failed_fingerprints": {"a": 1, "b": "junk"},
            "ledger": [{"at": 1, "kind": "heal", "cost_usd": 0.5}, {"at": "x"}, "junk"],
        }
    )
    assert state.consecutive_failures == 2
    assert state.next_heal_at == 5.0
    assert state.failed_fingerprints == {"a": 1.0}
    assert len(state.ledger) == 1
    assert HealState.from_dict(state.to_dict()) == state
    assert HealState.from_dict(None) == HealState()
    assert HealState.from_dict({"consecutive_failures": "x"}).consecutive_failures == 0


def test_reset_keeps_the_budget_unless_asked(store: MemoryStore, clock: Clock) -> None:
    mender = make(store, failing_llm(), policy(clock), max_attempts=1)
    mender.run(page_v2())
    mender.reset_heal_state()
    state = mender.heal_state()
    assert not state.troubled
    assert len(state.ledger) == 1
    mender.reset_heal_state(budget=True)
    assert mender.heal_state().ledger == []


def test_store_without_heal_state_keeps_it_in_memory(clock: Clock) -> None:
    class MinimalStore:
        """Implements only the ParserStore protocol."""

        def __init__(self) -> None:
            self.inner = MemoryStore()

        def versions(self, name: str) -> list[StoredParser]:
            return self.inner.versions(name)

        def save(self, name: str, code: str, provenance: dict[str, Any]) -> StoredParser:
            return self.inner.save(name, code, provenance)

        def load_last_good(self, name: str) -> LastGood | None:
            return self.inner.load_last_good(name)

        def save_last_good(self, name: str, records: Any, source: str) -> None:
            self.inner.save_last_good(name, records, source)

    store = MinimalStore()
    llm = failing_llm()
    make(store, llm, policy(clock), max_attempts=1).run(page_v2())
    assert make(store, llm, policy(clock), max_attempts=1).run(page_v2()).skipped is not None
    assert repair_calls(llm) == 1


def test_crash_mid_heal_is_recorded_and_releases_the_lock(tmp_path: Path, clock: Clock) -> None:
    class BrokenSave(FileStore):
        def save(self, name: str, code: str, provenance: dict[str, Any]) -> StoredParser:
            raise OSError("disk full")

    store = BrokenSave(tmp_path)
    llm = FakeLLM(extract=expected(), repairs=[GOOD_V2])
    mender = make(store, llm, policy(clock))
    with pytest.raises(OSError, match="disk full"):
        mender.run(page_v2())
    state = mender.heal_state()
    assert [e.outcome for e in state.ledger] == ["interrupted"]
    assert state.consecutive_failures == 1
    assert state.failed_fingerprints == {}
    held = HealLock(store.lock_key("shop"), lambda: store.heal_lock("shop")).acquire(0)
    assert held is not None
    held.release()


# ---------------------------------------------------------------- sync/async


def _scenario(run: Any, clock: Clock) -> list[tuple[str, str | None]]:
    out = []
    steps = [(page_v2(), 0), (page_v3(), 30), (page_v2(OTHER_ITEMS), 31), (page_v3(), 0)]
    for page, wait in steps:
        clock.advance(wait)
        result: MendResult[Product] = run(page)
        out.append((result.status, result.skipped.reason if result.skipped else None))
    return out


def test_sync_and_async_paths_behave_identically() -> None:
    sync_clock, async_clock = Clock(), Clock()
    sync = make(MemoryStore(), failing_llm(), policy(sync_clock), max_attempts=1)
    amender = make(MemoryStore(), failing_llm(), policy(async_clock), max_attempts=1)
    expected_trace = [
        ("extracted", None),
        ("skipped", "cooldown"),
        ("skipped", "fingerprint"),
        ("extracted", None),
    ]
    assert _scenario(sync.run, sync_clock) == expected_trace
    assert _scenario(lambda raw: asyncio.run(amender.arun(raw)), async_clock) == expected_trace
    assert sync.heal_state().to_dict() == amender.heal_state().to_dict()


# --------------------------------------------------------------- concurrency


def _run_threads(menders: list[Mender[Product]], raw: str) -> list[MendResult[Product]]:
    barrier = threading.Barrier(len(menders))
    results: list[MendResult[Product]] = []
    errors: list[BaseException] = []
    guard = threading.Lock()

    def work(mender: Mender[Product]) -> None:
        barrier.wait()
        try:
            result = mender.run(raw)
        except BaseException as e:  # pragma: no cover - reported below
            errors.append(e)
            return
        with guard:
            results.append(result)

    threads = [threading.Thread(target=work, args=(m,)) for m in menders]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    return results


@pytest.mark.parametrize("shared", [True, False], ids=["one-mender", "mender-per-thread"])
def test_concurrent_threads_heal_once(tmp_path: Path, clock: Clock, shared: bool) -> None:
    llm = FakeLLM(extract=expected(), repairs=[GOOD_V2], delay=0.2)
    first = make(FileStore(tmp_path), llm, policy(clock))
    menders = [first if shared else make(FileStore(tmp_path), llm, policy(clock)) for _ in range(6)]
    results = _run_threads(menders, page_v2())
    assert sorted(r.status for r in results) == ["parsed"] * 5 + ["repaired"]
    assert {r.parser for r in results} == {"v0001"}
    # The waiters started before v0001 existed and picked it up after the lock.
    assert all(
        [t.parser for t in r.trials] == ["hand", "v0001"] for r in results if r.status == "parsed"
    )
    assert [c.purpose for c in llm.calls] == ["extract", "repair"]
    assert len(FileStore(tmp_path).versions("shop")) == 1


def test_concurrent_threads_after_a_failed_heal_wait_and_skip(tmp_path: Path, clock: Clock) -> None:
    llm = failing_llm(delay=0.1)
    menders = [make(FileStore(tmp_path), llm, policy(clock), max_attempts=1) for _ in range(5)]
    results = _run_threads(menders, page_v2())
    assert sorted(r.status for r in results) == ["extracted"] + ["skipped"] * 4
    skipped = [r for r in results if r.status == "skipped"]
    # The waiters see the failure and serve the records it extracted.
    assert all(r.skipped and r.skipped.reason == "fingerprint" for r in skipped)
    assert all([p.model_dump() for p in r.records] == expected() for r in skipped)
    assert repair_calls(llm) == 1


def test_concurrent_async_tasks_heal_once(store: MemoryStore, clock: Clock) -> None:
    llm = FakeLLM(extract=expected(), repairs=[GOOD_V2], delay=0.2)
    mender = make(store, llm, policy(clock))

    async def main() -> list[MendResult[Product]]:
        return list(await asyncio.gather(*(mender.arun(page_v2()) for _ in range(6))))

    results = asyncio.run(main())
    assert sorted(r.status for r in results) == ["parsed"] * 5 + ["repaired"]
    assert [c.purpose for c in llm.calls] == ["extract", "repair"]


def test_async_waiters_do_not_block_the_event_loop(store: MemoryStore, clock: Clock) -> None:
    llm = failing_llm(delay=0.3)
    mender = make(store, llm, policy(clock), max_attempts=1)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(20):
            await asyncio.sleep(0.02)
            ticks += 1

    async def main() -> list[Any]:
        return list(await asyncio.gather(mender.arun(page_v2()), mender.arun(page_v2()), ticker()))

    first, second, _ = asyncio.run(main())
    assert sorted([first.status, second.status]) == ["extracted", "skipped"]
    assert ticks == 20
    assert repair_calls(llm) == 1


def test_lock_timeout_zero_skips_while_another_heal_runs(tmp_path: Path, clock: Clock) -> None:
    store = FileStore(tmp_path)
    llm = failing_llm()
    mender = make(store, llm, policy(clock, lock_timeout=0))
    held = HealLock(store.lock_key("shop"), lambda: store.heal_lock("shop")).acquire(0)
    assert held is not None
    try:
        result = mender.run(page_v2())
        assert result.status == "skipped"
        assert result.skipped is not None
        assert result.skipped.reason == "in_progress"
        assert "did not finish within 0s" in result.skipped.detail
        assert llm.calls == []
        assert asyncio.run(mender.arun(page_v2())).skipped is not None
    finally:
        held.release()
    assert mender.run(page_v2()).skipped is None


def _process_worker(root: str, mode: str, go: Any, out: Any) -> None:
    """Runs in a separate (spawned) process."""
    if mode == "good":
        llm = FakeLLM(extract=expected(), repairs=[GOOD_V2], delay=0.5)
    else:
        llm = FakeLLM(extract=expected(), repairs=[BAD], delay=0.5)
    mender = Mender(
        "shop",
        Product,
        parser=hand_parser,
        validators=VALIDATORS,
        store=FileStore(root),
        llm=llm,
        max_attempts=1,
        raise_on_failure=False,
    )
    go.wait(60)  # both processes are imported and ready: start together
    result = mender.run(page_v2())
    out.put(
        (
            result.status,
            result.skipped.reason if result.skipped else None,
            [c.purpose for c in llm.calls],
            [t.parser for t in result.trials],
        )
    )


@pytest.mark.parametrize("mode", ["good", "bad"])
def test_two_processes_heal_once(tmp_path: Path, mode: str) -> None:
    ctx = multiprocessing.get_context("spawn")
    go = ctx.Barrier(2)
    out = ctx.Queue()
    procs = [
        ctx.Process(target=_process_worker, args=(str(tmp_path), mode, go, out)) for _ in range(2)
    ]
    for p in procs:
        p.start()
    reports = [out.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    statuses = sorted((status, reason) for status, reason, _, _ in reports)
    calls = sorted(purpose for _, _, purposes, _ in reports for purpose in purposes)
    if mode == "good":
        # One process heals; the other waits on the file lock, then uses v0001.
        assert statuses == [("parsed", None), ("repaired", None)]
        (waiter,) = [trials for status, _, _, trials in reports if status == "parsed"]
        assert waiter == ["hand", "v0001"]  # v0001 did not exist when it started
        assert len(FileStore(tmp_path).versions("shop")) == 1
    else:
        # One process heals and fails; the other sees the failure and skips.
        assert statuses == [("extracted", None), ("skipped", "fingerprint")]
        state = HealState.from_dict(FileStore(tmp_path).load_heal_state("shop"))
        assert state.consecutive_failures == 1
        assert len(state.ledger) == 1
    assert calls == ["extract", "repair"]
