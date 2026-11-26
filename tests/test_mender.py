from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from parsemend import (
    FakeLLM,
    FileStore,
    HealError,
    LLMError,
    MemoryStore,
    Mender,
    in_range,
    mendable,
    min_records,
    unique,
)
from parsemend.llm.base import LLMRequest, LLMResponse

from .conftest import GOOD_V2, ITEMS, Product, expected, hand_parser, page_v1, page_v2

VALIDATORS = [min_records(3), unique("sku"), in_range("price", 0.01, 1000)]


def make(store: Any, llm: Any = None, **kw: Any) -> Mender[Product]:
    return Mender(
        "shop", Product, parser=hand_parser, validators=VALIDATORS, store=store, llm=llm, **kw
    )


def oracle(
    repairs: list[str] | None = None, records: list[dict[str, Any]] | None = None
) -> FakeLLM:
    return FakeLLM(
        extract=records if records is not None else expected(), repairs=repairs or [GOOD_V2]
    )


# ------------------------------------------------------------------ happy paths


def test_hand_parser_ok_makes_no_llm_calls(store: MemoryStore) -> None:
    llm = oracle()
    result = make(store, llm).run(page_v1())
    assert result.status == "parsed"
    assert result.parser == "hand"
    assert result.ok
    assert [p.model_dump() for p in result.records] == expected()
    assert llm.calls == []
    assert store.load_last_good("shop").source == "hand"  # type: ignore[union-attr]


def test_heal_then_reuse_stored_parser(store: MemoryStore) -> None:
    llm = oracle()
    mender = make(store, llm)
    mender.run(page_v1())

    healed = mender.run(page_v2())
    assert healed.status == "repaired"
    assert healed.parser == "v0001"
    assert [p.model_dump() for p in healed.records] == expected()
    assert [c.purpose for c in llm.calls] == ["extract", "repair"]
    assert healed.heal is not None
    assert healed.heal.accepted_version == "v0001"

    again = mender.run(page_v2())
    assert again.status == "parsed"
    assert again.parser == "v0001"
    assert len(llm.calls) == 2  # no new calls: the stored parser is tried first


def test_stored_parser_failure_falls_back_to_hand(store: MemoryStore) -> None:
    mender = make(store, oracle())
    mender.run(page_v2())  # bootstraps v0001 for the v2 layout
    result = mender.run(page_v1())  # site rolled back: v0001 fails, hand works
    assert result.status == "parsed"
    assert result.parser == "hand"
    assert [t.parser for t in result.trials] == ["v0001", "hand"]
    assert not result.trials[0].ok


def test_prefer_hand(store: MemoryStore) -> None:
    mender = make(store, oracle())
    mender.run(page_v2())
    result = make(store, oracle(), prefer_stored=False).run(page_v2())
    assert [t.parser for t in result.trials] == ["hand", "v0001"]


def test_bootstrap_without_hand_parser(store: MemoryStore) -> None:
    mender = Mender("shop", Product, validators=VALIDATORS, store=store, llm=oracle())
    result = mender.run(page_v2())
    assert result.status == "repaired"
    assert result.trials == []


def test_heal_skips_existing_parsers(store: MemoryStore) -> None:
    result = make(store, oracle()).heal(page_v2())
    assert result.status == "repaired"
    assert result.trials == []


def test_multiple_pages(store: MemoryStore) -> None:
    pages = [page_v2(ITEMS[:4]), page_v2(ITEMS[4:])]
    llm = oracle()
    result = make(store, llm).run(pages)
    assert result.status == "repaired"
    assert len(result.records) == 8
    assert sum(1 for c in llm.calls if c.purpose == "extract") == 2


def test_bytes_input(store: MemoryStore) -> None:
    assert make(store).run(page_v1().encode()).status == "parsed"


# ------------------------------------------------------------------ the gates


HARDCODED = (
    "def parse(raw):\n    return "
    + repr([{"sku": s, "name": n, "price": p} for s, n, p in ITEMS])
    + "\n"
)
WRONG_PRICE = GOOD_V2.replace("float(price)", "float(price) * 100")
MISSING_FIELD = GOOD_V2.replace('"name": card.h3.get_text(strip=True), ', "")
CRASHES = GOOD_V2.replace("card.h3", "card.h9")
SLOW = "def parse(raw):\n    while True:\n        pass\n"
DUPES = GOOD_V2.replace('card["data-id"]', '"same"')


@pytest.mark.parametrize(
    ("bad", "gate", "hint"),
    [
        ("import os\ndef parse(raw):\n    return []\n", "static", "import of 'os'"),
        ("def parse(raw) return []", "static", "syntax error"),
        (CRASHES, "sandbox", "AttributeError"),
        (SLOW, "sandbox", "timed out"),
        (HARDCODED, "control", "parse('') returned 8 records"),
        (MISSING_FIELD, "schema", "name"),
        (WRONG_PRICE, "agreement", "price"),
        (DUPES, "agreement", "reproduced 0/8"),
    ],
)
def test_each_gate_rejects_and_feeds_back(
    store: MemoryStore, bad: str, gate: str, hint: str
) -> None:
    from parsemend import SandboxLimits

    llm = oracle(repairs=[bad, GOOD_V2])
    result = make(store, llm, limits=SandboxLimits(timeout=3)).run(page_v2())
    assert result.status == "repaired"
    first, second = result.heal.attempts  # type: ignore[union-attr]
    assert not first.accepted
    failed = next(g for g in first.gates if not g.passed)
    assert failed.name == gate
    assert hint in failed.detail
    assert second.accepted
    # The failure reason and the failed code are sent with the next request.
    retry = [c for c in llm.calls if c.purpose == "repair"][1]
    assert "Attempt 1:" in retry.prompt
    assert hint in retry.prompt


def test_validators_gate(store: MemoryStore) -> None:
    # Agreement threshold low enough that a parser dropping most rows passes it,
    # but a validator catches the drop.
    two_only = GOOD_V2.replace('soup.select("article.card")', 'soup.select("article.card")[:2]')
    llm = oracle(repairs=[two_only, GOOD_V2])
    result = make(store, llm, min_agreement=0.2).run(page_v2())
    failed = next(g for g in result.heal.attempts[0].gates if not g.passed)  # type: ignore[union-attr]
    assert failed.name == "validators"
    assert "only 2 records" in failed.detail


def test_all_gates_recorded_in_provenance(file_store: FileStore) -> None:
    make(file_store, oracle()).run(page_v2())
    (stored,) = file_store.versions("shop")
    prov = stored.provenance
    assert [g["name"] for g in prov["gates"]] == [
        "static",
        "sandbox",
        "control",
        "schema",
        "agreement",
        "validators",
    ]
    assert prov["agreement"]["recall"] == 1.0
    assert prov["model"] == "fake"
    assert prov["backend"] == "FakeLLM"
    assert len(prov["input_sha256"]) == 64
    assert prov["previous_parser"] == "hand"


# ----------------------------------------------------------------- fallbacks


def test_repair_exhausted_serves_extracted_records(store: MemoryStore) -> None:
    llm = oracle(repairs=["import os\ndef parse(raw):\n    return []\n"])
    result = make(store, llm, max_attempts=2).run(page_v2())
    assert result.status == "extracted"
    assert result.ok
    assert [p.model_dump() for p in result.records] == expected()
    assert len(result.heal.attempts) == 2  # type: ignore[union-attr]
    assert store.versions("shop") == []
    assert store.load_last_good("shop").source == "extracted"  # type: ignore[union-attr]


def test_bad_extraction_raises_with_last_good(store: MemoryStore) -> None:
    mender = make(store, oracle(records=[]))
    mender.run(page_v1())
    with pytest.raises(HealError) as info:
        mender.run(page_v2())
    err = info.value
    assert "extracted records failed validation" in str(err)
    assert "Falling back to 8 last good records" in str(err)
    assert [p.model_dump() for p in err.last_good] == expected()
    assert err.result.status == "stale"
    assert not err.result.ok


def test_no_llm_raises(store: MemoryStore) -> None:
    with pytest.raises(HealError, match="healing is disabled") as info:
        make(store).run(page_v2())
    assert info.value.last_good == []
    assert "There is no last good data" in str(info.value)


def test_raise_on_failure_false_returns_stale(store: MemoryStore) -> None:
    mender = make(store, raise_on_failure=False)
    mender.run(page_v1())
    result = mender.run(page_v2())
    assert result.status == "stale"
    assert not result.ok
    assert len(result.records) == 8
    assert result.stale_since
    assert "serving last good data" in result.explain()


class FailingLLM:
    def __init__(self, fail_on: str) -> None:
        self.fail_on = fail_on
        self.inner = oracle()

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.purpose == self.fail_on:
            raise LLMError("refused")
        return self.inner.complete(request)


def test_llm_error_during_extraction(store: MemoryStore) -> None:
    with pytest.raises(HealError, match="refused"):
        make(store, FailingLLM("extract")).run(page_v2())


def test_llm_error_during_repair_stops_retrying(store: MemoryStore) -> None:
    result = make(store, FailingLLM("repair")).run(page_v2())
    assert result.status == "extracted"
    (attempt,) = result.heal.attempts  # type: ignore[union-attr]
    assert attempt.gates[0].name == "llm"


def test_count_drop_against_last_good_triggers_heal(store: MemoryStore) -> None:
    mender = make(store, oracle(records=expected()[:3]))
    mender.run(page_v1())
    with pytest.raises(HealError):
        # 3 records (>= min_records) but < 50% of the last good 8: suspicious.
        mender.run(page_v1(ITEMS[:3]))


def test_schema_mismatch_from_hand_parser(store: MemoryStore) -> None:
    def bad_hand(raw: str) -> list[dict[str, Any]]:
        return [{"sku": "A", "name": "x", "price": "not a number"}] * 5

    mender = Mender("shop", Product, parser=bad_hand, store=store)
    with pytest.raises(HealError, match="do not match the schema"):
        mender.run(page_v1())


def test_hand_parser_exception(store: MemoryStore) -> None:
    def boom(raw: str) -> list[dict[str, Any]]:
        raise KeyError("data-sku")

    with pytest.raises(HealError, match="raised KeyError"):
        Mender("shop", Product, parser=boom, store=store).run(page_v1())


def test_tampered_stored_parser_is_not_run(file_store: FileStore) -> None:
    llm = oracle()
    make(file_store, llm).run(page_v2())
    path = file_store.root / "shop" / "parsers" / "v0001.py"
    path.write_text(path.read_text().replace("float(price)", "float(price) * 2"))
    result = make(file_store, llm).run(page_v2())
    # v0001 is skipped, hand fails, and it heals again into v0002.
    assert result.status == "repaired"
    assert result.parser == "v0002"
    assert [t.parser for t in result.trials] == ["hand"]


# ---------------------------------------------------------------------- async


def test_async_matches_sync(tmp_path: Path) -> None:
    sync_store, async_store = MemoryStore(), MemoryStore()
    sync = make(sync_store, oracle()).run(page_v2())
    amender = make(async_store, oracle())
    result = asyncio.run(amender.arun(page_v2()))
    assert result.status == sync.status == "repaired"
    assert result.records == sync.records
    assert [a.accepted for a in result.heal.attempts] == [a.accepted for a in sync.heal.attempts]  # type: ignore[union-attr]
    assert asyncio.run(amender.aparse(page_v2())) == sync.records


def test_async_uses_acomplete_and_sync_backend_fallback(store: MemoryStore) -> None:
    class SyncOnly:
        def __init__(self) -> None:
            self.inner = oracle()

        def complete(self, request: LLMRequest) -> LLMResponse:
            return self.inner.complete(request)

    result = asyncio.run(make(store, SyncOnly()).arun(page_v2()))
    assert result.status == "repaired"


def test_async_only_backend_in_sync_mode(store: MemoryStore) -> None:
    class AsyncOnly:
        async def acomplete(self, request: LLMRequest) -> LLMResponse:
            return oracle().complete(request)

    with pytest.raises(HealError, match="async-only"):
        make(store, AsyncOnly()).run(page_v2())
    assert asyncio.run(make(MemoryStore(), AsyncOnly()).arun(page_v2())).status == "repaired"


# ------------------------------------------------------------------- decorator


def test_mendable_decorator(tmp_path: Path) -> None:
    llm = oracle()

    @mendable(schema=Product, validators=VALIDATORS, store=tmp_path, llm=llm)
    def parse_products(raw: str) -> list[dict[str, Any]]:
        """Parse the shop's product list."""
        return hand_parser(raw)

    assert parse_products.__doc__ == "Parse the shop's product list."
    assert [p.model_dump() for p in parse_products(page_v1())] == expected()
    assert parse_products.run(page_v2()).status == "repaired"
    assert parse_products.mender.name.endswith("parse_products")
    assert asyncio.run(parse_products.aparse(page_v2())) == parse_products(page_v2())


# ---------------------------------------------------------------------- misc


def test_prompts_carry_schema_sample_and_reference(store: MemoryStore) -> None:
    llm = oracle()
    make(store, llm, description="Products in the test shop").run(page_v2())
    extract, repair = llm.calls
    assert extract.output_type is not None
    assert "Products in the test shop" in extract.context
    assert 'data-id="S001"' in extract.prompt
    assert '"sku": "S001"' in repair.context
    assert "def hand_parser" in repair.context
    assert 'data-id="S001"' in repair.context
    assert "bs4" in repair.system


def test_constructor_validation() -> None:
    with pytest.raises(TypeError):
        Mender("x", dict)  # type: ignore[type-var]
    with pytest.raises(ValueError, match="min_agreement"):
        Mender("x", Product, min_agreement=0, store=MemoryStore())
    with pytest.raises(ValueError, match="invalid mender name"):
        Mender("../x", Product)


def test_explain_mentions_every_step(store: MemoryStore) -> None:
    llm = oracle(repairs=["import os\ndef parse(raw):\n    return []\n", GOOD_V2])
    text = make(store, llm).run(page_v2()).explain()
    assert "parser hand: failed" in text
    assert "extract: 8 records" in text
    assert "repair attempt 1: rejected - static" in text
    assert "repair attempt 2: accepted" in text
    assert "stored as v0001" in text
    assert "est. cost: n/a" in text


def test_lean_extraction_attrs(store: MemoryStore) -> None:
    from parsemend import LEAN_KEEP_ATTRS

    llm = oracle()
    make(store, llm, extract_keep_attrs=LEAN_KEEP_ATTRS).run(page_v2())
    extract, repair = llm.calls
    assert 'class="card"' not in extract.prompt
    assert 'class="card"' in repair.context  # the repair model still sees the hooks


def test_zero_record_feedback_shows_what_raw_looks_like(store: MemoryStore) -> None:
    """Regression from a live run: the model assumed `raw` still had the
    <document> tags the prompt wraps it in, and returned no records."""
    wrong = GOOD_V2.replace('soup.select("article.card")', 'soup.select("document article.card")')
    llm = oracle(repairs=[wrong, GOOD_V2])
    make(store, llm).run(page_v2())
    retry = [c for c in llm.calls if c.purpose == "repair"][1]
    assert (
        "parse() receives the document exactly as fetched; it begins with '<html>" in retry.prompt
    )
    assert "not part of `raw`" in retry.system
