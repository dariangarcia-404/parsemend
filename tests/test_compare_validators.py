from __future__ import annotations

import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from parsemend import in_range, max_records, min_records, not_blank, rows, unique
from parsemend.compare import agreement, values_agree
from parsemend.validators import run_validators

from .conftest import Product, expected

# ---------------------------------------------------------------- agreement


def test_identical_records_agree() -> None:
    score = agreement(expected(), expected())
    assert score.recall == score.precision == 1.0
    assert score.matched == 8


def test_partial_recall_and_precision() -> None:
    ref = expected()
    cand = [*ref[:6], {"sku": "X", "name": "Extra", "price": 1.0}]
    score = agreement(cand, ref)
    assert score.recall == pytest.approx(6 / 8)
    assert score.precision == pytest.approx(6 / 7)


def test_numeric_tolerance_and_string_normalisation() -> None:
    ref = [{"sku": "A", "name": "Big  Box", "price": 100.0}]
    assert agreement([{"sku": "A", "name": "big box", "price": 100.5}], ref).recall == 1.0
    assert agreement([{"sku": "A", "name": "big box", "price": 102.0}], ref).recall == 0.0


def test_mismatch_diagnostics_name_the_field() -> None:
    ref = expected()
    cand = [{**r, "price": r["price"] * 100} for r in ref]
    score = agreement(cand, ref, match_on=["sku"])
    assert score.recall == 0
    assert score.field_mismatches == {"price": 8}
    assert "price: expected" in score.examples[0]


def test_compare_subset_of_fields() -> None:
    ref = expected()
    cand = [{**r, "name": "different"} for r in ref]
    assert agreement(cand, ref, match_on=["sku"]).recall == 0
    assert agreement(cand, ref, match_on=["sku"], compare=["sku", "price"]).recall == 1


def test_empty_reference_and_empty_candidate() -> None:
    assert agreement([], []).recall == 0
    score = agreement([], expected())
    assert score.recall == 0
    assert "no records" in score.examples[-1]


def test_duplicates_are_not_double_counted() -> None:
    ref = expected()[:2]
    cand = [ref[0], ref[0]]
    assert agreement(cand, ref).recall == 0.5


def test_values_agree_rules() -> None:
    assert values_agree(None, "")
    assert values_agree(1, 1.0)
    assert not values_agree(True, 1)
    assert values_agree([1, "A"], [1.0, "a"])
    assert not values_agree([1], [1, 2])
    assert values_agree({"a": 1}, {"a": 1.0, "b": None})
    assert values_agree(float("nan"), float("nan"))


records = st.lists(
    st.fixed_dictionaries(
        {
            "sku": st.text(min_size=1, max_size=6),
            "name": st.text(max_size=10),
            "price": st.floats(min_value=0.01, max_value=1e6),
            "qty": st.integers(0, 1000),
        }
    ),
    min_size=1,
    max_size=30,
)


@given(records)
def test_self_agreement_is_perfect(recs: list[dict]) -> None:
    assert agreement(recs, recs).recall == 1.0


@given(records, st.randoms())
def test_agreement_is_order_independent(recs: list[dict], rnd: random.Random) -> None:
    shuffled = recs[:]
    rnd.shuffle(shuffled)
    assert agreement(shuffled, recs).recall == 1.0


# --------------------------------------------------------------- validators


def products(n: int) -> list[Product]:
    return [Product(**r) for r in expected()][:n]


def test_builtin_validators() -> None:
    items = products(8)
    assert run_validators(items, [min_records(5), max_records(10), unique("sku")]).ok
    report = run_validators(items[:2], [min_records(5)])
    assert not report.ok
    assert "only 2 records" in report.problems[0]
    assert not run_validators(items, [max_records(3)]).ok
    dup = [*items, items[0]]
    assert "duplicate" in run_validators(dup, [unique("sku")]).problems[0]


def test_in_range_and_not_blank() -> None:
    items = products(8)
    assert run_validators(items, [in_range("price", 1, 100)]).ok
    assert not run_validators(items, [in_range("price", 5, 100)]).ok
    assert run_validators(items, [in_range("price", 5, 100, min_ratio=0.5)]).ok
    blank = [Product(sku="A", name="", price=1.0), *items]
    assert not run_validators(blank, [not_blank("name")]).ok
    assert run_validators(blank, [not_blank("name", min_ratio=0.8)]).ok


def test_rows_predicate_and_custom_validators() -> None:
    items = products(8)
    cheap = rows(lambda p: p.price < 10 or f"{p.sku} too expensive", min_ratio=1.0, name="cheap")
    report = run_validators(items, [cheap])
    assert not report.ok
    assert "too expensive" in report.problems[0]

    def custom(recs):  # type: ignore[no-untyped-def]
        return ["a", "b"] if len(recs) > 3 else None

    def boom(recs):  # type: ignore[no-untyped-def]
        raise RuntimeError("bug")

    report = run_validators(items, [custom, boom, lambda r: True, lambda r: False])
    assert report.problems[:2] == ["a", "b"]
    assert "raised RuntimeError" in report.problems[2]
    assert "failed" in report.problems[3]


def test_drop_against_last_good() -> None:
    items = products(3)
    assert not run_validators(items, [], last_good_count=8, min_ratio_of_last_good=0.5).ok
    assert run_validators(items, [], last_good_count=6, min_ratio_of_last_good=0.5).ok
    assert run_validators(items, [], last_good_count=8, min_ratio_of_last_good=None).ok
