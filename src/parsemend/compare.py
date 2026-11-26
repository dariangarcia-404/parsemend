"""Measure how well a candidate parser reproduces reference records.

The reference is what the extraction model read off the page. A candidate is
scored by *recall*: the share of reference records it reproduces. Precision
(the share of candidate records that match a reference record) is reported
too, but not gated on, because the extraction model can miss rows (for
example across chunk boundaries) that a correct parser will find.

Two records agree when every compared field agrees:

* numbers within a relative tolerance (default 1%);
* strings equal after whitespace collapsing and case folding;
* ``None`` and ``""`` are treated as equal;
* lists and dicts compared element-wise with the same rules.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Agreement:
    """How a candidate's records compare with the reference records."""

    recall: float
    precision: float
    matched: int
    expected: int
    produced: int
    field_mismatches: dict[str, int] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"reproduced {self.matched}/{self.expected} reference records "
            f"(recall {self.recall:.0%}, precision {self.precision:.0%}, "
            f"{self.produced} produced)"
        )


def values_agree(a: Any, b: Any, rel_tol: float = 0.01) -> bool:
    if _blank(a) and _blank(b):
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(b, str):
        return _norm(a) == _norm(b)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        keys = set(a) | set(b)
        return all(values_agree(a.get(k), b.get(k), rel_tol) for k in keys)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(values_agree(x, y, rel_tol) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def _key(record: Mapping[str, Any], fields: Sequence[str]) -> tuple[Any, ...]:
    out = []
    for f in fields:
        v = record.get(f)
        if isinstance(v, str):
            v = _norm(v)
        elif isinstance(v, float) and v.is_integer():
            v = int(v)
        elif isinstance(v, (list, dict)):
            v = repr(v)
        out.append(v)
    return tuple(out)


def agreement(
    candidate: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
    match_on: Sequence[str] | None = None,
    compare: Sequence[str] | None = None,
    rel_tol: float = 0.01,
) -> Agreement:
    """Score ``candidate`` records against ``reference`` records.

    Args:
        candidate: records from the parser under test (plain dicts).
        reference: records the parser should reproduce.
        match_on: fields that identify a record (e.g. ``["sku"]``). When
            omitted, records are paired by their string, bool and integer
            fields, and floats are compared with tolerance.
        compare: fields that must agree for a match. Default: every field in
            the reference record.
        rel_tol: relative tolerance for numbers.
    """
    if not reference:
        return Agreement(0.0, 0.0, 0, 0, len(candidate))
    fields = list(compare) if compare is not None else sorted({k for r in reference for k in r})
    if match_on:
        index_fields = list(match_on)
    else:
        sample = reference[0]
        index_fields = [
            f for f in fields if not isinstance(sample.get(f), float) and f in sample
        ] or fields[:1]

    pool: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for i, rec in enumerate(candidate):
        pool[_key(rec, index_fields)].append(i)

    used: set[int] = set()
    matched = 0
    mismatches: Counter[str] = Counter()
    examples: list[str] = []
    unmatched_ref: list[int] = []

    for ri, ref in enumerate(reference):
        hit = None
        for ci in pool.get(_key(ref, index_fields), []):
            if ci in used:
                continue
            if all(values_agree(candidate[ci].get(f), ref.get(f), rel_tol) for f in fields):
                hit = ci
                break
        if hit is None:
            # Diagnose: same identity but different values?
            for ci in pool.get(_key(ref, index_fields), []):
                if ci not in used:
                    for f in fields:
                        if not values_agree(candidate[ci].get(f), ref.get(f), rel_tol):
                            mismatches[f] += 1
                            if len(examples) < 5:
                                examples.append(
                                    f"{f}: expected {ref.get(f)!r}, got {candidate[ci].get(f)!r}"
                                )
                    break
            else:
                unmatched_ref.append(ri)
            continue
        used.add(hit)
        matched += 1

    # Records with no identity match at all: pair by position for diagnostics.
    leftovers = [i for i in range(len(candidate)) if i not in used]
    for ri, ci in zip(unmatched_ref, leftovers, strict=False):
        for f in fields:
            if not values_agree(candidate[ci].get(f), reference[ri].get(f), rel_tol):
                mismatches[f] += 1
                if len(examples) < 5:
                    examples.append(
                        f"{f}: expected {reference[ri].get(f)!r}, got {candidate[ci].get(f)!r}"
                        " (paired by position)"
                    )
    if unmatched_ref and not candidate:
        examples.append("the parser returned no records")

    return Agreement(
        recall=matched / len(reference),
        precision=matched / len(candidate) if candidate else 0.0,
        matched=matched,
        expected=len(reference),
        produced=len(candidate),
        field_mismatches=dict(mismatches.most_common()),
        examples=examples,
    )
