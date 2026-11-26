"""Validators decide whether a parser's output can be trusted.

A validator is any callable that takes the list of records and returns its
problems. It may return ``None``, ``True`` or an empty list for "fine", or a
string / list of strings / ``False`` for "broken". Problems are human-readable
and are fed back to the repair model, so make them specific.

The helpers here cover the checks most scrapers need::

    validators=[
        min_records(5),
        unique("sku"),
        in_range("price", 0.5, 10_000, min_ratio=0.95),
        not_blank("name", "url"),
    ]

Schema conformance is not a validator: every record is always validated
against the Pydantic schema first.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")

ValidatorResult = None | bool | str | Iterable[str]
Validator = Callable[[Sequence[Any]], ValidatorResult]


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of running all validators on one set of records."""

    ok: bool
    count: int
    problems: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return f"OK: {self.count} records, all checks passed"
        return f"FAILED: {self.count} records; " + "; ".join(self.problems[:5])


def normalize(result: ValidatorResult, name: str) -> list[str]:
    if result is None or result is True:
        return []
    if result is False:
        return [f"{name} failed"]
    if isinstance(result, str):
        return [result] if result else []
    return [str(p) for p in result if p]


def run_validators(
    records: Sequence[Any],
    validators: Iterable[Validator],
    last_good_count: int | None = None,
    min_ratio_of_last_good: float | None = None,
) -> ValidationReport:
    """Run every validator (a crashing validator counts as a failure)."""
    problems: list[str] = []
    for v in validators:
        name = getattr(v, "__name__", type(v).__name__)
        try:
            problems.extend(normalize(v(records), name))
        except Exception as e:
            problems.append(f"validator {name} raised {type(e).__name__}: {e}")
    if (
        min_ratio_of_last_good is not None
        and last_good_count
        and len(records) < last_good_count * min_ratio_of_last_good
    ):
        problems.append(
            f"record count fell from {last_good_count} (last good run) to {len(records)}"
        )
    return ValidationReport(ok=not problems, count=len(records), problems=problems)


def _get(record: Any, name: str) -> Any:
    if isinstance(record, dict):
        return record.get(name)
    return getattr(record, name, None)


def _named(fn: Validator, name: str) -> Validator:
    fn.__name__ = name  # type: ignore[attr-defined]
    return fn


def min_records(n: int) -> Validator:
    """At least ``n`` records. The single most useful check: broken parsers return zero."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        return None if len(records) >= n else f"only {len(records)} records (expected at least {n})"

    return _named(check, f"min_records({n})")


def max_records(n: int) -> Validator:
    """At most ``n`` records (catches parsers that match far too much)."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        return None if len(records) <= n else f"{len(records)} records (expected at most {n})"

    return _named(check, f"max_records({n})")


def unique(*fields: str) -> Validator:
    """The combination of ``fields`` is unique across records."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        counts = Counter(tuple(_get(r, f) for f in fields) for r in records)
        dupes = [k for k, c in counts.items() if c > 1]
        if not dupes:
            return None
        return f"{len(dupes)} duplicate values of {'/'.join(fields)}, e.g. {dupes[0]!r}"

    return _named(check, f"unique({', '.join(fields)})")


def not_blank(*fields: str, min_ratio: float = 1.0) -> Validator:
    """Each field is non-empty in at least ``min_ratio`` of records."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        if not records:
            return None
        problems = []
        for f in fields:
            filled = sum(1 for r in records if _get(r, f) not in (None, "", [], {}))
            ratio = filled / len(records)
            if ratio < min_ratio:
                problems.append(f"{f} is blank in {len(records) - filled}/{len(records)} records")
        return problems

    return _named(check, f"not_blank({', '.join(fields)})")


def in_range(
    field_name: str,
    low: float | None = None,
    high: float | None = None,
    min_ratio: float = 1.0,
) -> Validator:
    """Numeric field within ``[low, high]`` for at least ``min_ratio`` of records."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        if not records:
            return None
        bad = []
        for r in records:
            v = _get(r, field_name)
            try:
                x = float(v)
            except (TypeError, ValueError):
                bad.append(v)
                continue
            if (low is not None and x < low) or (high is not None and x > high):
                bad.append(v)
        if (len(records) - len(bad)) / len(records) >= min_ratio:
            return None
        return (
            f"{field_name} outside [{low}, {high}] in {len(bad)}/{len(records)} records, "
            f"e.g. {bad[:3]!r}"
        )

    return _named(check, f"in_range({field_name})")


def rows(
    predicate: Callable[[Any], bool | str | None],
    min_ratio: float = 0.9,
    name: str = "rows",
) -> Validator:
    """Generic row check: ``predicate(record)`` returns True/None if fine, else
    False or a problem string. Passes when at least ``min_ratio`` of rows pass."""

    def check(records: Sequence[Any]) -> ValidatorResult:
        if not records:
            return None
        failures: list[str] = []
        for r in records:
            res = predicate(r)
            if res is False or (isinstance(res, str) and res):
                failures.append(res if isinstance(res, str) else repr(r)[:120])
        if (len(records) - len(failures)) / len(records) >= min_ratio:
            return None
        return (
            f"{name}: {len(failures)}/{len(records)} records failed "
            f"(need {min_ratio:.0%} to pass), e.g. {'; '.join(failures[:3])}"
        )

    return _named(check, name)
