"""Result objects: what happened on one run, in enough detail to debug it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel

from .gates import GateResult
from .llm.base import LLMResponse
from .validators import ValidationReport

T = TypeVar("T", bound=BaseModel)

Status = Literal["parsed", "repaired", "extracted", "stale", "skipped"]

SkipReason = Literal["cooldown", "fingerprint", "budget", "in_progress"]


@dataclass(frozen=True)
class ParserTrial:
    """One existing parser (stored version or hand-written) tried on the input."""

    parser: str
    """``"hand"`` or a stored version label such as ``"v0003"``."""
    ok: bool
    problem: str = ""
    count: int = 0


@dataclass(frozen=True)
class Attempt:
    """One repair attempt and the gates it went through."""

    number: int
    gates: list[GateResult]
    accepted: bool
    code: str | None = None
    model: str | None = None

    @property
    def problem(self) -> str:
        failed = next((g for g in self.gates if not g.passed), None)
        return "" if failed is None else f"{failed.name}: {failed.detail}"


@dataclass(frozen=True)
class HealSkipped:
    """Why heal control did not heal on this run (see :mod:`parsemend.control`).

    ``reason`` is one of:

    * ``"cooldown"``    recent heals failed; waiting with exponential backoff;
    * ``"fingerprint"`` a heal already failed on this input's layout;
    * ``"budget"``      ``max_heals`` or ``max_cost_usd`` for the window is used up;
    * ``"in_progress"`` another caller is healing this parser and did not
      finish within ``lock_timeout``.
    """

    reason: SkipReason
    detail: str
    retry_at: float | None = None
    """When a heal may run again (epoch seconds), if known."""
    fingerprint: str | None = None
    """Structural fingerprint of the input."""
    consecutive_failures: int = 0

    def describe(self) -> str:
        text = f"heal skipped ({self.reason}): {self.detail}"
        if self.retry_at is not None:
            at = datetime.fromtimestamp(self.retry_at, timezone.utc)
            text += f"; retry after {at.isoformat(timespec='seconds')}"
        return text


@dataclass
class HealReport:
    """Everything the heal step did."""

    extracted: int = 0
    extraction: ValidationReport | None = None
    extract_error: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    accepted_version: str | None = None
    calls: list[LLMResponse] = field(default_factory=list)

    @property
    def cost_usd(self) -> float | None:
        """Sum of estimated costs; ``None`` if no call reported a cost."""
        known = [c.cost_usd for c in self.calls if c.cost_usd is not None]
        return sum(known) if known else None

    @property
    def tokens(self) -> dict[str, int]:
        return {
            "input": sum(c.input_tokens for c in self.calls),
            "output": sum(c.output_tokens for c in self.calls),
            "cache_read": sum(c.cache_read_tokens for c in self.calls),
            "cache_write": sum(c.cache_write_tokens for c in self.calls),
        }


@dataclass
class MendResult(Generic[T]):
    """Outcome of :meth:`parsemend.Mender.run`.

    ``status`` is one of:

    * ``"parsed"``    an existing parser (hand-written or stored) passed validation;
    * ``"repaired"``  a new parser was written, passed every gate and was stored;
    * ``"extracted"`` repair failed, but the extraction model's records passed
      validation, so the data is fresh;
    * ``"stale"``     nothing produced valid data; ``records`` are the last good
      ones (possibly empty). ``ok`` is False;
    * ``"skipped"``   every parser failed and heal control did not heal (see
      ``skipped`` for why); ``records`` are the last good ones (possibly
      empty). ``ok`` is False.

    ``skipped`` is also set when the repair was skipped but the cheap
    extraction still ran (``HealPolicy(extract_during_cooldown=True)``) and
    its records passed validation: then ``status`` is ``"extracted"``.
    """

    records: list[T]
    status: Status
    ok: bool
    parser: str | None = None
    trials: list[ParserTrial] = field(default_factory=list)
    heal: HealReport | None = None
    validation: ValidationReport | None = None
    stale_since: str | None = None
    duration: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    skipped: HealSkipped | None = None

    def explain(self) -> str:
        """Multi-line, human-readable account of the run."""
        lines = [f"status: {self.status} ({len(self.records)} records)"]
        for t in self.trials:
            mark = "ok" if t.ok else "failed"
            lines.append(f"  parser {t.parser}: {mark}" + (f" - {t.problem}" if t.problem else ""))
        if self.skipped:
            lines.append(f"  {self.skipped.describe()}")
        if self.heal:
            h = self.heal
            if h.extract_error:
                lines.append(f"  extract: error - {h.extract_error}")
            elif h.extraction:
                lines.append(f"  extract: {h.extracted} records - {h.extraction.summary()}")
            for a in h.attempts:
                verdict = "accepted" if a.accepted else f"rejected - {a.problem}"
                lines.append(f"  repair attempt {a.number}: {verdict}")
            if h.accepted_version:
                lines.append(f"  stored as {h.accepted_version}")
            cost = h.cost_usd
            lines.append(
                f"  llm calls: {len(h.calls)}, est. cost: "
                + (f"${cost:.4f}" if cost is not None else "n/a")
            )
        if self.status in ("stale", "skipped"):
            lines.append(f"  serving last good data from {self.stale_since or 'never'}")
        return "\n".join(lines)
