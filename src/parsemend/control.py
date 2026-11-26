"""Heal control: when a broken parser may be healed again, and at what cost.

Without it, a page that stays broken triggers a new heal (an extraction call
per chunk plus up to ``max_attempts`` repair calls) on every run. Heal control
keeps a small state per parser in the store and checks it, under the
parser's heal lock, before every heal:

1. **Budget** (hard cap): at most ``max_heals`` heals and ``max_cost_usd``
   estimated dollars per rolling ``budget_window``. The dollar check is
   predictive: a heal is skipped if the spend so far plus the average cost of
   the heals in the window would exceed the cap.
2. **Fingerprint**: a layout (see :mod:`parsemend.fingerprint`) on which a
   heal already failed is not healed again for ``fingerprint_ttl`` seconds.
   Failures caused only by the LLM backend (API errors, outages) do not mark
   the layout, since they say nothing about it.
3. **Cooldown**: after ``n`` consecutive failed heals, the next one waits
   ``min(max_cooldown, cooldown * backoff_factor ** (n - 1))`` seconds,
   multiplied by a random factor in ``[1 - jitter, 1 + jitter]`` so that
   many parsers broken by the same outage do not retry in lockstep.

A successful heal, or an existing parser that works again, resets the
failure count and the cooldown. :meth:`Mender.heal` (an explicit request)
skips checks 2 and 3, never the budget.

A skipped heal produces a :class:`~parsemend.results.HealSkipped` on the
result (``status="skipped"``), which serves the last good records.
"""

from __future__ import annotations

import random as _random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .results import HealSkipped

STATE_FORMAT = 1
MAX_FAILED_FINGERPRINTS = 100

Outcome = Literal["repaired", "extracted", "stale", "interrupted"]


@dataclass(frozen=True)
class HealPolicy:
    """Configuration for heal control. Pass as ``Mender(heal_policy=...)``.

    Args:
        cooldown: seconds to wait after the first failed heal.
        backoff_factor: each further consecutive failure multiplies the wait.
        max_cooldown: upper bound on the wait (before jitter).
        jitter: the wait is multiplied by a random factor in
            ``[1 - jitter, 1 + jitter]``.
        dedupe_fingerprints: do not heal a layout that already failed.
        fingerprint_ttl: seconds a failed layout is remembered (``None``:
            until :meth:`Mender.reset_heal_state`).
        max_heals: heals allowed per ``budget_window`` (``None``: no cap).
        max_cost_usd: estimated dollars allowed per ``budget_window``
            (``None``: no cap). Backends that report no cost (fakes, unpriced
            models) count as $0, so pair it with ``max_heals``.
        budget_window: length of the rolling budget window, in seconds.
        extract_during_cooldown: when a heal is skipped for cooldown or a
            known-bad layout, still run the cheap extraction step and serve
            its records if they pass validation (status ``"extracted"``).
            Its cost counts toward ``max_cost_usd``. Never done when the
            budget is the reason.
        lock_timeout: seconds to wait for another caller's heal of the same
            parser to finish. Afterwards the waiter re-checks: a parser that
            the other heal stored is tried first, and a failed heal puts the
            waiter in cooldown. ``0`` skips at once (reason
            ``"in_progress"``).
        clock: wall-clock time in seconds (injectable for tests).
        random: returns a float in ``[0, 1)`` (injectable for tests).
    """

    cooldown: float = 300.0
    backoff_factor: float = 2.0
    max_cooldown: float = 6 * 3600.0
    jitter: float = 0.2
    dedupe_fingerprints: bool = True
    fingerprint_ttl: float | None = 24 * 3600.0
    max_heals: int | None = None
    max_cost_usd: float | None = None
    budget_window: float = 24 * 3600.0
    extract_during_cooldown: bool = False
    lock_timeout: float = 300.0
    clock: Callable[[], float] = field(default=time.time, compare=False, repr=False)
    random: Callable[[], float] = field(default=_random.random, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.cooldown < 0 or self.max_cooldown < 0:
            raise ValueError("cooldown and max_cooldown must be >= 0")
        if self.backoff_factor < 1:
            raise ValueError("backoff_factor must be >= 1")
        if not 0 <= self.jitter < 1:
            raise ValueError("jitter must be in [0, 1)")
        if self.max_heals is not None and self.max_heals < 0:
            raise ValueError("max_heals must be >= 0")
        if self.max_cost_usd is not None and self.max_cost_usd < 0:
            raise ValueError("max_cost_usd must be >= 0")
        if self.budget_window <= 0:
            raise ValueError("budget_window must be > 0")
        if self.lock_timeout < 0:
            raise ValueError("lock_timeout must be >= 0")

    @classmethod
    def disabled(cls, **overrides: Any) -> HealPolicy:
        """No cooldown and no fingerprint dedupe: heal on every failure, as
        before heal control. The lock (no duplicate concurrent heals) and any
        budget you pass still apply."""
        return cls(**{"cooldown": 0.0, "dedupe_fingerprints": False, **overrides})

    def backoff(self, failures: int) -> float:
        """Seconds to wait after ``failures`` consecutive failed heals."""
        if failures <= 0 or self.cooldown == 0:
            return 0.0
        base = min(self.max_cooldown, self.cooldown * self.backoff_factor ** (failures - 1))
        return base * (1 + self.jitter * (2 * self.random() - 1))


@dataclass
class LedgerEntry:
    """One heal (or cooldown extraction) inside the budget window."""

    at: float
    kind: Literal["heal", "extract"]
    cost_usd: float | None = None
    outcome: Outcome = "interrupted"
    fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": self.at,
            "kind": self.kind,
            "cost_usd": self.cost_usd,
            "outcome": self.outcome,
            "fingerprint": self.fingerprint,
        }


@dataclass
class HealState:
    """What heal control remembers about one parser (persisted in the store).

    Times are seconds since the epoch, from :attr:`HealPolicy.clock`.
    """

    consecutive_failures: int = 0
    last_attempt_at: float | None = None
    last_success_at: float | None = None
    last_failure_at: float | None = None
    next_heal_at: float | None = None
    last_outcome: Outcome | None = None
    last_fingerprint: str | None = None
    failed_fingerprints: dict[str, float] = field(default_factory=dict)
    ledger: list[LedgerEntry] = field(default_factory=list)

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": STATE_FORMAT,
            "consecutive_failures": self.consecutive_failures,
            "last_attempt_at": self.last_attempt_at,
            "last_success_at": self.last_success_at,
            "last_failure_at": self.last_failure_at,
            "next_heal_at": self.next_heal_at,
            "last_outcome": self.last_outcome,
            "last_fingerprint": self.last_fingerprint,
            "failed_fingerprints": dict(self.failed_fingerprints),
            "ledger": [e.to_dict() for e in self.ledger],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> HealState:
        """Tolerant: unknown or malformed fields fall back to defaults."""
        if not isinstance(data, dict):
            return cls()

        def num(key: str) -> float | None:
            value = data.get(key)
            return float(value) if isinstance(value, (int, float)) else None

        ledger = []
        for raw in data.get("ledger") or []:
            if not isinstance(raw, dict) or not isinstance(raw.get("at"), (int, float)):
                continue
            cost = raw.get("cost_usd")
            ledger.append(
                LedgerEntry(
                    at=float(raw["at"]),
                    kind="extract" if raw.get("kind") == "extract" else "heal",
                    cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                    outcome=raw.get("outcome", "interrupted"),
                    fingerprint=raw.get("fingerprint"),
                )
            )
        failed = data.get("failed_fingerprints") or {}
        failures = data.get("consecutive_failures")
        return cls(
            consecutive_failures=failures if isinstance(failures, int) else 0,
            last_attempt_at=num("last_attempt_at"),
            last_success_at=num("last_success_at"),
            last_failure_at=num("last_failure_at"),
            next_heal_at=num("next_heal_at"),
            last_outcome=data.get("last_outcome"),
            last_fingerprint=data.get("last_fingerprint"),
            failed_fingerprints={
                str(k): float(v) for k, v in failed.items() if isinstance(v, (int, float))
            }
            if isinstance(failed, dict)
            else {},
            ledger=ledger,
        )

    # --------------------------------------------------------------- queries

    @property
    def troubled(self) -> bool:
        """Whether a working parser should reset this state."""
        return self.consecutive_failures > 0 or self.next_heal_at is not None

    def prune(self, policy: HealPolicy, now: float) -> None:
        """Drop ledger entries outside the window and expired fingerprints."""
        self.ledger = [e for e in self.ledger if e.at > now - policy.budget_window]
        if policy.fingerprint_ttl is not None:
            horizon = now - policy.fingerprint_ttl
            self.failed_fingerprints = {
                k: v for k, v in self.failed_fingerprints.items() if v > horizon
            }

    def spent(self) -> tuple[int, float]:
        """(heals, estimated dollars) in the ledger."""
        heals = sum(1 for e in self.ledger if e.kind == "heal")
        return heals, sum(e.cost_usd or 0.0 for e in self.ledger)

    # -------------------------------------------------------------- decisions

    def check(
        self,
        policy: HealPolicy,
        now: float,
        fingerprint: str,
        *,
        force: bool = False,
    ) -> HealSkipped | None:
        """Return why a heal must be skipped now, or ``None`` to go ahead."""
        self.prune(policy, now)
        budget = self.check_budget(policy, now, fingerprint, kind="heal")
        if budget is not None or force:
            return budget
        if policy.dedupe_fingerprints and fingerprint in self.failed_fingerprints:
            failed_at = self.failed_fingerprints[fingerprint]
            ttl = policy.fingerprint_ttl
            return HealSkipped(
                "fingerprint",
                "a heal already failed on this layout "
                f"({_duration(now - failed_at)} ago); it is not healed again"
                + (f" for {_duration(ttl)}" if ttl is not None else " until reset"),
                retry_at=failed_at + ttl if ttl is not None else None,
                fingerprint=fingerprint,
                consecutive_failures=self.consecutive_failures,
            )
        if self.next_heal_at is not None and now < self.next_heal_at:
            return HealSkipped(
                "cooldown",
                f"{self.consecutive_failures} consecutive failed "
                f"heal{'s' if self.consecutive_failures != 1 else ''}; "
                f"next heal allowed in {_duration(self.next_heal_at - now)}",
                retry_at=self.next_heal_at,
                fingerprint=fingerprint,
                consecutive_failures=self.consecutive_failures,
            )
        return None

    def check_budget(
        self,
        policy: HealPolicy,
        now: float,
        fingerprint: str,
        *,
        kind: Literal["heal", "extract"],
    ) -> HealSkipped | None:
        self.prune(policy, now)
        heals, dollars = self.spent()
        window = _duration(policy.budget_window)
        retry_at = min((e.at for e in self.ledger), default=now) + policy.budget_window
        if kind == "heal" and policy.max_heals is not None and heals >= policy.max_heals:
            return HealSkipped(
                "budget",
                f"{heals} of {policy.max_heals} heals used in the last {window}",
                retry_at=retry_at,
                fingerprint=fingerprint,
                consecutive_failures=self.consecutive_failures,
            )
        if policy.max_cost_usd is not None:
            known = [e.cost_usd for e in self.ledger if e.kind == kind and e.cost_usd]
            expected = sum(known) / len(known) if known else 0.0
            if dollars >= policy.max_cost_usd or dollars + expected > policy.max_cost_usd:
                return HealSkipped(
                    "budget",
                    f"est. ${dollars:.4f} of ${policy.max_cost_usd:.4f} spent in the last "
                    f"{window}"
                    + (f"; another {kind} would cost about ${expected:.4f}" if expected else ""),
                    retry_at=retry_at,
                    fingerprint=fingerprint,
                    consecutive_failures=self.consecutive_failures,
                )
        return None

    # --------------------------------------------------------------- updates

    def start(self, now: float, fingerprint: str, kind: Literal["heal", "extract"]) -> LedgerEntry:
        """Record that a heal starts (saved before any LLM call, so a crash
        mid-heal still counts against the budget)."""
        entry = LedgerEntry(at=now, kind=kind, fingerprint=fingerprint)
        self.ledger.append(entry)
        if kind == "heal":
            self.last_attempt_at = now
            self.last_fingerprint = fingerprint
        return entry

    def finish(
        self,
        entry: LedgerEntry,
        policy: HealPolicy,
        now: float,
        outcome: Outcome,
        cost_usd: float | None,
        *,
        transient: bool = False,
    ) -> None:
        """Record how a heal ended and set the next cooldown."""
        entry.outcome = outcome
        entry.cost_usd = cost_usd
        if entry.kind != "heal":
            return
        self.last_outcome = outcome
        if outcome == "repaired":
            self.succeeded(now)
            if entry.fingerprint:
                self.failed_fingerprints.pop(entry.fingerprint, None)
            return
        self.consecutive_failures += 1
        self.last_failure_at = now
        self.next_heal_at = now + policy.backoff(self.consecutive_failures)
        if entry.fingerprint and policy.dedupe_fingerprints and not transient:
            self.failed_fingerprints[entry.fingerprint] = now
            if len(self.failed_fingerprints) > MAX_FAILED_FINGERPRINTS:
                newest = sorted(self.failed_fingerprints.items(), key=lambda kv: kv[1])
                self.failed_fingerprints = dict(newest[-MAX_FAILED_FINGERPRINTS:])

    def succeeded(self, now: float) -> None:
        """A heal succeeded or an existing parser works again."""
        self.consecutive_failures = 0
        self.next_heal_at = None
        self.last_success_at = now


def _duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    if seconds < 86400:
        hours = seconds / 3600
        return f"{hours:.0f}h" if hours == int(hours) else f"{hours:.1f}h"
    days = seconds / 86400
    return f"{days:.0f}d" if days == int(days) else f"{days:.1f}d"
