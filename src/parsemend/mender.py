"""The Mender: run a parser, validate, and heal it when it breaks.

The control flow is written once, as a generator that *yields* effects
(run the hand parser, run code in the sandbox, call the LLM, take or release
the parser's heal lock) and receives their results. A small synchronous
driver and an asynchronous driver execute those effects. That keeps
:meth:`Mender.run` and :meth:`Mender.arun` behaviourally identical without
duplicating the logic, including heal control (:mod:`parsemend.control`).
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Generator, Hashable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from ._locks import HealLock, HeldLock
from ._version import __version__
from .control import HealPolicy, HealState, Outcome
from .errors import HealError, LLMError
from .fingerprint import structural_fingerprint
from .gates import CONTROL_INPUT, Evaluation, coerce, dump, evaluate_run, static_gate
from .llm.base import LLMRequest, LLMResponse
from .policy import DEFAULT_ALLOWED_IMPORTS
from .prompts import (
    AttemptFeedback,
    extract_code,
    extract_request,
    records_model,
    repair_request,
)
from .results import Attempt, HealReport, HealSkipped, MendResult, ParserTrial
from .sandbox import Sandbox, SandboxLimits, SandboxResult
from .slim import DEFAULT_KEEP_ATTRS, chunk_text, slim
from .store import FileStore, HealStateStore, LastGood, ParserStore, StoredParser
from .validators import ValidationReport, Validator, run_validators

log = logging.getLogger("parsemend")

T = TypeVar("T", bound=BaseModel)

Input = str | bytes | Sequence[str]
HandParser = Callable[[str], Iterable[Any]]


# ------------------------------------------------------------------ effects


@dataclass(frozen=True)
class _RunHand:
    inputs: list[str]


@dataclass(frozen=True)
class _RunSandbox:
    code: str
    inputs: list[str]


@dataclass(frozen=True)
class _CallLLM:
    request: LLMRequest


@dataclass(frozen=True)
class _Gather:
    effects: list[_CallLLM]


@dataclass(frozen=True)
class _AcquireLock:
    """Take this parser's heal lock; the driver sends back True or False."""

    timeout: float


@dataclass(frozen=True)
class _ReleaseLock:
    pass


@dataclass(frozen=True)
class _Outcome:
    value: Any = None
    error: BaseException | None = None


_Effect = _RunHand | _RunSandbox | _CallLLM | _Gather | _AcquireLock | _ReleaseLock
_Flow = Generator[_Effect, Any, "MendResult[Any]"]


# ------------------------------------------------------------------- mender


class Mender(Generic[T]):
    """Parse, validate, and self-heal.

    Args:
        name: identifies this parser in the store (letters, digits, ``_-.``).
        schema: Pydantic model of one record.
        parser: hand-written ``parser(raw: str) -> iterable of records``
            (dicts or ``schema`` instances). Optional: without one, the first
            run bootstraps a parser by healing.
        validators: checks the output must pass (see :mod:`parsemend.validators`).
        store: a :class:`~parsemend.store.ParserStore`, or a directory path
            for a :class:`~parsemend.store.FileStore`. Default ``.parsemend``.
        llm: backend used to heal (e.g. ``AnthropicLLM()``). ``None`` disables
            healing; validation and the last-good fallback still work.
        min_agreement: share of reference records a candidate must reproduce.
        max_attempts: repair attempts per heal.
        match_on / compare: how records are matched and compared against the
            reference (see :func:`parsemend.compare.agreement`).
        min_ratio_of_last_good: fail validation if the record count drops below
            this share of the last good run (``None`` disables).
        description: one line about what the records are, for the prompts.
            Defaults to the schema's docstring.
        allowed_imports: modules generated parsers may import.
        limits: sandbox limits for each run of generated code.
        strict_sandbox: refuse to run generated code without OS-level network
            isolation.
        prefer_stored: try stored (healed) parsers before the hand parser.
        max_versions_to_try: how many stored versions to try, newest first.
        extract_chunk_tokens / repair_sample_tokens: approximate token budgets.
        extract_keep_attrs: HTML attributes kept in extraction prompts. Pass
            :data:`parsemend.slim.LEAN_KEEP_ATTRS` to drop class names and cut
            tokens when the data does not depend on them.
        raise_on_failure: raise :class:`HealError` when no fresh data could be
            produced (the error carries the last good records). If False,
            return a result with ``status="stale"`` instead.
        max_concurrency: parallel extraction calls in :meth:`arun`.
        heal_policy: heal control (:class:`~parsemend.control.HealPolicy`):
            cooldown with exponential backoff after failed heals, no second
            heal of a layout that already failed, a budget of heals or
            dollars per window, and how long to wait for a concurrent heal.
            Default ``HealPolicy()``; ``HealPolicy.disabled()`` heals on
            every failure.
    """

    def __init__(
        self,
        name: str,
        schema: type[T],
        parser: HandParser | None = None,
        validators: Sequence[Validator] = (),
        store: ParserStore | str | Path | None = None,
        llm: Any | None = None,
        *,
        min_agreement: float = 0.9,
        max_attempts: int = 3,
        match_on: Sequence[str] | None = None,
        compare: Sequence[str] | None = None,
        min_ratio_of_last_good: float | None = 0.5,
        description: str | None = None,
        allowed_imports: Iterable[str] = DEFAULT_ALLOWED_IMPORTS,
        limits: SandboxLimits | None = None,
        strict_sandbox: bool = False,
        prefer_stored: bool = True,
        max_versions_to_try: int = 3,
        extract_chunk_tokens: int = 30_000,
        repair_sample_tokens: int = 20_000,
        extract_keep_attrs: Iterable[str] = DEFAULT_KEEP_ATTRS,
        raise_on_failure: bool = True,
        max_concurrency: int = 4,
        heal_policy: HealPolicy | None = None,
    ) -> None:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("schema must be a pydantic.BaseModel subclass")
        if not 0 < min_agreement <= 1:
            raise ValueError("min_agreement must be in (0, 1]")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.name = name
        self.schema = schema
        self.parser = parser
        self.validators = list(validators)
        if store is None or isinstance(store, (str, Path)):
            self.store: ParserStore = FileStore(store or ".parsemend")
        else:
            self.store = store
        self.store.versions(name)  # validates the name early
        self.llm = llm
        self.min_agreement = min_agreement
        self.max_attempts = max_attempts
        self.match_on = list(match_on) if match_on else None
        self.compare = list(compare) if compare else None
        self.min_ratio_of_last_good = min_ratio_of_last_good
        self.description = description if description is not None else _doc(schema)
        self.allowed_imports = frozenset(allowed_imports)
        self.sandbox = Sandbox(limits, self.allowed_imports, strict=strict_sandbox)
        self.prefer_stored = prefer_stored
        self.max_versions_to_try = max_versions_to_try
        self.extract_chunk_tokens = extract_chunk_tokens
        self.repair_sample_tokens = repair_sample_tokens
        self.extract_keep_attrs = frozenset(extract_keep_attrs)
        self.raise_on_failure = raise_on_failure
        self.max_concurrency = max_concurrency
        self.heal_policy = heal_policy if heal_policy is not None else HealPolicy()
        lock_key = getattr(self.store, "lock_key", None)
        key: Hashable = lock_key(name) if callable(lock_key) else ("store", id(self.store), name)
        file_lock = getattr(self.store, "heal_lock", None)
        self._heal_lock = HealLock(
            key, functools.partial(file_lock, name) if callable(file_lock) else None
        )
        self._state_store: HealStateStore = (
            self.store if isinstance(self.store, HealStateStore) else _local_state_store(key)
        )

    # ------------------------------------------------------------ public API

    def parse(self, raw: Input) -> list[T]:
        """Return validated records, healing if needed. Raises :class:`HealError`."""
        return self.run(raw).records

    async def aparse(self, raw: Input) -> list[T]:
        return (await self.arun(raw)).records

    def run(self, raw: Input) -> MendResult[T]:
        """Like :meth:`parse` but returns the full :class:`MendResult`."""
        return self._drive(self._flow(_inputs(raw)))

    async def arun(self, raw: Input) -> MendResult[T]:
        return await self._adrive(self._flow(_inputs(raw)))

    def heal(self, raw: Input) -> MendResult[T]:
        """Skip existing parsers and heal right away (e.g. to bootstrap)."""
        return self._drive(self._flow(_inputs(raw), skip_existing=True))

    async def aheal(self, raw: Input) -> MendResult[T]:
        return await self._adrive(self._flow(_inputs(raw), skip_existing=True))

    def heal_state(self) -> HealState:
        """The persisted heal-control state of this parser (a snapshot)."""
        return HealState.from_dict(self._state_store.load_heal_state(self.name))

    def reset_heal_state(self, *, budget: bool = False) -> None:
        """Forget failed heals: cooldown, failure count and failed layouts.

        Use it after changing validators, the schema or the backend. The
        budget ledger is kept unless ``budget=True``.
        """
        held = self._heal_lock.acquire(self.heal_policy.lock_timeout)
        if held is None:
            raise TimeoutError(f"{self.name}: a heal is in progress; try again later")
        try:
            state = self.heal_state()
            fresh = HealState(
                last_attempt_at=state.last_attempt_at,
                last_success_at=state.last_success_at,
                ledger=[] if budget else state.ledger,
            )
            self._state_store.save_heal_state(self.name, fresh.to_dict())
        finally:
            held.release()

    # --------------------------------------------------------------- drivers

    def _drive(self, flow: _Flow) -> MendResult[T]:
        held: HeldLock | None = None
        try:
            effect = next(flow)
            while True:
                result: Any = None
                if isinstance(effect, _AcquireLock):
                    if held is None:
                        held = self._heal_lock.acquire(effect.timeout)
                    result = held is not None
                elif isinstance(effect, _ReleaseLock):
                    if held is not None:
                        held.release()
                        held = None
                else:
                    result = self._execute(effect)
                effect = flow.send(result)
        except StopIteration as stop:
            return stop.value  # type: ignore[no-any-return]
        finally:
            if held is not None:
                held.release()

    def _execute(self, effect: _RunHand | _RunSandbox | _CallLLM | _Gather) -> Any:
        if isinstance(effect, _Gather):
            return [self._execute(e) for e in effect.effects]
        try:
            if isinstance(effect, _RunHand):
                return _Outcome(self._run_hand(effect.inputs))
            if isinstance(effect, _RunSandbox):
                return _Outcome(self.sandbox.run(effect.code, effect.inputs))
            if isinstance(effect, _CallLLM):
                return _Outcome(self._llm_sync(effect.request))
        except Exception as e:
            return _Outcome(error=e)
        raise TypeError(f"unknown effect {effect!r}")  # pragma: no cover

    async def _adrive(self, flow: _Flow) -> MendResult[T]:
        semaphore = asyncio.Semaphore(self.max_concurrency)
        held: HeldLock | None = None
        try:
            effect = next(flow)
            while True:
                result: Any = None
                if isinstance(effect, _AcquireLock):
                    if held is None:
                        held = await self._heal_lock.aacquire(effect.timeout)
                    result = held is not None
                elif isinstance(effect, _ReleaseLock):
                    if held is not None:
                        held.release()
                        held = None
                else:
                    result = await self._aexecute(effect, semaphore)
                effect = flow.send(result)
        except StopIteration as stop:
            return stop.value  # type: ignore[no-any-return]
        finally:
            if held is not None:
                held.release()

    async def _aexecute(
        self, effect: _RunHand | _RunSandbox | _CallLLM | _Gather, semaphore: asyncio.Semaphore
    ) -> Any:
        if isinstance(effect, _Gather):
            return list(
                await asyncio.gather(*(self._aexecute(e, semaphore) for e in effect.effects))
            )
        try:
            if isinstance(effect, _RunHand):
                return _Outcome(await asyncio.to_thread(self._run_hand, effect.inputs))
            if isinstance(effect, _RunSandbox):
                return _Outcome(await self.sandbox.arun(effect.code, effect.inputs))
            if isinstance(effect, _CallLLM):
                async with semaphore:
                    return _Outcome(await self._llm_async(effect.request))
        except Exception as e:
            return _Outcome(error=e)
        raise TypeError(f"unknown effect {effect!r}")  # pragma: no cover

    def _run_hand(self, inputs: list[str]) -> list[Any]:
        assert self.parser is not None
        out: list[Any] = []
        for raw in inputs:
            result = self.parser(raw)
            if result is None:
                raise TypeError("the parser returned None")
            out.extend(result)
        return out

    def _llm_sync(self, request: LLMRequest) -> LLMResponse:
        if self.llm is None:
            raise LLMError("no LLM backend configured")
        complete = getattr(self.llm, "complete", None)
        if complete is None:
            raise LLMError("this backend is async-only; use arun()/aparse()")
        response: LLMResponse = complete(request)
        return response

    async def _llm_async(self, request: LLMRequest) -> LLMResponse:
        if self.llm is None:
            raise LLMError("no LLM backend configured")
        acomplete = getattr(self.llm, "acomplete", None)
        if acomplete is not None:
            response: LLMResponse = await acomplete(request)
            return response
        return await asyncio.to_thread(self._llm_sync, request)

    # ------------------------------------------------------------------ flow

    def _flow(self, inputs: list[str], skip_existing: bool = False) -> _Flow:
        started = time.monotonic()
        last_good = self.store.load_last_good(self.name)
        last_count = len(last_good.records) if last_good else None
        trials: list[ParserTrial] = []
        versions = self.store.versions(self.name)

        # 1. Existing parsers: stored (healed) versions and the hand parser.
        if not skip_existing:
            order: list[StoredParser | None] = list(versions[: self.max_versions_to_try])
            if self.parser is not None:
                order = ([*order, None]) if self.prefer_stored else ([None, *order])
            for candidate in order:
                trial, models, report = yield from self._try(candidate, inputs, last_count)
                trials.append(trial)
                if trial.ok:
                    yield from self._note_success()
                    return self._parsed(models, trial.parser, trials, report, started)

        # 2. Heal, if heal control allows it.
        if self.llm is None:
            return self._conclude(
                self._stale(trials, None, last_good, started, "healing is disabled (no llm)")
            )
        policy = self.heal_policy
        fingerprint = structural_fingerprint(inputs)
        if not (yield _AcquireLock(policy.lock_timeout)):
            busy = HealSkipped(
                "in_progress",
                f"another caller is healing this parser and did not finish within "
                f"{policy.lock_timeout:g}s",
                fingerprint=fingerprint,
            )
            last_good = self.store.load_last_good(self.name)
            return self._conclude(self._skip(trials, None, last_good, started, busy))

        # Holding the lock. A concurrent caller may have healed while we waited:
        # try any parser it stored before healing again.
        if not skip_existing:
            tried = {v.label for v in versions}
            for candidate in self.store.versions(self.name)[: self.max_versions_to_try]:
                if candidate.label in tried:
                    continue
                trial, models, report = yield from self._try(candidate, inputs, last_count)
                trials.append(trial)
                if trial.ok:
                    self._update_state(lambda state, now: state.succeeded(now))
                    yield _ReleaseLock()
                    return self._parsed(models, trial.parser, trials, report, started)
            last_good = self.store.load_last_good(self.name)

        state = self.heal_state()
        now = policy.clock()
        skipped = state.check(policy, now, fingerprint, force=skip_existing)
        if skipped is not None:
            log.info("parsemend[%s]: %s", self.name, skipped.describe())
            if skipped.reason == "budget" or not policy.extract_during_cooldown:
                self._save_state(state)
                yield _ReleaseLock()
                return self._conclude(self._skip(trials, None, last_good, started, skipped))
            result = yield from self._extract_during_cooldown(
                inputs, state, fingerprint, skipped, trials, last_good, last_count, started
            )
            yield _ReleaseLock()
            return self._conclude(result)

        entry = state.start(now, fingerprint, "heal")
        self._save_state(state)  # before any LLM call: a crash still counts
        heal = HealReport()
        try:
            result, transient = yield from self._heal(
                inputs, heal, trials, versions, last_good, last_count, started
            )
        except BaseException:
            # Backs off like a failure, but says nothing about the layout.
            state.finish(
                entry, policy, policy.clock(), "interrupted", heal.cost_usd, transient=True
            )
            self._save_state(state)
            raise
        outcome: Outcome = (
            "repaired"
            if result.status == "repaired"
            else ("extracted" if result.status == "extracted" else "stale")
        )
        state.finish(entry, policy, policy.clock(), outcome, heal.cost_usd, transient=transient)
        self._save_state(state)
        yield _ReleaseLock()
        if result.status != "repaired":
            log.warning(
                "parsemend[%s]: heal failed (%s); %d consecutive failed heals, "
                "next heal not before %s",
                self.name,
                result.status,
                state.consecutive_failures,
                datetime.fromtimestamp(state.next_heal_at or now, timezone.utc).isoformat(
                    timespec="seconds"
                ),
            )
        return self._conclude(result)

    def _heal(
        self,
        inputs: list[str],
        heal: HealReport,
        trials: list[ParserTrial],
        versions: list[StoredParser],
        last_good: LastGood | None,
        last_count: int | None,
        started: float,
    ) -> Generator[_Effect, Any, tuple[MendResult[T], bool]]:
        """Steps 2a-2c. Returns the result and whether the failure (if any)
        came only from the LLM backend, which says nothing about the layout."""

        # 2a. Keep data fresh: extract records straight from the input.
        reference, extraction, transient = yield from self._extract(inputs, heal, last_count)
        if reference is None:
            reason = heal.extract_error or "extraction failed"
            return self._stale(trials, heal, last_good, started, reason), transient

        # 2b. Repair the code.
        reference_dicts = dump(reference)
        previous, previous_label = self._previous_parser(versions)
        sample = self._sample(inputs)
        feedback: list[AttemptFeedback] = []
        for number in range(1, self.max_attempts + 1):
            request = repair_request(
                self.schema,
                sample,
                reference_dicts,
                self.allowed_imports,
                previous,
                feedback,
                self.description,
            )
            outcome = yield _CallLLM(request)
            if outcome.error is not None:
                gates = [_llm_gate(outcome.error)]
                heal.attempts.append(Attempt(number, gates, False))
                log.warning("parsemend[%s]: repair call failed: %s", self.name, outcome.error)
                break  # API/auth/refusal problems do not improve with retries here
            response: LLMResponse = outcome.value
            heal.calls.append(response)
            code = extract_code(response.text)
            evaluation: Evaluation[T] = Evaluation()
            gate = static_gate(code, self.allowed_imports)
            evaluation.gates.append(gate)
            if gate.passed:
                run_outcome = yield _RunSandbox(code, [*inputs, CONTROL_INPUT])
                if run_outcome.error is not None:
                    run = SandboxResult(outcomes=[], error=f"sandbox failed: {run_outcome.error}")
                else:
                    run = run_outcome.value
                evaluate_run(
                    evaluation,
                    run,
                    len(inputs),
                    self.schema,
                    reference_dicts,
                    self.validators,
                    self.min_agreement,
                    self.match_on,
                    self.compare,
                    last_count,
                    self.min_ratio_of_last_good,
                )
            accepted = evaluation.accepted
            heal.attempts.append(
                Attempt(number, list(evaluation.gates), accepted, code, response.model)
            )
            if accepted:
                stored = self.store.save(
                    self.name,
                    code,
                    self._provenance(inputs, response, evaluation, number, heal, previous_label),
                )
                heal.accepted_version = stored.label
                log.info(
                    "parsemend[%s]: repair attempt %d accepted as %s",
                    self.name,
                    number,
                    stored.label,
                )
                self.store.save_last_good(self.name, dump(evaluation.records), stored.label)
                repaired: MendResult[T] = MendResult(
                    records=evaluation.records,
                    status="repaired",
                    ok=True,
                    parser=stored.label,
                    trials=trials,
                    heal=heal,
                    validation=evaluation.report,
                    duration=time.monotonic() - started,
                )
                return repaired, False
            problem = evaluation.feedback()
            if evaluation.agreement is not None and evaluation.agreement.produced == 0:
                # The most common cause is a wrong idea of what `raw` looks like.
                problem += (
                    f". Note: parse() receives the document exactly as fetched; "
                    f"it begins with {inputs[0][:200]!r}"
                )
            log.warning(
                "parsemend[%s]: repair attempt %d rejected: %s",
                self.name,
                number,
                problem,
            )
            feedback.append(AttemptFeedback(number, problem, code))

        # 2c. Repair failed, but the extracted data is valid and fresh.
        log.warning("parsemend[%s]: repair failed; serving extracted records", self.name)
        self.store.save_last_good(self.name, reference_dicts, "extracted")
        extracted: MendResult[T] = MendResult(
            records=reference,
            status="extracted",
            ok=True,
            parser=None,
            trials=trials,
            heal=heal,
            validation=extraction,
            duration=time.monotonic() - started,
        )
        only_llm_errors = all(a.gates and a.gates[0].name == "llm" for a in heal.attempts)
        return extracted, only_llm_errors

    def _extract_during_cooldown(
        self,
        inputs: list[str],
        state: HealState,
        fingerprint: str,
        skipped: HealSkipped,
        trials: list[ParserTrial],
        last_good: LastGood | None,
        last_count: int | None,
        started: float,
    ) -> Generator[_Effect, Any, MendResult[T]]:
        """The repair is skipped, but cheap extraction keeps the data fresh."""
        policy = self.heal_policy
        now = policy.clock()
        over_budget = state.check_budget(policy, now, fingerprint, kind="extract")
        if over_budget is not None:
            self._save_state(state)
            return self._skip(trials, None, last_good, started, skipped)
        entry = state.start(now, fingerprint, "extract")
        self._save_state(state)
        heal = HealReport()
        try:
            reference, extraction, _ = yield from self._extract(inputs, heal, last_count)
        except BaseException:
            state.finish(entry, policy, policy.clock(), "interrupted", heal.cost_usd)
            self._save_state(state)
            raise
        outcome: Outcome = "extracted" if reference is not None else "stale"
        state.finish(entry, policy, policy.clock(), outcome, heal.cost_usd)
        self._save_state(state)
        if reference is None:
            return self._skip(trials, heal, last_good, started, skipped)
        self.store.save_last_good(self.name, dump(reference), "extracted")
        return MendResult(
            records=reference,
            status="extracted",
            ok=True,
            trials=trials,
            heal=heal,
            validation=extraction,
            duration=time.monotonic() - started,
            skipped=skipped,
        )

    def _try(
        self, candidate: StoredParser | None, inputs: list[str], last_count: int | None
    ) -> Generator[_Effect, Any, tuple[ParserTrial, list[T], ValidationReport | None]]:
        """Run one existing parser (``None``: the hand parser) and validate."""
        label = "hand" if candidate is None else candidate.label
        if candidate is None:
            outcome = yield _RunHand(inputs)
            raw_records, problem = _hand_records(outcome)
        else:
            outcome = yield _RunSandbox(candidate.code, inputs)
            raw_records, problem = _sandbox_records(outcome)
        models: list[T] = []
        report: ValidationReport | None = None
        if not problem:
            models, errors = coerce(raw_records, self.schema)
            if errors:
                problem = (
                    f"{len(errors)} of {len(raw_records)} records do not match the "
                    f"schema, e.g. {errors[0]}"
                )
            else:
                report = self._validate(models, last_count)
                if not report.ok:
                    problem = "; ".join(report.problems)
        if problem:
            log.warning("parsemend[%s]: %s parser failed: %s", self.name, label, problem)
        else:
            log.info("parsemend[%s]: %s parser OK (%d records)", self.name, label, len(models))
        return ParserTrial(label, not problem, problem, len(models)), models, report

    def _parsed(
        self,
        models: list[T],
        label: str,
        trials: list[ParserTrial],
        report: ValidationReport | None,
        started: float,
    ) -> MendResult[T]:
        self.store.save_last_good(self.name, dump(models), label)
        return MendResult(
            records=models,
            status="parsed",
            ok=True,
            parser=label,
            trials=trials,
            validation=report,
            duration=time.monotonic() - started,
        )

    def _note_success(self) -> Generator[_Effect, Any, None]:
        """A parser works: reset the cooldown if earlier heals had failed."""
        if not self.heal_state().troubled:
            return  # the common case: no lock, no write
        if (yield _AcquireLock(0)):  # a heal in progress will record its own outcome
            self._update_state(lambda state, now: state.succeeded(now))
            yield _ReleaseLock()

    def _update_state(self, change: Callable[[HealState, float], None]) -> None:
        state = self.heal_state()
        if state.troubled:
            change(state, self.heal_policy.clock())
            self._save_state(state)

    def _save_state(self, state: HealState) -> None:
        self._state_store.save_heal_state(self.name, state.to_dict())

    def _extract(
        self, inputs: list[str], heal: HealReport, last_count: int | None
    ) -> Generator[_Effect, Any, tuple[list[T] | None, ValidationReport | None, bool]]:
        """Step 2a. Returns records (``None`` on failure), their validation, and
        whether a failure came only from backend errors."""
        requests: list[LLMRequest] = []
        for raw in inputs:
            chunks = chunk_text(
                slim(raw, keep_attrs=self.extract_keep_attrs), self.extract_chunk_tokens
            )
            requests.extend(
                extract_request(self.schema, chunk, self.description, (i + 1, len(chunks)))
                for i, chunk in enumerate(chunks)
            )
        outcomes = yield _Gather([_CallLLM(r) for r in requests])
        wrapper = records_model(self.schema)
        found: list[T] = []
        errors: list[str] = []
        backend_errors = 0
        for outcome in outcomes:
            if outcome.error is not None:
                errors.append(str(outcome.error))
                backend_errors += 1
                continue
            response: LLMResponse = outcome.value
            heal.calls.append(response)
            try:
                parsed = wrapper.model_validate_json(response.text)
            except (ValidationError, ValueError) as e:
                errors.append(f"reply did not match the schema: {str(e)[:200]}")
                continue
            found.extend(parsed.records)  # type: ignore[attr-defined]
        if errors and not found:
            heal.extract_error = errors[0]
            return None, None, backend_errors == len(errors)
        records = _dedupe(found, self.match_on)
        heal.extracted = len(records)
        report = self._validate(records, last_count)
        heal.extraction = report
        if not report.ok:
            heal.extract_error = (
                f"extracted records failed validation: {'; '.join(report.problems)}"
            )
            return None, report, False
        return records, report, False

    # --------------------------------------------------------------- helpers

    def _validate(self, records: Sequence[T], last_count: int | None) -> ValidationReport:
        return run_validators(records, self.validators, last_count, self.min_ratio_of_last_good)

    def _sample(self, inputs: list[str]) -> str:
        budget = self.repair_sample_tokens
        if len(inputs) == 1:
            return slim(inputs[0], max_tokens=budget)
        share = max(1000, budget // min(len(inputs), 3))
        parts = [
            f"--- document {i + 1} of {len(inputs)} ---\n{slim(raw, max_tokens=share)}"
            for i, raw in enumerate(inputs[:3])
        ]
        return "\n".join(parts)

    def _previous_parser(self, versions: list[StoredParser]) -> tuple[str | None, str | None]:
        if versions:
            return _strip_header(versions[0].code), versions[0].label
        if self.parser is not None:
            try:
                return inspect.getsource(self.parser), "hand"
            except (OSError, TypeError):
                return None, "hand"
        return None, None

    def _provenance(
        self,
        inputs: list[str],
        response: LLMResponse,
        evaluation: Evaluation[T],
        attempt: int,
        heal: HealReport,
        previous_label: str | None,
    ) -> dict[str, Any]:
        score = evaluation.agreement
        return {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "parsemend_version": __version__,
            "backend": type(self.llm).__name__,
            "model": response.model,
            "attempt": attempt,
            "input_sha256": hashlib.sha256("\x00".join(inputs).encode("utf-8")).hexdigest(),
            "input_count": len(inputs),
            "reference_records": heal.extracted,
            "agreement": {
                "recall": round(score.recall, 4),
                "precision": round(score.precision, 4),
                "matched": score.matched,
                "expected": score.expected,
                "produced": score.produced,
            }
            if score
            else None,
            "min_agreement": self.min_agreement,
            "gates": [
                {"name": g.name, "passed": g.passed, "detail": g.detail} for g in evaluation.gates
            ],
            "previous_parser": previous_label,
            "schema": self.schema.__name__,
            "cost_usd_so_far": heal.cost_usd,
            "tokens_so_far": heal.tokens,
        }

    def _stale(
        self,
        trials: list[ParserTrial],
        heal: HealReport | None,
        last_good: LastGood | None,
        started: float,
        reason: str,
    ) -> MendResult[T]:
        """No fresh data: serve the last good records (status ``stale``)."""
        records, stale_since = self._last_good_records(last_good)
        return MendResult(
            records=records,
            status="stale",
            ok=False,
            trials=trials,
            heal=heal,
            stale_since=stale_since,
            duration=time.monotonic() - started,
            meta={"reason": reason},
        )

    def _skip(
        self,
        trials: list[ParserTrial],
        heal: HealReport | None,
        last_good: LastGood | None,
        started: float,
        skipped: HealSkipped,
    ) -> MendResult[T]:
        """Heal control said no: serve the last good records (status ``skipped``)."""
        records, stale_since = self._last_good_records(last_good)
        reason = skipped.describe()
        if heal is not None and heal.extract_error:
            reason += f"; extraction failed: {heal.extract_error}"
        return MendResult(
            records=records,
            status="skipped",
            ok=False,
            trials=trials,
            heal=heal,
            stale_since=stale_since,
            duration=time.monotonic() - started,
            meta={"reason": reason},
            skipped=skipped,
        )

    def _last_good_records(self, last_good: LastGood | None) -> tuple[list[T], str | None]:
        if last_good is None:
            return [], None
        records, errors = coerce(last_good.records, self.schema)
        if errors:
            log.warning(
                "parsemend[%s]: %d last-good records no longer fit the schema",
                self.name,
                len(errors),
            )
        return records, last_good.saved_at

    def _conclude(self, result: MendResult[T]) -> MendResult[T]:
        """Return a result with fresh data; raise or return one without."""
        if result.ok:
            return result
        reason = str(result.meta.get("reason", "unknown"))
        log.error("parsemend[%s]: no fresh data (%s)", self.name, reason)
        if not self.raise_on_failure:
            return result
        tried = ", ".join(f"{t.parser} ({t.problem})" for t in result.trials) or "no parsers"
        what = (
            "healing was skipped"
            if result.status == "skipped"
            else ("healing did not produce valid data")
        )
        message = f"{self.name}: every parser failed and {what}: {reason}. Tried: {tried}. " + (
            f"Falling back to {len(result.records)} last good records from {result.stale_since}."
            if result.stale_since
            else "There is no last good data."
        )
        raise HealError(message, result)


# ------------------------------------------------------------------ helpers


def _inputs(raw: Input) -> list[str]:
    if isinstance(raw, bytes):
        return [raw.decode("utf-8", errors="replace")]
    if isinstance(raw, str):
        return [raw]
    items = list(raw)
    if not all(isinstance(x, str) for x in items):
        raise TypeError("inputs must be str, bytes, or a sequence of str")
    if not items:
        raise ValueError("no inputs")
    return items


class _LocalHealState:
    """Heal state for stores without ``load_heal_state``: per process only."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}
        self._guard = threading.Lock()

    def load_heal_state(self, name: str) -> dict[str, Any] | None:
        with self._guard:
            state = self._states.get(name)
            return json.loads(json.dumps(state)) if state is not None else None

    def save_heal_state(self, name: str, state: dict[str, Any]) -> None:
        with self._guard:
            self._states[name] = json.loads(json.dumps(state))


_local_states: dict[Hashable, _LocalHealState] = {}
_local_states_guard = threading.Lock()


def _local_state_store(key: Hashable) -> _LocalHealState:
    with _local_states_guard:
        store = _local_states.get(key)
        if store is None:
            store = _local_states[key] = _LocalHealState()
        return store


def _hand_records(outcome: _Outcome) -> tuple[list[Any], str]:
    if outcome.error is not None:
        e = outcome.error
        return [], f"raised {type(e).__name__}: {e}"
    return list(outcome.value), ""


def _sandbox_records(outcome: _Outcome) -> tuple[list[Any], str]:
    if outcome.error is not None:
        return [], f"sandbox failed: {outcome.error}"
    run: SandboxResult = outcome.value
    if run.error:
        return [], run.error
    if run.blocked:
        return [], "attempted forbidden operations: " + ", ".join(run.blocked[:3])
    for o in run.outcomes:
        if not o.ok:
            return [], f"raised {o.error}"
    return [r for o in run.outcomes for r in o.records], ""


def _llm_gate(error: BaseException) -> Any:
    from .gates import GateResult

    return GateResult("llm", False, f"{type(error).__name__}: {error}")


def _dedupe(records: list[T], match_on: Sequence[str] | None) -> list[T]:
    seen: set[str] = set()
    out = []
    for r in records:
        data = r.model_dump(mode="json")
        key = json.dumps(
            [data.get(f) for f in match_on] if match_on else data, sort_keys=True, default=str
        )
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _strip_header(code: str) -> str:
    return re.sub(r"\A(?:#[^\n]*\n)+\n?", "", code)


def _doc(schema: type[BaseModel]) -> str:
    doc = inspect.getdoc(schema) or ""
    if doc.startswith(schema.__name__ + "(") or "Usage docs" in doc:  # pydantic's default
        return ""
    return doc.strip().split("\n\n")[0]


# ---------------------------------------------------------------- decorator


class MendableParser(Generic[T]):
    """A hand parser wrapped by :func:`mendable`. Call it like the original."""

    def __init__(self, fn: HandParser, mender: Mender[T]) -> None:
        self.fn = fn
        self.mender = mender
        functools.update_wrapper(self, fn)

    def __call__(self, raw: Input) -> list[T]:
        return self.mender.parse(raw)

    async def aparse(self, raw: Input) -> list[T]:
        return await self.mender.aparse(raw)

    def run(self, raw: Input) -> MendResult[T]:
        return self.mender.run(raw)

    async def arun(self, raw: Input) -> MendResult[T]:
        return await self.mender.arun(raw)


def mendable(
    *,
    schema: type[T],
    validators: Sequence[Validator] = (),
    store: ParserStore | str | Path | None = None,
    llm: Any | None = None,
    name: str | None = None,
    **options: Any,
) -> Callable[[HandParser], MendableParser[T]]:
    """Decorator form of :class:`Mender`.

    ::

        @mendable(schema=Product, validators=[min_records(3)], llm=AnthropicLLM())
        def parse_products(html: str) -> list[Product]:
            ...

        products = parse_products(html)          # validated, healed if needed
        result = parse_products.run(html)        # full MendResult
        products = await parse_products.aparse(html)
    """

    def wrap(fn: HandParser) -> MendableParser[T]:
        mender = Mender(
            name or _default_name(fn),
            schema,
            parser=fn,
            validators=validators,
            store=store,
            llm=llm,
            **options,
        )
        return MendableParser(fn, mender)

    return wrap


def _default_name(fn: Callable[..., Any]) -> str:
    raw = f"{fn.__module__}.{fn.__qualname__}".replace("<locals>.", "")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw).lstrip("._-")[:100] or "parser"
