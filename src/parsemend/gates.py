"""The gates a candidate parser must pass before it is accepted.

In order (the first failure stops evaluation and becomes the feedback for the
next attempt):

1. ``static``     AST policy: allow-listed imports, no dangerous builtins or
                  attributes, defines ``parse(raw)``.
2. ``sandbox``    runs in the subprocess sandbox within the time/memory limits,
                  without touching anything the audit hook denies, and
                  returns a list of dicts for every input.
3. ``control``    on an empty document it returns no records. Catches parsers
                  that hardcode the expected output.
4. ``schema``     every record validates against the Pydantic schema.
5. ``agreement``  reproduces at least ``min_agreement`` of the reference
                  records (what the extraction model read off the page).
6. ``validators`` the user's validators pass (plus the drop-vs-last-good check).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .compare import Agreement, agreement
from .policy import check_source
from .sandbox import SandboxResult
from .validators import ValidationReport, Validator, run_validators

T = TypeVar("T", bound=BaseModel)

CONTROL_INPUT = ""


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Evaluation(Generic[T]):
    """Every gate result for one candidate, plus its output if it ran."""

    gates: list[GateResult] = field(default_factory=list)
    records: list[T] = field(default_factory=list)
    agreement: Agreement | None = None
    report: ValidationReport | None = None

    @property
    def accepted(self) -> bool:
        return bool(self.gates) and all(g.passed for g in self.gates) and len(self.gates) == 6

    @property
    def failure(self) -> GateResult | None:
        return next((g for g in self.gates if not g.passed), None)

    def feedback(self) -> str:
        """A specific, actionable description of why the candidate failed."""
        f = self.failure
        return "accepted" if f is None else f"{f.name} gate failed: {f.detail}"


def coerce(
    raw_records: Iterable[Mapping[str, Any] | BaseModel], schema: type[T]
) -> tuple[list[T], list[str]]:
    """Validate records into ``schema``; return (valid models, error strings)."""
    models: list[T] = []
    errors: list[str] = []
    for i, rec in enumerate(raw_records):
        try:
            if isinstance(rec, schema):
                models.append(rec)
            elif isinstance(rec, BaseModel):
                models.append(schema.model_validate(rec.model_dump()))
            else:
                models.append(schema.model_validate(rec))
        except ValidationError as e:
            first = e.errors()[0]
            loc = ".".join(str(p) for p in first.get("loc", ()))
            errors.append(
                f"record {i}: {loc}: {first.get('msg')} (got {first.get('input')!r})"[:300]
            )
    return models, errors


def dump(records: Sequence[BaseModel]) -> list[dict[str, Any]]:
    return [r.model_dump(mode="json") for r in records]


def static_gate(code: str, allowed_imports: Iterable[str]) -> GateResult:
    problems = check_source(code, allowed_imports)
    if problems:
        return GateResult("static", False, "; ".join(str(p) for p in problems[:8]))
    return GateResult("static", True)


def evaluate_run(
    evaluation: Evaluation[T],
    run: SandboxResult,
    n_inputs: int,
    schema: type[T],
    reference: Sequence[dict[str, Any]],
    validators: Sequence[Validator],
    min_agreement: float,
    match_on: Sequence[str] | None = None,
    compare: Sequence[str] | None = None,
    last_good_count: int | None = None,
    min_ratio_of_last_good: float | None = None,
) -> Evaluation[T]:
    """Apply gates 2-6 to a sandbox run of ``inputs + [CONTROL_INPUT]``."""
    gates = evaluation.gates

    # 2. sandbox
    if run.error:
        gates.append(GateResult("sandbox", False, run.error))
        return evaluation
    if run.blocked:
        gates.append(
            GateResult(
                "sandbox",
                False,
                "the parser attempted forbidden operations: " + ", ".join(run.blocked[:5]),
            )
        )
        return evaluation
    real, control = run.outcomes[:n_inputs], run.outcomes[n_inputs:]
    failed = [(i, o) for i, o in enumerate(real) if not o.ok]
    if failed:
        i, o = failed[0]
        where = f"input {i + 1} of {n_inputs}" if n_inputs > 1 else "the document"
        gates.append(GateResult("sandbox", False, f"parse() raised on {where}: {o.error}"))
        return evaluation
    gates.append(GateResult("sandbox", True, f"ran in {run.duration:.2f}s"))

    # 3. control
    if control and control[0].ok and control[0].records:
        gates.append(
            GateResult(
                "control",
                False,
                f"parse('') returned {len(control[0].records)} records; every value must come "
                "from the input, so an empty document must give []",
            )
        )
        return evaluation
    gates.append(GateResult("control", True))

    # 4. schema
    raw_records = [r for o in real for r in o.records]
    models, errors = coerce(raw_records, schema)
    if errors:
        gates.append(
            GateResult(
                "schema",
                False,
                f"{len(errors)} of {len(raw_records)} records do not match the schema, e.g. "
                + "; ".join(errors[:3]),
            )
        )
        return evaluation
    evaluation.records = models
    gates.append(GateResult("schema", True, f"{len(models)} records"))

    # 5. agreement
    score = agreement(dump(models), reference, match_on=match_on, compare=compare)
    evaluation.agreement = score
    if score.recall < min_agreement:
        detail = f"{score.summary()}; need at least {min_agreement:.0%}"
        if score.field_mismatches:
            fields = ", ".join(f"{k} ({v}x)" for k, v in list(score.field_mismatches.items())[:5])
            detail += f". Fields that differ: {fields}"
        if score.examples:
            detail += ". Examples: " + "; ".join(score.examples[:3])
        gates.append(GateResult("agreement", False, detail))
        return evaluation
    gates.append(GateResult("agreement", True, score.summary()))

    # 6. validators
    report = run_validators(models, validators, last_good_count, min_ratio_of_last_good)
    evaluation.report = report
    gates.append(
        GateResult("validators", report.ok, "" if report.ok else "; ".join(report.problems))
    )
    return evaluation
