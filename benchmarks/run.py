"""Heal benchmark: how often does a backend repair a broken parser?

For each scenario in ``scenarios.py``:

1. run the v1 page through the hand parser (establishes the last good run);
2. run the drifted page: the hand parser fails, parsemend heals;
3. run the accepted parser (in the sandbox) on a held-out catalog rendered
   with the same drift, and compare with the ground truth.

A scenario counts as **healed** when a new parser was accepted *and* it
reproduces at least 90% of the held-out ground truth.

Backends:

* ``oracle``    FakeLLM returning the ground truth and a hand-written correct
                parser. Tests the harness and the gates; NOT a model result.
* ``null``      FakeLLM that "repairs" by returning the old v1 parser. A floor:
                the gates must reject every candidate. NOT a model result.
* ``anthropic`` Claude via the Anthropic SDK (needs credentials). Responses
                are recorded to ``benchmarks/recordings/``.
* ``openai-compat`` any OpenAI-compatible server, e.g. Ollama
                (``--base-url``, ``--extract-model``, ``--repair-model``).
                Recorded the same way.
* ``replay``    replay a recording made by a live backend (``--recording``).

Usage::

    python benchmarks/run.py --backend oracle
    python benchmarks/run.py --backend openai-compat --extract-model gpt-oss:20b
    python benchmarks/run.py --backend anthropic --json benchmarks/results/live.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
try:
    import parsemend  # noqa: F401
except ImportError:  # source checkout without install
    sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from scenarios import (  # noqa: E402
    HELDOUT_SEED,
    SCENARIOS,
    TRAIN_SEED,
    Product,
    Scenario,
    catalog,
    parse_v1,
    render_v1,
)

from parsemend import (  # noqa: E402
    FakeLLM,
    HealError,
    MemoryStore,
    Mender,
    Sandbox,
    agreement,
    in_range,
    min_records,
    not_blank,
    slim,
    unique,
)
from parsemend.gates import coerce, dump  # noqa: E402

HEALED_THRESHOLD = 0.9
# What a user would tell the models about their records. Without the base URL a
# model cannot know that relative links should become absolute (the first live
# run extracted "/p/sku-1" where the schema expects "https://shop.example/p/sku-1").
# Don't end a sentence with the URL: a later run copied the full stop into every
# url ("https://shop.example./p/sku-1"), and the repair model reproduced it.
DESCRIPTION = (
    "Products listed on a shop's catalog page. The shop's base URL is https://shop.example "
    "and url must be the absolute URL of the product page, so resolve relative links "
    "against that base URL. price is in US dollars. in_stock is false when the product "
    "is shown as sold out, out of stock or unavailable."
)
VALIDATORS = [min_records(5), unique("sku"), not_blank("name", "url"), in_range("price", 0.5, 5000)]


@dataclass
class Row:
    scenario: str
    drift: str
    v1_parser_broken: bool
    status: str
    accepted: bool
    attempts: int
    extract_recall: float | None
    output_recall: float | None
    heldout_recall: float | None
    healed: bool
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float
    slim_ratio: float = 0.0
    slim_sku_coverage: float = 0.0
    failure: str = ""
    heldout_field_mismatches: dict[str, int] = field(default_factory=dict)
    extract_field_mismatches: dict[str, int] = field(default_factory=dict)
    attempt_failures: list[str] = field(default_factory=list)


def truth(seed: int) -> list[dict[str, Any]]:
    return catalog(seed)


def backend_for(name: str, scenario: Scenario, shared: Any) -> Any:
    if name == "oracle":
        return FakeLLM(extract=truth(TRAIN_SEED), repairs=[scenario.oracle], model="fake-oracle")
    if name == "null":
        old = "from urllib.parse import urljoin\nfrom bs4 import BeautifulSoup\nBASE = 'https://shop.example'\n\n"
        src = inspect.getsource(parse_v1).replace("def parse_v1(", "def parse(")
        src = "\n".join(line for line in src.splitlines() if '"""' not in line)
        return FakeLLM(extract=truth(TRAIN_SEED), repairs=[old + src], model="fake-null")
    return shared


def recall(records: list[dict[str, Any]], expected: list[dict[str, Any]]) -> float:
    return agreement(records, expected, match_on=["sku"]).recall


def run_scenario(scenario: Scenario, llm: Any, attempts: int) -> Row:
    train, heldout = truth(TRAIN_SEED), truth(HELDOUT_SEED)
    mender = Mender(
        f"bench-{scenario.name}",
        Product,
        parser=parse_v1,
        validators=VALIDATORS,
        store=MemoryStore(),
        llm=llm,
        match_on=["sku"],
        description=DESCRIPTION,
        max_attempts=attempts,
    )
    mender.run(render_v1(train))
    drifted = scenario.render(train)
    try:
        v1_broken = not (recall(parse_v1_all(drifted), train) >= HEALED_THRESHOLD)
    except Exception:
        v1_broken = True

    slim_ratio, coverage = slim_stats(drifted, train)
    started = time.monotonic()
    failure = ""
    try:
        result = mender.run(drifted)
    except HealError as e:
        result = e.result
        failure = str(e)
    seconds = time.monotonic() - started
    heal = result.heal

    heldout_recall = None
    heldout_mismatches: dict[str, int] = {}
    if result.status == "repaired":
        stored = mender.store.versions(mender.name)[0]
        run = Sandbox().run(stored.code, scenario.render(heldout))
        if run.ok and all(o.ok for o in run.outcomes):
            models, errors = coerce([r for o in run.outcomes for r in o.records], Product)
            if errors:
                heldout_recall = 0.0
            else:
                score = agreement(dump(models), heldout, match_on=["sku"])
                heldout_recall, heldout_mismatches = score.recall, score.field_mismatches
        else:
            heldout_recall = 0.0

    tokens = heal.tokens if heal is not None else {"input": 0, "output": 0}
    return Row(
        scenario=scenario.name,
        drift=scenario.drift,
        v1_parser_broken=v1_broken,
        status=result.status,
        accepted=result.status == "repaired",
        attempts=len(heal.attempts) if heal else 0,
        extract_recall=_extract_recall(heal, train),
        output_recall=recall(dump(result.records), train) if result.records else 0.0,
        heldout_recall=heldout_recall,
        healed=result.status == "repaired" and (heldout_recall or 0) >= HEALED_THRESHOLD,
        llm_calls=len(heal.calls) if heal else 0,
        input_tokens=tokens["input"],
        output_tokens=tokens["output"],
        cost_usd=heal.cost_usd if heal else None,
        seconds=round(seconds, 2),
        slim_ratio=slim_ratio,
        slim_sku_coverage=coverage,
        failure=failure[:300],
        heldout_field_mismatches=heldout_mismatches,
        extract_field_mismatches=_extract_mismatches(heal, train),
        attempt_failures=[a.problem[:200] for a in heal.attempts if not a.accepted] if heal else [],
    )


def _extracted(heal: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for call in heal.calls if heal is not None else []:
        try:
            data = json.loads(call.text)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            found.extend(data["records"])
    return found


def _extract_mismatches(heal: Any, train: list[dict[str, Any]]) -> dict[str, int]:
    found = _extracted(heal)
    return agreement(found, train, match_on=["sku"]).field_mismatches if found else {}


def _extract_recall(heal: Any, train: list[dict[str, Any]]) -> float | None:
    """How much of the ground truth the extraction step recovered.

    The extracted records are not kept on the report, so this re-derives them
    from the extraction calls' replies.
    """
    if heal is None or not heal.calls:
        return None
    found: list[dict[str, Any]] = []
    for call in heal.calls:
        try:
            data = json.loads(call.text)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            found.extend(data["records"])
    return recall(found, train) if found else 0.0


def slim_stats(inputs: list[str], expected: list[dict[str, Any]]) -> tuple[float, float]:
    """Model-free check of the slimming step: how much smaller the extraction
    input gets, and what share of the true SKUs survive it."""
    slimmed = [slim(raw) for raw in inputs]
    ratio = sum(len(s) for s in slimmed) / max(1, sum(len(r) for r in inputs))
    text = "\n".join(slimmed)
    coverage = sum(1 for e in expected if e["sku"] in text) / len(expected)
    return round(ratio, 3), round(coverage, 3)


def parse_v1_all(inputs: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in inputs:
        out.extend(parse_v1(raw))
    return out


def summarize(rows: list[Row]) -> dict[str, Any]:
    healed = [r for r in rows if r.healed]
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    return {
        "scenarios": len(rows),
        "healed": len(healed),
        "heal_success_rate": round(len(healed) / len(rows), 3) if rows else 0.0,
        "mean_attempts_when_healed": round(sum(r.attempts for r in healed) / len(healed), 2)
        if healed
        else None,
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "cost_per_heal_usd": round(sum(costs) / len(healed), 4) if costs and healed else None,
        "all_v1_parsers_broken": all(r.v1_parser_broken for r in rows),
        "mean_slim_ratio": round(sum(r.slim_ratio for r in rows) / len(rows), 3) if rows else None,
        "min_slim_sku_coverage": min((r.slim_sku_coverage for r in rows), default=None),
    }


def table(rows: list[Row]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{x:.0%}"

    head = (
        f"{'scenario':<19} {'slim':>5} {'status':<10} {'att':>3} {'extract':>7} {'held-out':>8} "
        f"{'healed':>6} {'calls':>5} {'cost':>9} {'sec':>6}"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        cost = "n/a" if r.cost_usd is None else f"${r.cost_usd:.4f}"
        lines.append(
            f"{r.scenario:<19} {r.slim_ratio:>5.0%} {r.status:<10} {r.attempts:>3} "
            f"{pct(r.extract_recall):>7} {pct(r.heldout_recall):>8} "
            f"{'yes' if r.healed else 'no':>6} {r.llm_calls:>5} {cost:>9} {r.seconds:>6.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--backend",
        choices=["oracle", "null", "anthropic", "openai-compat", "replay"],
        default="oracle",
    )
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="openai-compat server")
    ap.add_argument("--extract-model", help="model for extraction (live backends)")
    ap.add_argument("--repair-model", help="model for repair (live backends)")
    ap.add_argument("--reasoning-effort", help="openai-compat: reasoning_effort for both roles")
    ap.add_argument("--recording", type=Path, help="recording to replay (backend=replay)")
    ap.add_argument("--scenario", action="append", help="run only these scenarios")
    ap.add_argument("--attempts", type=int, default=3, help="max repair attempts per heal")
    ap.add_argument("--json", type=Path, help="write full results as JSON")
    ap.add_argument("-v", "--verbose", action="store_true", help="show parsemend's log")
    args = ap.parse_args(argv)
    if args.verbose:
        import logging

        logging.basicConfig(level=logging.INFO, format="  log: %(message)s")

    shared = None
    label = {
        "oracle": "FakeLLM oracle (harness self-test; NOT a model result)",
        "null": "FakeLLM null repair (floor; NOT a model result)",
    }.get(args.backend, args.backend)
    if args.backend == "anthropic":
        from parsemend import AnthropicLLM, RecordingLLM

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rec = HERE / "recordings" / f"anthropic-{stamp}.json"
        llm = AnthropicLLM()
        shared = RecordingLLM(llm, rec)
        label = (
            f"anthropic (extract={llm.extract_model}, repair={llm.repair_model}); recording {rec}"
        )
    elif args.backend == "openai-compat":
        from parsemend import RecordingLLM
        from parsemend.llm.openai_compat import OpenAICompatLLM

        options = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        compat = OpenAICompatLLM(
            args.base_url,
            extract_model=args.extract_model or "gpt-oss:20b",
            repair_model=args.repair_model or args.extract_model or "gpt-oss:20b",
            extract_options=options,
            repair_options=options,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        slug = f"{compat.extract_model}__{compat.repair_model}".replace(":", "-").replace("/", "-")
        rec = HERE / "recordings" / f"openai-compat-{slug}-{stamp}.json"
        shared = RecordingLLM(compat, rec)
        label = (
            f"openai-compat at {args.base_url} (extract={compat.extract_model}, "
            f"repair={compat.repair_model}"
            + (f", reasoning_effort={args.reasoning_effort}" if args.reasoning_effort else "")
            + f"); recording {rec.relative_to(HERE.parent)}"
        )
    elif args.backend == "replay":
        from parsemend import ReplayLLM

        if not args.recording:
            ap.error("--recording is required for --backend replay")
        shared = ReplayLLM(args.recording)
        label = f"replay of {args.recording}"

    scenarios = [s for s in SCENARIOS if not args.scenario or s.name in args.scenario]
    print(f"backend: {label}\n")
    rows = []
    for scenario in scenarios:
        rows.append(
            run_scenario(scenario, backend_for(args.backend, scenario, shared), args.attempts)
        )
        print(table(rows).splitlines()[-1] if len(rows) > 1 else table(rows))
    summary = summarize(rows)
    print("\n" + json.dumps(summary, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": label,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "summary": summary,
            "rows": [asdict(r) for r in rows],
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
