"""End-to-end heal demo on a fake shop whose redesign breaks the parser.

Offline (default) - replays scripted LLM responses, no network, no API key:

    python examples/shop/demo.py

Live - uses Claude through the Anthropic SDK and records the responses:

    export ANTHROPIC_API_KEY=...
    python examples/shop/demo.py --live

The demo uses a fresh temporary store each run unless you pass --store DIR.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
try:
    import parsemend  # noqa: F401
except ImportError:  # running from a source checkout without installing
    sys.path.insert(0, str(HERE.parents[1] / "src"))

sys.path.insert(0, str(HERE))

from shop import VALIDATORS, Product, parse_products  # noqa: E402

from parsemend import FileStore, HealError, Mender, ReplayLLM  # noqa: E402


def banner(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 70 - len(text)))


def build_llm(live: bool, out: Path) -> object:
    if not live:
        return ReplayLLM(HERE / "scripted_responses.json")
    from parsemend import AnthropicLLM, RecordingLLM

    print(f"(live mode: recording responses to {out})")
    return RecordingLLM(AnthropicLLM(), out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--live", action="store_true", help="call Claude instead of replaying")
    ap.add_argument("--store", type=Path, help="parser store directory (default: a temp dir)")
    ap.add_argument("-v", "--verbose", action="store_true", help="show parsemend's log")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR, format="  log: %(message)s"
    )

    v1 = (HERE / "site" / "v1.html").read_text("utf-8")
    v2 = (HERE / "site" / "v2.html").read_text("utf-8")
    tmp = tempfile.TemporaryDirectory(prefix="parsemend-demo-")
    store_dir = args.store or Path(tmp.name)
    store = FileStore(store_dir)

    mender = Mender(
        "kettle-and-leaf",
        Product,
        parser=parse_products,
        validators=VALIDATORS,
        store=store,
        llm=build_llm(args.live, HERE / "recorded_live.json"),
        match_on=["sku"],
    )

    banner("1. The shop as the parser knows it (v1)")
    result = mender.run(v1)
    print(result.explain())
    print(f"  first record: {result.records[0].model_dump()}")

    banner("2. The shop is redesigned (v2): the hand parser finds nothing")
    print(f"  parse_products(v2) -> {len(parse_products(v2))} records")

    banner("3. parsemend heals")
    try:
        result = mender.run(v2)
    except HealError as e:
        print(e.result.explain())
        print(f"\nHeal failed: {e}")
        return 1
    print(result.explain())
    print(f"  first record: {result.records[0].model_dump()}")

    banner("4. The accepted parser, stored with provenance")
    (stored,) = store.versions("kettle-and-leaf")
    meta = {
        k: stored.provenance[k]
        for k in ("model", "attempt", "agreement", "input_sha256", "created_at")
    }
    print(json.dumps(meta, indent=2))
    path = store_dir / "kettle-and-leaf" / "parsers" / f"{stored.label}.py"
    print(f"  code: {path}")
    print("  " + "\n  ".join(stored.code.splitlines()[:8]) + "\n  ...")

    banner("5. Next run: the stored parser is used, no LLM calls")
    result = mender.run(v2)
    print(result.explain())

    if args.store is None:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
