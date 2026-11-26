"""Print a Markdown summary table of benchmark result files.

python benchmarks/summarize.py benchmarks/results/local-*.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def row(path: Path) -> str:
    data = json.loads(path.read_text())
    rows = data["rows"]
    healed = [r for r in rows if r["healed"]]
    attempts = [r["attempts"] for r in healed]
    extract = [r["extract_recall"] for r in rows if r["extract_recall"] is not None]
    heldout = [r["heldout_recall"] or 0.0 for r in rows]
    secs = [r["seconds"] for r in healed]
    wrong_accepts = [
        r["scenario"] for r in rows if r["accepted"] and (r["heldout_recall"] or 0) < 1.0
    ]
    return (
        f"| `{path.name}` | {len(healed)}/{len(rows)} "
        f"| {statistics.mean(attempts):.2f} | {statistics.mean(extract):.1%} "
        f"| {statistics.mean(heldout):.1%} "
        f"| {statistics.median(secs):.0f} s ({min(secs):.0f}-{max(secs):.0f}) "
        f"| {', '.join(wrong_accepts) or '-'} |"
        if healed
        else f"| `{path.name}` | 0/{len(rows)} | - | - | - | - | - |"
    )


def main(paths: list[str]) -> int:
    print(
        "| results file | healed | attempts per heal | extraction agreement | "
        "held-out correctness | wall time per heal, median (range) | accepted, held-out < 100% |"
    )
    print("|---|---|---|---|---|---|---|")
    for p in paths:
        print(row(Path(p)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
