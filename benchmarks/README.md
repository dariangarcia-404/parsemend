# Heal benchmark

Ten synthetic layout drifts of one product catalog, and a harness that measures
how often a backend turns a broken parser into a working one.

```bash
python benchmarks/run.py --backend oracle      # offline, ~4 s
python benchmarks/run.py --backend null        # offline
python benchmarks/run.py --backend openai-compat --extract-model gpt-oss:20b --repair-model gpt-oss:20b
python benchmarks/run.py --backend anthropic --json benchmarks/results/live.json   # needs a key
python benchmarks/run.py --backend replay --recording benchmarks/recordings/<file>.json
```

## What it does

Every scenario starts from the same v1 page, a product table, and the same
hand-written v1 parser (`scenarios.parse_v1`). For each scenario the harness:

1. parses the v1 page, which records a last good run of 24 products;
2. renders the same 24 products in the drifted layout. The v1 parser fails and
   parsemend heals: extraction, then up to 3 repair attempts through the gates;
3. runs the accepted parser, in the sandbox, on a **held-out** catalog of 24
   different products rendered with the same drift.

A scenario is **healed** only if a parser was accepted *and* it reproduces at
least 90% of the held-out ground truth. A parser that memorised the first page
fails step 3.

| scenario | drift |
|---|---|
| `renamed_classes` | every class name changed |
| `table_to_cards` | table rows became cards; SKU moved into text |
| `attribute_moves` | values moved into `data-*` attributes; visible price rounded |
| `json_in_script` | server HTML is empty; data in `__NEXT_DATA__` JSON |
| `json_api` | HTML replaced by a JSON API; price in cents, renamed keys |
| `pagination` | results split over 3 pages with a new list layout |
| `reordered_columns` | classes removed, columns reordered; only headers identify them |
| `microdata` | schema.org microdata; price only in a `meta` attribute |
| `price_format` | European number format; stock shown as an icon |
| `wrappers_and_ads` | nested wrappers and look-alike sponsored tiles to exclude |

## Columns

* `slim`: slimmed extraction input as a share of the raw input. These pages
  have little noise, so the ratio is high. `slim_sku_coverage` in the JSON
  checks that every true SKU survives slimming (it does in all ten).
* `att`: repair attempts used.
* `extract`: share of the ground truth recovered by the extraction step.
* `held-out`: share of the held-out ground truth the accepted parser reproduces.
* `cost`: summed estimated cost of the heal's LLM calls (`n/a` when the backend
  reports none).

The summary gives the heal success rate, mean attempts per successful heal, and
cost per heal (total cost divided by healed scenarios).

## Results

### Local open-weight models (real model runs)

These are the only real-model numbers in this repository. **They come from local
open-weight models served by Ollama, not from Claude.** No Anthropic key was
available, so the `anthropic` backend has not been run.

* **Setup:** an Apple M5 Max laptop with 128 GiB of memory, Ollama 0.40.18, and the
  `openai-compat` backend at `http://localhost:11434/v1`.
* **`gpt-oss:20b`:** 20.9B parameters, MXFP4, 13 GB. It used the default reasoning
  effort and JSON-schema structured output, which Ollama accepted.
* **`qwen3-coder-next:latest`:** 79.7B parameters, Q4_K_M, 51 GB.
* **Run order:** runs were sequential, one at a time.
* **Configuration:** at most 3 repair attempts, and agreement of at least 90%.
* **Healed:** a parser was accepted *and* it reproduces at least 90% of a
  held-out catalog it never saw.

Two configurations:

| configuration | extraction model | repair model |
|---|---|---|
| A | `gpt-oss:20b` | `gpt-oss:20b` |
| B | `gpt-oss:20b` | `qwen3-coder-next:latest` |

Every run, in order. "Extraction agreement" is the share of the ground truth that
the extraction step got exactly right. "Held-out correctness" is the share of the
held-out ground truth that the accepted parser reproduces (a scenario that was
not healed counts as 0%). Wall time is per heal: extraction, all repair attempts
and the sandbox runs, with a model already loaded.

| results file | healed | attempts per heal | extraction agreement | held-out correctness | wall time per heal, median (range) | accepted, held-out < 100% |
|---|---|---|---|---|---|---|
| `local-gpt-oss-20b-run1-before-link-fix.json` | 10/10 | 1.10 | 97.5% | 99.6% | 36 s (19-55) | microdata |
| `local-gpt-oss-20b-run2-before-prompt-fix.json` | 9/10 | 1.11 | 100.0% | 90.0% | 46 s (35-56) | - |
| `local-gpt-oss-20b-run3-before-description-fix.json` | 9/10 | 1.33 | 89.6% | 90.0% | 42 s (30-67) | renamed_classes |
| `local-gpt-oss-20b-run4.json` | 10/10 | 1.10 | 99.6% | 100.0% | 32 s (28-57) | - |
| `local-gpt-oss-20b-run5.json` | 10/10 | 1.20 | 99.6% | 100.0% | 35 s (29-66) | - |
| `local-gpt-oss-20b-run6.json` | 10/10 | 1.00 | 100.0% | 100.0% | 31 s (21-48) | - |
| `local-gpt-oss-20b__qwen3-coder-next-run1.json` | 10/10 | 1.20 | 100.0% | 100.0% | 31 s (24-47) | - |
| `local-gpt-oss-20b__qwen3-coder-next-run2.json` | 10/10 | 1.10 | 100.0% | 100.0% | 28 s (22-43) | - |
| `local-gpt-oss-20b__qwen3-coder-next-run3.json` | 10/10 | 1.10 | 100.0% | 100.0% | 31 s (27-42) | - |

The first three runs found real problems. Each was fixed before the next run, so
the runs before a fix measure older code.

| run | code at the time | outcome |
|---|---|---|
| A run 1 | initial | 10/10 by the benchmark's 90% bar, but one heal was wrong (below) |
| A run 2 | `<link itemprop>` fix | 9/10 |
| A run 3 | `<document>` prompt fix | 9/10, plus one wrong parser accepted |
| A runs 4-5, B runs 1-2 | base-URL description fix | 10/10 |
| A run 6, B run 3 | single-underscore names allowed | 10/10, the final code |

On the final code (A run 6 and B run 3):

* **Healed:** 10/10 for each configuration.
* **Attempts per heal:** 1.0 for A and 1.1 for B.
* **Extraction agreement:** 100%.
* **Held-out correctness:** 100%.
* **Median wall time per heal:** 31 s for both. A ranged from 21 to 48 s and B
  from 27 to 42 s.
* **Whole suite:** about 5.5 minutes for each configuration (A 331 s, B 320 s).

Across the five runs since the base-URL fix (A runs 4-6, B runs 1-3), all 50
heals succeeded with 1.0 to 1.2 attempts per heal. Ten scenarios and a handful
of runs is a small sample. Treat the numbers as "this works on these drifts",
not as a model ranking.

### Failure modes seen in the live runs

1. **Slimming dropped the data, and the gates could not tell (run 1).**
   * **What happened:** on the `microdata` page, stock status exists only in
     `<link itemprop="availability" href=".../OutOfStock">`. Slimming removed all
     `<link>` tags. The extraction model marked every product in stock, and the
     repair model, reading the same slimmed page, wrote a parser that did the
     same.
   * **Why the gates passed it:** the agreement gate compares the parser with the
     extraction, so a mistake made by both passes. Extraction agreement was 75%,
     and held-out correctness was 96% only because the held-out catalog has one
     out-of-stock product.
   * **Fix:** slimming now keeps `<link>` and `<meta>` with `itemprop`/`property`.
2. **A prompt artifact taken for input (run 2).**
   * **What happened:** for the JSON API scenario, `gpt-oss:20b` wrote three
     parsers that looked for the `<document>` tags the prompt wraps the sample in.
     All three returned nothing, and "the parser returned no records" did not
     tell it why.
   * **Fix:** the prompt now says the tags are not part of `raw`. When a
     candidate returns zero records, the feedback quotes the start of the real
     input.
3. **The repair model copies the reference's mistakes (run 3).**
   * **What happened:** the record description ended a sentence with
     "https://shop.example.", and the extraction model put that full stop into
     all 24 URLs. The repair model wrote a parser that reproduced the bad URLs
     exactly. It passed every gate and failed the held-out check (0%).
   * **Fix:** a wording change in the benchmark's description. The lesson for
     users is to write validators for what matters, for example a URL pattern.
4. **Static-gate false positives (runs 1-5).** Six candidates were rejected for
   names like `_parse_price` or `for _ in ...`. Each cost one attempt. Single-
   underscore names are now allowed; underscore attributes and dunder names are
   still banned.
5. **Ordinary wrong first tries**, which the agreement gate caught and the
   feedback fixed on the next attempt:
   * the SKU prefix dropped (`18271` instead of `SKU-18271`);
   * cents parsed as whole dollars in the European price format (77343 instead
     of 773.43);
   * stock status inverted on the ads page;
   * six stock flags wrong on the paginated pages.

Failure modes 1 and 3 matter most. The agreement gate measures consistency with
the extraction model, not truth. When extraction is wrong in a systematic way,
the repair model fits the mistake. Your validators and the extraction model's
view of the page are the only checks against that.

### Replaying the runs offline

Every live run was recorded. The nine recordings are in `recordings/` (about
450 KB in total) and are listed in each result file's `backend` field. They
replay without a server, and the recorded replies go through the real gates
and sandbox:

```bash
python benchmarks/run.py --backend replay \
  --recording benchmarks/recordings/openai-compat-gpt-oss-20b__gpt-oss-20b-20261126T104903Z.json
```

`tests/test_bench.py` replays the two final recordings in CI.

To rerun live:

```bash
pip install 'parsemend[openai]'
python benchmarks/run.py --backend openai-compat --base-url http://localhost:11434/v1 \
  --extract-model gpt-oss:20b --repair-model qwen3-coder-next:latest --json out.json
```

`benchmarks/summarize.py results/*.json` prints the table above.

### Fake baselines (harness tests, not model results)

* `results/fake-oracle.json`: the backend returns the ground truth and a
  correct parser written by hand for each scenario (`Scenario.oracle`). 10/10
  healed in 1 attempt each. This shows that every drift breaks the v1 parser,
  that a correct parser passes every gate and generalizes to the held-out
  catalog, and that the harness measures what it claims to.
* `results/fake-null.json`: the backend "repairs" by returning the old v1
  parser. 0/10 healed, and every candidate was rejected: 9 by the agreement
  gate, and 1 by the sandbox gate when the parser crashed on the new price
  format. This is the floor; the gates do not accept a non-fix.
