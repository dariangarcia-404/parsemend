# Heal benchmark

Ten synthetic layout drifts of one product catalog, and a harness that measures
how often a backend turns a broken parser into a working one.

```bash
python benchmarks/run.py --backend oracle      # offline, ~4 s
python benchmarks/run.py --backend null        # offline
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

**No live-model numbers are reported here.** This repository was built without
an API key, so the Anthropic backend has not been run. The two committed result
files come from fake backends and test the harness, not a model:

* `results/fake-oracle.json`: the backend returns the ground truth and a
  correct parser written by hand for each scenario (`Scenario.oracle`).
  10/10 healed in 1 attempt each. This shows that every drift breaks the v1
  parser, that a correct parser passes every gate and generalizes to the
  held-out catalog, and that the harness measures what it claims to.
* `results/fake-null.json`: the backend "repairs" by returning the old v1
  parser. 0/10 healed, every candidate rejected (9 by the agreement gate, 1 by
  the sandbox gate when the parser crashed on the new price format). This is
  the floor: the gates do not accept a non-fix.

To measure a model, run the `anthropic` backend. Responses are recorded under
`benchmarks/recordings/`, so a run can be replayed offline and shared.
