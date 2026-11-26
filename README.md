# parsemend

Self-healing parsers. When a site redesign breaks your parser, parsemend keeps
the data fresh with a cheap model, has a strong model write a replacement
parser, and accepts the new parser only after it passes a set of gates inside a
sandbox.

It works on anything a parser turns into typed records: HTML pages, JSON API
responses, text. It generalizes the self-healing step of a private scraper.

## How it works

```
input ─▶ stored parsers (newest first) ─▶ hand parser ─▶ validate ─┬─ ok ─▶ records
                                                                    │
                                                                    └─ all broken
                                                                         │
     1. cheap model reads records off the slimmed input (structured output)
        └─ fails validation ─▶ last good data + HealError
                                                                         │
     2. strong model writes parse(raw) ──▶ gates ──┬─ pass ─▶ store vN.py ─▶ records
              ▲                                    │
              └──── reason it failed (≤ N tries) ◀─┘
                                                                         │
     3. all tries rejected ─▶ serve the step-1 records (fresh, validated)
```

* **Validation** decides when a parser is broken: your Pydantic schema, your
  validators (`min_records(5)`, `unique("sku")`, ranges, any function), and a
  check that the record count did not fall below half of the last good run.
* **Step 1** keeps today's data fresh. By default `claude-haiku-5-5` extracts
  the records with structured output, so the reply always matches your schema.
  If these records fail validation too, nothing is trusted: you get the last
  good data and a `HealError` that says what was tried.
* **Step 2** repairs the code. By default `claude-opus-5-5` writes a new
  `parse(raw) -> list[dict]`. Each candidate goes through the gates below. A
  rejected candidate's reason is sent back with the next request, up to
  `max_attempts` (default 3).
* **Step 3**: accepted parsers are saved as numbered files with provenance and
  tried before the hand parser on later calls, so the model is not called again
  until the layout changes again.
* **Heal control** decides whether steps 1-3 run at all: one heal at a time per
  parser, a cooldown after failed heals, no second heal of a layout that
  already failed, and an optional budget. See [Heal control](#heal-control).

parsemend fixes **layout drift**: renamed classes, tables turned into cards,
data moved into attributes or JSON. It cannot fix a change in *how* the data is
fetched (a new URL, a login, bot protection, rate limits). parsemend never
fetches anything; that part stays yours.

## Quick start

```bash
pip install 'parsemend[anthropic] @ git+https://github.com/dariangarcia-404/parsemend'  # Python 3.10+, macOS or Linux
export ANTHROPIC_API_KEY=sk-ant-...
```

```python
from bs4 import BeautifulSoup
from pydantic import BaseModel
from parsemend import AnthropicLLM, mendable, min_records, unique


class Product(BaseModel):
    sku: str
    name: str
    price: float


@mendable(schema=Product, validators=[min_records(5), unique("sku")], llm=AnthropicLLM())
def parse_products(html: str) -> list[Product]:
    soup = BeautifulSoup(html, "html.parser")
    return [
        Product(sku=li["data-sku"], name=li.h2.text, price=float(li["data-price"]))
        for li in soup.select("li.product")
    ]


products = parse_products(html)  # validated; healed and stored if the layout changed
```

The same with a class, and async:

```python
from parsemend import Mender

mender = Mender(
    "shop", Product, parser=parse, validators=[...], llm=AnthropicLLM(), store=".parsemend"
)
result = mender.run(html)  # MendResult: records, status, trials, heal report
print(result.explain())
products = await mender.aparse(html)  # same flow, async LLM calls and subprocesses
```

`result.status` is `parsed` (an existing parser worked), `repaired` (a new
parser was accepted), `extracted` (repair failed but step 1's records passed
validation), `stale` (healing produced nothing valid) or `skipped` (heal
control did not heal; `result.skipped` says why). When there is no fresh data,
`parse()` raises `HealError`; `err.last_good` holds the last records that
passed validation, so you can keep serving them. Pass `raise_on_failure=False`
to get a `stale` or `skipped` result instead.

Without `llm=...`, nothing calls a model: you still get validation, the
last-good fallback and a clear error. A `Mender` with no hand parser
bootstraps one from the first input.

## The gates

A candidate parser is accepted only if it passes all six, in order. The first
failure becomes the feedback for the next attempt.

| gate | checks | typical feedback |
|---|---|---|
| `static` | AST allow-list: imports, no `eval`/`open`/`getattr`, no `_private` names, defines `parse(raw)` | `line 3: import of 'os' is not allowed` |
| `sandbox` | runs in a separate restricted process within the time limit, returns a list of dicts, touches nothing the audit hook denies | `parse() raised on the document: AttributeError: ... line 9 in parse: ...` |
| `control` | `parse("")` returns no records, so output cannot be hardcoded | `parse('') returned 8 records` |
| `schema` | every record validates against your Pydantic model | `record 0: price: Input should be a valid number (got 'n/a')` |
| `agreement` | reproduces at least 90% of step 1's records (`min_agreement`) | `reproduced 4/12 (recall 33%). Fields that differ: price (8x). price: expected 18.5, got 18.0` |
| `validators` | your validators and the drop-vs-last-good check | `only 2 records (expected at least 5)` |

Records are matched on `match_on` fields if you give them (e.g. `["sku"]`),
otherwise on their string, bool and integer fields. Numbers agree within 1%,
strings after whitespace and case normalization.

Each accepted parser is stored as `.parsemend/<name>/parsers/v0001.py` plus
`v0001.json` with its provenance: model, time, input SHA-256, attempt number,
agreement scores, every gate result, estimated cost so far, and the code's
SHA-256. A version whose file no longer matches its hash is skipped.

## Heal control

A heal costs an extraction call per chunk plus up to `max_attempts` repair
calls. Heal control keeps a page that stays broken from paying that on every
call. Its state lives in the store per parser (`heal_state.json` for a
`FileStore`): when heals were tried, consecutive failures, the next allowed
heal, the layouts that failed, and a ledger of heal costs. When every parser
fails, the Mender takes the parser's **heal lock** and then checks, in order:

1. **Budget** (a hard cap): `max_heals` heals and `max_cost_usd` estimated
   dollars per rolling `budget_window`. The dollar check looks ahead: a heal
   is skipped when the spend so far plus the average heal cost in the window
   would pass the cap.
2. **Layout fingerprint**: if a heal already failed on this input's layout,
   it is not healed again for `fingerprint_ttl`. The fingerprint hashes the
   slimmed markup's structure (tags, attribute names, class names; JSON keys
   and types), not its data, so new prices or a different number of products
   do not count as a new layout (`parsemend.structural_fingerprint`).
   Failures caused only by the LLM backend (outages, refusals) do not mark
   the layout.
3. **Cooldown**: after `n` consecutive failed heals, the next waits
   `min(max_cooldown, cooldown * backoff_factor ** (n - 1))` seconds, times a
   random factor in `[1 - jitter, 1 + jitter]`.

A heal that ends `repaired` succeeds; `extracted` (the repair failed) and
`stale` count as failures. A successful heal, or an existing parser that
works again, resets the cooldown. While a heal is skipped, the run serves the
last good records, which after a failed repair are the records step 1
extracted. The result says why:

```
status: skipped (8 records)
  parser hand: failed - only 0 records (expected at least 5)
  heal skipped (cooldown): 2 consecutive failed heals; next heal allowed in 9m; retry after 2026-11-26T10:42:13+00:00
  serving last good data from 2026-11-26T10:22:05+00:00
```

`result.skipped` is a `HealSkipped` with `reason` (`cooldown`,
`fingerprint`, `budget` or `in_progress`), `detail`, `retry_at` and the
input's `fingerprint`.

**Concurrency.** Heals of one parser never overlap. Threads and asyncio
tasks in one process share an in-process lock per store and parser name,
even across `Mender` instances; processes that share a `FileStore`
directory also take an advisory `flock` on `<store>/<name>/heal.lock`. A
caller that had to wait re-checks afterwards: if the other heal stored a
parser, it is tried first; if the other heal failed, the waiter is in the
cooldown and serves its extracted records. Async callers wait with
`asyncio.sleep`, so the event loop keeps running.

```python
from parsemend import HealPolicy, Mender

mender = Mender(
    "shop",
    Product,
    parser=parse,
    llm=AnthropicLLM(),
    heal_policy=HealPolicy(
        cooldown=300,  # seconds after the first failed heal (default)
        backoff_factor=2.0,  # x2 per further failure (default)
        max_cooldown=6 * 3600,  # default
        jitter=0.2,  # +/- 20% (default)
        dedupe_fingerprints=True,  # default
        fingerprint_ttl=24 * 3600,  # default; None = until reset_heal_state()
        max_heals=10,  # per budget_window; default None (no cap)
        max_cost_usd=5.00,  # per budget_window; default None (no cap)
        budget_window=24 * 3600,  # default
        extract_during_cooldown=False,  # default; see below
        lock_timeout=300,  # seconds to wait for a concurrent heal (default)
    ),
)
mender.heal_state()  # HealState: failures, next_heal_at, ledger, ...
mender.reset_heal_state()  # after changing validators or backend; keeps the budget
```

* `extract_during_cooldown=True` still runs the cheap step 1 while a repair
  is in cooldown or the layout is known to fail, and serves its records if
  they pass validation (status `extracted`, with `result.skipped` set). Its
  cost counts toward `max_cost_usd`; the budget itself is never bypassed.
* `lock_timeout=0` does not wait for a concurrent heal: the run is skipped
  with reason `in_progress`.
* `mender.heal(raw)` is an explicit request: it ignores the cooldown and the
  layout check, but not the budget.
* `HealPolicy.disabled()` turns off the cooldown and the layout check (heal
  on every failure, as before); the lock and any budget you pass still apply.
* Backends that report no cost (fakes, unpriced models) count as $0, so pair
  `max_cost_usd` with `max_heals`.
* `clock=` and `random=` are injectable, for tests.
* A custom store without `load_heal_state`/`save_heal_state` still works; its
  heal state then lives in memory, per process.

## Security

Generated code is untrusted: the model wrote it after reading a page that
someone else controls. parsemend never imports or `exec`s it in your process.
In short:

* the static check above rejects obvious attacks and explains why;
* every run is a new `python -I -B` process with an empty environment (no API
  keys), a temp directory, its own process group, and a wall-clock timeout;
* inside it: CPU, file-size and process rlimits (plus memory on Linux), an
  audit hook that denies file access outside the Python installation, sockets,
  subprocesses and `ctypes`, and reduced builtins;
* on macOS, `sandbox-exec` denies all network, file writes, `exec`, and reads
  (even `stat`) under your home directory; on Linux, a new network namespace when the kernel allows it.
  `strict_sandbox=True` refuses to run generated code without one of these.

Read [SECURITY.md](SECURITY.md) for the threat model and, more importantly,
what is **not** protected (interpreter and kernel bugs, Linux file reads,
wrong data that passes your validators, what is sent to the model provider).

## LLM backends

A backend turns one request into one response:

```python
class LLM(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


class AsyncLLM(Protocol):
    async def acomplete(self, request: LLMRequest) -> LLMResponse: ...
```

`LLMRequest` carries `purpose` (`"extract"` or `"repair"`), a system prompt, a
stable `context` (cacheable), a `prompt`, and for extraction a Pydantic
`output_type` plus the equivalent `json_schema`. parsemend owns the prompts
(`prompts.py`) and validates every reply itself, so a backend for another
provider is a few lines.

* `AnthropicLLM()` uses the official SDK: Haiku 5.5 with structured output and
  low effort for extraction; Opus 5.5 at high effort for repair, with the
  server-side refusal fallback enabled. Both stream, and the stable part of the
  prompt is marked for prompt caching. Models, effort and prices are
  constructor arguments.
* `OpenAICompatLLM(base_url, extract_model=..., repair_model=...)` talks to any
  OpenAI-compatible server through the `openai` SDK, including local ones such
  as Ollama (`pip install 'parsemend[openai]'`). Extraction asks for JSON-schema
  output, steps down to JSON mode or no constraint if the server refuses, and
  validates the reply with Pydantic either way, failing closed.
* `FakeLLM(extract=records, repairs=[code, ...])` returns scripted answers, for
  tests.
* `RecordingLLM(inner, path)` saves every response; `ReplayLLM(path)` plays a
  recording back offline.

Each `LLMResponse` has token counts and an estimated cost from a price table
(`llm/pricing.py`; `None` for unknown models and fakes).
`result.heal.cost_usd` sums a heal.

## Slimming

Pages are mostly noise for a prompt. `slim()` detects HTML, JSON or text.
For HTML it drops scripts, styles, SVG, comments and noise attributes, and keeps
structure, `class`/`id`, `href`, `data-*`, `aria-*`, microdata and JSON data
islands (`application/json`, JSON-LD, `__NEXT_DATA__`), compacted. Budgets are
approximate tokens (characters / 4). Over budget, long runs of similar siblings
are collapsed to a few examples with a comment saying how many were dropped;
only then is the text cut. Long JSON arrays are shortened the same way.

The repair prompt needs class names. The extraction prompt often does not:
`Mender(extract_keep_attrs=LEAN_KEEP_ATTRS)` drops them. On two saved pages
from a real scraper, default slimming kept 67% and 88% of the raw characters,
and the lean set kept 38% and 52%. The synthetic benchmark pages carry little
noise, so the slimmed text is 74-101% of their size: it can even grow a little,
because attributes are re-serialized with quotes.

## Example and benchmark

* [`examples/shop`](examples/shop) is a fake tea shop whose redesign breaks
  the hand parser. `python examples/shop/demo.py` runs the whole heal offline
  with scripted responses (written by hand, labeled as such); `--live` uses
  Claude.
* [`benchmarks`](benchmarks) has ten synthetic layout drifts: renamed
  classes, table to cards, attribute moves, JSON in a script tag, a JSON API,
  pagination, reordered columns, microdata, price formats, and look-alike ads.
  Its harness reports heal success, attempts, extraction agreement and cost per
  heal for any backend. It also checks each accepted parser on a held-out
  catalog it never saw.

### Benchmark results

**Local open-weight models, not Claude.** These ran through Ollama on an
Apple M5 Max laptop. No Anthropic key was available, so Claude has not been
benchmarked here. On the final code:

| extraction / repair model | healed | attempts per heal | extraction agreement | held-out correctness | median wall time per heal |
|---|---|---|---|---|---|
| `gpt-oss:20b` / `gpt-oss:20b` | 10/10 | 1.0 | 100% | 100% | 31 s |
| `gpt-oss:20b` / `qwen3-coder-next` (80B, Q4) | 10/10 | 1.1 | 100% | 100% | 31 s |

* **Earlier runs:** the first gpt-oss runs scored 10/10 (one of those heals
  wrong), 9/10 and 9/10.
* **What they exposed:** each found a real problem, which was then fixed:
  * slimming dropped `<link itemprop>` data;
  * a prompt artifact was mistaken for input;
  * a wrong URL from the extraction step was faithfully copied by the
    repair model.
* **Same code, repeated:** all five runs since gave 10/10.

Two of those failures got past every gate, because the agreement gate checks
consistency with the extraction model, not truth. Every run, the failure modes
and offline replays of all nine recorded runs are in
[`benchmarks/README.md`](benchmarks/README.md).

The fake backends test the harness itself, not a model. A correct oracle
heals 10/10, and a do-nothing repair heals 0/10.

## Limits

* It fixes layout drift, not fetching, auth or bot protection.
* Each sandboxed run starts an interpreter and imports bs4: about 0.3 s per
  run on an Apple M5 Max laptop (macOS, Python 3.12). Stored parsers pay this
  on every call; hand parsers run in-process.
* Step 2 can only be as good as step 1: the agreement gate trusts the
  extraction model's reading of the page. In the benchmark, a systematic
  extraction mistake was copied by the repair model and passed every gate.
  Validators are your check on both.
* Generated parsers can use only the allowed modules (`bs4`, `re`, `json`,
  `datetime`, `decimal`, `html`, `math`, `urllib.parse` and a few more). Add
  e.g. `lxml` with `allowed_imports=`.
* Windows has no OS-level isolation and is not tested.
* One `Mender` can be shared by threads and asyncio tasks, but then your
  hand parser and validators run concurrently and must be thread-safe.
* The cross-process heal lock is an advisory `flock`. It works for processes
  on one machine; on network filesystems (NFS, SMB) it may not, so give each
  machine its own store directory there.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                 # 250+ tests, offline
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                   # strict
python examples/shop/demo.py
python benchmarks/run.py --backend oracle
```

## License

Apache-2.0. Copyright 2026 Darian Garcia.
