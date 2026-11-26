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
validation) or `stale`. When there is no fresh data, `parse()` raises
`HealError`; `err.last_good` holds the last records that passed validation, so
you can keep serving them. Pass `raise_on_failure=False` to get a `stale`
result instead.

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
* A page that stays broken triggers a heal on every call. There is no
  cooldown between runs.
* Generated parsers can use only the allowed modules (`bs4`, `re`, `json`,
  `datetime`, `decimal`, `html`, `math`, `urllib.parse` and a few more). Add
  e.g. `lxml` with `allowed_imports=`.
* Windows has no OS-level isolation and is not tested.
* A `Mender` is not thread-safe; use one per thread or task.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                 # 200+ tests, offline
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                   # strict
python examples/shop/demo.py
python benchmarks/run.py --backend oracle
```

## License

Apache-2.0. Copyright 2026 Darian Garcia.
