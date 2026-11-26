# Example: a shop redesign

Kettle & Leaf is a fake tea shop. Its old page (`site/v1.html`) lists teas in a
table, and `shop.py` has a hand-written parser for it. The redesigned page
(`site/v2.html`) uses product cards, moves the SKU into a `data-product-id`
attribute, and splits each price into whole dollars and a separate cents
element. The hand parser finds nothing on it.

`demo.py` runs the whole flow:

1. v1 parses fine with the hand parser.
2. v2 returns 0 records, so validation fails.
3. parsemend heals: the extraction step reads 12 records off the page, the
   first repair candidate is rejected by the agreement gate (it drops the
   cents), the reason is sent back, and the second candidate is accepted.
4. The accepted parser is stored as `v0001.py` with its provenance.
5. The next run uses the stored parser and makes no LLM calls.

## Run it offline

```bash
python examples/shop/demo.py          # add -v to see parsemend's log
```

This replays `scripted_responses.json`. **Those responses were written by hand
for this demo. They are not output from Claude or any other model.** They have
the same shape as real replies, so the demo exercises the real code path:
prompts, gates, sandbox and store. The wrong first candidate is deliberate.

## Run it live

```bash
pip install 'parsemend[anthropic]'
export ANTHROPIC_API_KEY=sk-ant-...
python examples/shop/demo.py --live -v
```

Live mode calls `claude-haiku-5-5` for extraction and `claude-opus-5-5` for
repair, and saves every response to `recorded_live.json`. You can replay that
file later with `ReplayLLM`. What a live model writes, and how many attempts it
needs, will differ from the scripted run.

Pass `--store DIR` to keep the parser store between runs and inspect the
`v0001.py` / `v0001.json` files.
