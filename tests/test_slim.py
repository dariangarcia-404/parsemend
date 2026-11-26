from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from parsemend.slim import chunk_text, estimate_tokens, slim, slim_html, slim_json

PAGE = """<!doctype html>
<html><head>
  <title>Shop</title>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width">
  <meta itemprop="currency" content="USD">
  <link rel="stylesheet" href="/s.css">
  <style>.card { color: red }</style>
  <script src="/app.js"></script>
  <script>window.track = function () {};</script>
  <script type="application/ld+json">{"@type": "Product", "offers": [1, 2, 3]}</script>
  <script id="__NEXT_DATA__" type="application/json">{"props": {"items": [{"id": 1}, {"id": 2}]}}</script>
</head>
<body>
  <!-- a comment -->
  <svg><path d="M0 0"/></svg>
  <div class="card" data-sku="A1" style="color:red" onclick="buy()" aria-label="Item one">
     <img src="data:image/png;base64,AAAA" alt="pic">
     <a href="/p/a1"   target="_blank">   Item
        one </a>
  </div>
</body></html>"""


def test_drops_noise() -> None:
    out = slim_html(PAGE)
    for gone in (
        "color: red",
        "window.track",
        "app.js",
        "a comment",
        "<svg",
        "onclick",
        "style=",
        "viewport",
        "s.css",
        "_blank",
    ):
        assert gone not in out, gone


def test_keeps_data() -> None:
    out = slim_html(PAGE)
    for kept in (
        'data-sku="A1"',
        'href="/p/a1"',
        'class="card"',
        'aria-label="Item one"',
        'itemprop="currency"',
        "Item one",
        'alt="pic"',
    ):
        assert kept in out, kept
    assert "data:..." in out
    assert "AAAA" not in out


def test_keeps_json_data_islands_compacted() -> None:
    out = slim_html(PAGE)
    assert '{"@type":"Product","offers":[1,2,3]}' in out
    assert '{"props":{"items":[{"id":1},{"id":2}]}}' in out


def test_collapse_repeats_marks_omitted_elements() -> None:
    rows = "".join(f'<li class="row" data-i="{i}">row {i}</li>' for i in range(40))
    out = slim_html(f"<ul>{rows}</ul>", collapse_repeats=3)
    assert out.count('<li class="row" data-i=') == 3
    assert '37 more <li class="row"> elements omitted' in out


def test_budget_collapses_before_truncating() -> None:
    rows = "".join(
        f'<tr class="r"><td data-x="{i}">{i}</td><td>{"x" * 40}</td></tr>' for i in range(500)
    )
    html = f"<table>{rows}</table>"
    out = slim_html(html, max_tokens=500)
    assert estimate_tokens(out) <= 500
    assert "elements omitted" in out


def test_budget_truncates_as_last_resort() -> None:
    html = "<p>" + "word " * 20_000 + "</p>"
    out = slim_html(html, max_tokens=200)
    assert estimate_tokens(out) <= 200
    assert "truncated" in out


def test_slim_json_shortens_long_arrays() -> None:
    data = {"products": [{"id": i, "name": f"p{i}"} for i in range(100)], "page": 1}
    out = slim_json(json.dumps(data), max_tokens=200)
    assert estimate_tokens(out) <= 200
    parsed = json.loads(out)
    assert parsed["page"] == 1
    assert parsed["products"][-1].endswith("more items")


def test_slim_detects_input_kind() -> None:
    assert slim('{"a": [1, 2]}') == '{"a":[1,2]}'
    assert slim("<div><script>x</script><b>hi</b></div>") == "<div><b>hi</b></div>"
    assert slim("plain   text\n\n\n\nmore") == "plain text\n\nmore"


def test_slim_text_budget() -> None:
    out = slim("abc " * 10_000, max_tokens=100)
    assert estimate_tokens(out) <= 100


def test_pre_whitespace_preserved() -> None:
    out = slim_html("<pre>a   b\n  c</pre><p>a   b</p>")
    assert "a   b\n  c" in out
    assert "<p>a b</p>" in out


def test_chunk_text_splits_at_tag_boundaries() -> None:
    text = "> <".join(f"li data-i={i}" for i in range(1000))
    chunks = chunk_text(text, max_tokens=100)
    assert "".join(chunks) == text
    assert all(len(c) <= 400 for c in chunks)
    assert len(chunks) > 1


@settings(max_examples=60, deadline=None)
@given(st.text(max_size=3000), st.integers(min_value=50, max_value=2000))
def test_slim_never_crashes_and_respects_budget(text: str, budget: int) -> None:
    out = slim(text, max_tokens=budget)
    assert isinstance(out, str)
    assert estimate_tokens(out) <= budget


@settings(max_examples=60, deadline=None)
@given(st.text(min_size=1, max_size=5000), st.integers(min_value=1, max_value=500))
def test_chunks_reassemble(text: str, budget: int) -> None:
    assert "".join(chunk_text(text, budget)) == text


values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=20),
    lambda inner: (
        st.lists(inner, max_size=30) | st.dictionaries(st.text(max_size=5), inner, max_size=5)
    ),
    max_leaves=200,
)


@settings(max_examples=60, deadline=None)
@given(values)
def test_slim_json_output_is_valid_json(value: object) -> None:
    out = slim_json(json.dumps(value), max_tokens=400)
    if "truncated" not in out:
        json.loads(out)


def test_lean_attrs_drop_class_names_but_keep_values() -> None:
    from parsemend import LEAN_KEEP_ATTRS

    out = slim_html(PAGE, keep_attrs=LEAN_KEEP_ATTRS)
    assert 'class="card"' not in out
    assert 'href="/p/a1"' in out
    assert 'data-sku="A1"' in out  # data-* is always kept
    assert len(out) < len(slim_html(PAGE))


def test_microdata_link_values_survive() -> None:
    """Regression: the first live benchmark run lost stock status because
    slimming dropped <link itemprop="availability" href=".../OutOfStock">."""
    html = (
        '<link rel="stylesheet" href="/a.css">'
        '<div itemscope><link itemprop="availability" href="https://schema.org/OutOfStock"></div>'
    )
    out = slim_html(html)
    assert "OutOfStock" in out
    assert "a.css" not in out
