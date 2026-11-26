"""Shrink raw inputs so they fit in a prompt without losing the data.

Pages are mostly noise for an extraction or repair prompt: scripts, styles,
SVG icons, tracking attributes, whitespace. :func:`slim_html` drops that and
keeps what parsers hook into: tag structure, ``class``/``id``, ``href``,
``data-*``, microdata, ARIA labels, and JSON data islands
(``<script type="application/json">``, JSON-LD, ``__NEXT_DATA__``), which are
themselves compacted with :func:`slim_json`.

Budgets are in *approximate* tokens (characters / ``chars_per_token``). When a
page is over budget, long runs of structurally identical siblings (product
cards, table rows) are collapsed to their first few examples plus a comment
saying how many were omitted; as a last resort the text is cut at a tag
boundary. The repair model needs structure, not every row, so this keeps the
prompt small without hiding layout. Extraction instead uses
:func:`chunk_text`, because it needs every row.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, Tag

#: Attributes kept on every element (``data-*`` and ``aria-*`` are kept too).
DEFAULT_KEEP_ATTRS: frozenset[str] = frozenset(
    {
        "id",
        "class",
        "href",
        "src",
        "alt",
        "title",
        "name",
        "value",
        "type",
        "content",
        "datetime",
        "itemprop",
        "itemscope",
        "itemtype",
        "property",
        "role",
        "colspan",
        "rowspan",
        "headers",
        "scope",
        "lang",
        "rel",
        "for",
        "label",
        "selected",
        "checked",
        "disabled",
    }
)

#: A leaner set for *extraction* prompts: drops ``class``, ``id`` and other
#: structural hooks a reader does not need, keeping attributes that carry
#: values. Roughly halves real pages with long utility-class names, but loses
#: meaning that lives only in class names (``product--soldout``).
LEAN_KEEP_ATTRS: frozenset[str] = frozenset(
    {
        "href",
        "src",
        "alt",
        "title",
        "value",
        "content",
        "datetime",
        "itemprop",
        "selected",
        "checked",
    }
)

DROP_TAGS = ("style", "svg", "noscript", "iframe", "canvas", "template", "object", "embed")
JSON_SCRIPT_TYPES = ("application/json", "application/ld+json")
DEFAULT_CHARS_PER_TOKEN = 4.0
MAX_ATTR_CHARS = 200


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Rough token estimate. Good enough for budgeting; not a tokenizer."""
    return int(len(text) / chars_per_token) + 1


def looks_like_json(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "[{":
        return False
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def looks_like_html(text: str) -> bool:
    return re.search(r"<[A-Za-z!][^>]*>", text[:20_000]) is not None


def slim(
    raw: str,
    max_tokens: int | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    keep_attrs: Iterable[str] = DEFAULT_KEEP_ATTRS,
) -> str:
    """Slim any input: JSON, HTML, or plain text, detected automatically."""
    if looks_like_json(raw):
        return slim_json(raw, max_tokens=max_tokens, chars_per_token=chars_per_token)
    if looks_like_html(raw):
        return slim_html(
            raw, max_tokens=max_tokens, keep_attrs=keep_attrs, chars_per_token=chars_per_token
        )
    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return _truncate(text, max_tokens, chars_per_token)


# ---------------------------------------------------------------------- JSON


def slim_json(
    raw: str | Any,
    max_tokens: int | None = None,
    keep_items: int | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> str:
    """Compact JSON; over budget, shorten long arrays to their first items.

    ``raw`` may be a JSON string or an already-parsed value. Shortened arrays
    end with a string marker such as ``"... 46 more items"``.
    """
    data = json.loads(raw) if isinstance(raw, str) else raw
    text = _dump(data)
    if keep_items is not None:
        return _dump(_shorten(data, keep_items))
    if max_tokens is None or estimate_tokens(text, chars_per_token) <= max_tokens:
        return text
    for keep in (20, 10, 5, 3, 2, 1):
        text = _dump(_shorten(data, keep))
        if estimate_tokens(text, chars_per_token) <= max_tokens:
            return text
    return _truncate(text, max_tokens, chars_per_token)


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _shorten(value: Any, keep: int) -> Any:
    if isinstance(value, list):
        head = [_shorten(v, keep) for v in value[:keep]]
        if len(value) > keep:
            head.append(f"... {len(value) - keep} more items")
        return head
    if isinstance(value, dict):
        return {k: _shorten(v, keep) for k, v in value.items()}
    if isinstance(value, str) and len(value) > 500:
        return value[:500] + f"... ({len(value) - 500} more chars)"
    return value


# ---------------------------------------------------------------------- HTML


def slim_html(
    html: str,
    max_tokens: int | None = None,
    keep_attrs: Iterable[str] = DEFAULT_KEEP_ATTRS,
    collapse_repeats: int | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> str:
    """Strip an HTML page down to the structure and data a parser needs.

    Args:
        html: the raw page.
        max_tokens: approximate budget. Over budget, repeated siblings are
            collapsed (keeping 10, then 5, 3, 2), then the text is cut.
        keep_attrs: attribute names to keep, in addition to ``data-*`` and
            ``aria-*``.
        collapse_repeats: force collapsing runs of similar siblings to this
            many examples, regardless of budget.
    """
    keep = frozenset(a.lower() for a in keep_attrs)
    soup = BeautifulSoup(html, "html.parser")
    _clean(soup, keep, chars_per_token)
    if collapse_repeats is not None:
        _collapse(soup, collapse_repeats)
    text = _render(soup)
    if max_tokens is None or estimate_tokens(text, chars_per_token) <= max_tokens:
        return text
    for keep_n in (10, 5, 3, 2):
        _collapse(soup, keep_n)
        text = _render(soup)
        if estimate_tokens(text, chars_per_token) <= max_tokens:
            return text
    return _truncate(text, max_tokens, chars_per_token)


def _clean(soup: BeautifulSoup, keep: frozenset[str], chars_per_token: float) -> None:
    for node in soup.find_all(string=lambda s: isinstance(s, Comment)):
        node.extract()
    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    # <meta>/<link> usually are page plumbing, but with itemprop/property they
    # carry data (schema.org availability is often only in a <link href>).
    for tag in soup.find_all(["meta", "link"]):
        if not (tag.get("itemprop") or tag.get("property")):
            tag.decompose()
    for script in soup.find_all("script"):
        kind = str(script.get("type") or "").lower()
        is_data = kind in JSON_SCRIPT_TYPES or script.get("id") == "__NEXT_DATA__"
        if not is_data:
            script.decompose()
            continue
        body = script.string or ""
        try:
            script.string = slim_json(body, keep_items=50)
        except ValueError:
            script.string = body[:2000]
    for tag in soup.find_all(True):
        attrs: dict[str, Any] = {}
        for key, value in tag.attrs.items():
            k = key.lower()
            if not (k in keep or k.startswith(("data-", "aria-"))):
                continue
            if isinstance(value, list):
                value = " ".join(value)
            value = str(value)
            if value.startswith("data:"):
                value = "data:..."
            elif len(value) > MAX_ATTR_CHARS:
                value = value[:MAX_ATTR_CHARS] + "..."
            attrs[key] = value
        tag.attrs = attrs
    # Collapse whitespace inside text nodes (but not inside <pre>).
    for node in soup.find_all(string=True):
        if (
            isinstance(node, NavigableString)
            and not isinstance(node, Comment)
            and node.parent is not None
            and node.parent.name != "script"
            and node.find_parent("pre") is None
        ):
            collapsed = re.sub(r"\s+", " ", str(node))
            if collapsed != str(node):
                node.replace_with(collapsed)


def _signature(tag: Tag) -> tuple[str, str]:
    classes = tag.get("class") or ""
    if isinstance(classes, list):
        classes = " ".join(classes)
    return tag.name, classes


def _collapse(soup: BeautifulSoup, keep: int) -> None:
    """Keep the first ``keep`` of each run of same-tag, same-class siblings."""
    for parent in list(soup.find_all(True)):
        children = [c for c in parent.children if isinstance(c, Tag)]
        if len(children) <= keep:
            continue
        runs: list[list[Tag]] = []
        for child in children:
            if runs and _signature(runs[-1][0]) == _signature(child):
                runs[-1].append(child)
            else:
                runs.append([child])
        for run in runs:
            if len(run) <= keep:
                continue
            extra = run[keep:]
            name, cls = _signature(run[0])
            label = f'<{name} class="{cls}">' if cls else f"<{name}>"
            extra[0].insert_before(Comment(f" {len(extra)} more {label} elements omitted "))
            for tag in extra:
                tag.decompose()


def _render(soup: BeautifulSoup) -> str:
    # Text nodes were already collapsed (outside <pre>) by _clean.
    return str(soup).strip()


def _truncate(text: str, max_tokens: int | None, chars_per_token: float) -> str:
    if max_tokens is None:
        return text
    limit = max(0, int(max_tokens * chars_per_token) - 60)
    if len(text) <= limit:
        return text
    cut = text.rfind(">", 0, limit)
    cut = cut + 1 if cut > limit // 2 else limit
    return text[:cut] + f"\n[... truncated {len(text) - cut} chars to fit the token budget]"


def chunk_text(
    text: str,
    max_tokens: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> list[str]:
    """Split text into pieces under ``max_tokens``, preferring tag boundaries."""
    limit = max(1, int(max_tokens * chars_per_token))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            boundary = text.rfind(">", start, end - 1)
            if boundary == -1:
                boundary = text.rfind("\n", start, end - 1)
            if boundary > start + limit // 2:
                end = boundary + 1
        chunks.append(text[start:end])
        start = end
    return chunks or [""]
