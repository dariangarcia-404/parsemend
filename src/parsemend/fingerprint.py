"""Structural fingerprints: has this *layout* already been tried?

Heal control remembers the fingerprint of every input a heal failed on, and
does not heal the same layout again (see :mod:`parsemend.control`). The
fingerprint must therefore change when the structure changes and stay the
same when only the data changes: new prices, more or fewer products, another
day's headlines.

:func:`structural_fingerprint` slims the input first (as for the prompts) and
then hashes its shape only:

* **HTML**: tag names, attribute *names*, and class names with digits
  normalized. Text and attribute values (``href``, ``data-sku="..."``) are
  ignored. Each element's children are reduced to the sorted set of distinct
  child shapes, so 8 and 80 product cards look the same, whichever card
  variant comes first. JSON data islands are
  fingerprinted as JSON.
* **JSON**: object keys and value types; arrays reduce to the set of
  distinct element shapes. Integers and floats are both "number".
* **Text**: each line with runs of letters and digits replaced by a
  placeholder, as a set.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from bs4 import BeautifulSoup
from bs4.element import Tag

from .slim import JSON_SCRIPT_TYPES, looks_like_html, looks_like_json, slim

MAX_DEPTH = 200
"""Deeper elements contribute only their tag name (guards the recursion)."""


def structural_fingerprint(inputs: str | Sequence[str]) -> str:
    """A short hex digest of the inputs' structure, independent of order."""
    items = [inputs] if isinstance(inputs, str) else list(inputs)
    shapes = sorted({_shape(raw) for raw in items})
    return _digest("\n".join(shapes), 32)


def _shape(raw: str) -> str:
    if looks_like_json(raw):
        try:
            return "json:" + _json_shape(json.loads(raw))
        except ValueError:
            pass
    if looks_like_html(raw):
        soup = BeautifulSoup(slim(raw), "html.parser")
        children = _unique(_html_shape(c, 1) for c in soup.children if isinstance(c, Tag))
        return "html:" + _digest("|".join(children))
    return "text:" + _text_shape(raw)


def _html_shape(tag: Tag, depth: int) -> str:
    name = tag.name.lower()
    if depth > MAX_DEPTH:
        return name
    attrs = sorted(str(a).lower() for a in tag.attrs if a != "class")
    raw_classes: Any = tag.get("class") or []
    classes = raw_classes.split() if isinstance(raw_classes, str) else list(raw_classes)
    class_part = ".".join(sorted({re.sub(r"\d+", "0", str(c)) for c in classes}))
    if name == "script" and str(tag.get("type", "")).lower() in JSON_SCRIPT_TYPES:
        try:
            inner = "json:" + _json_shape(json.loads(tag.get_text()))
        except ValueError:
            inner = "json:invalid"
    else:
        inner = "|".join(
            _unique(_html_shape(c, depth + 1) for c in tag.children if isinstance(c, Tag))
        )
    return _digest(f"{name}[{','.join(attrs)}].{class_part}({inner})")


def _json_shape(value: Any, depth: int = 0) -> str:
    if depth > MAX_DEPTH:
        return "deep"
    if isinstance(value, dict):
        fields = sorted(f"{json.dumps(k)}:{_json_shape(v, depth + 1)}" for k, v in value.items())
        return _digest("{" + ",".join(fields) + "}") if fields else "{}"
    if isinstance(value, list):
        return _digest("[" + "|".join(sorted({_json_shape(v, depth + 1) for v in value})) + "]")
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if value is None:
        return "null"
    return "str"


def _text_shape(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"\d+", "0", line.strip())
        line = re.sub(r"[^\W\d_]+", "a", line)
        line = re.sub(r"\s+", " ", line)
        if line:
            lines.append(line)
    return _digest("\n".join(sorted(set(lines))))


def _unique(items: Any) -> list[str]:
    # A sorted set: neither the number of repeats nor which item happens to
    # come first (a "sold out" card at the top today) changes the shape.
    return sorted(set(items))


def _digest(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
