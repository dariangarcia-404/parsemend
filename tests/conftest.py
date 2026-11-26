from __future__ import annotations

from typing import Any

import pytest
from bs4 import BeautifulSoup
from pydantic import BaseModel

from parsemend import FileStore, MemoryStore


class Product(BaseModel):
    """A product in a small test shop."""

    sku: str
    name: str
    price: float


ITEMS = [(f"S{i:03d}", f"Item {i}", round(i * 1.25 + 3, 2)) for i in range(1, 9)]


def page_v1(items: list[tuple[str, str, float]] = ITEMS) -> str:
    rows = "".join(
        f'<li class="product" data-sku="{s}"><b class="name">{n}</b>'
        f'<span class="price">${p:.2f}</span></li>'
        for s, n, p in items
    )
    return f"<html><head><script>var x = 1;</script></head><body><ul>{rows}</ul></body></html>"


def page_v2(items: list[tuple[str, str, float]] = ITEMS) -> str:
    cards = "".join(
        f'<article class="card" data-id="{s}"><h3>{n}</h3><p class="cost">USD {p:.2f}</p></article>'
        for s, n, p in items
    )
    return f"<html><body><main>{cards}</main></body></html>"


def hand_parser(raw: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(raw, "html.parser")
    return [
        {
            "sku": li["data-sku"],
            "name": li.select_one(".name").get_text(strip=True),
            "price": float(li.select_one(".price").get_text(strip=True).lstrip("$")),
        }
        for li in soup.select("li.product")
    ]


def expected(items: list[tuple[str, str, float]] = ITEMS) -> list[dict[str, Any]]:
    return [{"sku": s, "name": n, "price": p} for s, n, p in items]


GOOD_V2 = """
from bs4 import BeautifulSoup


def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for card in soup.select("article.card"):
        price = card.select_one(".cost").get_text(strip=True).replace("USD", "").strip()
        out.append({"sku": card["data-id"], "name": card.h3.get_text(strip=True), "price": float(price)})
    return out
"""


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def file_store(tmp_path: Any) -> FileStore:
    return FileStore(tmp_path / "store")
