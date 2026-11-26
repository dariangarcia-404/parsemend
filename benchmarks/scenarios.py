"""Synthetic layout drifts for the heal benchmark.

Every scenario starts from the same v1 page (a product table) and the same
hand-written v1 parser. Each scenario renders the catalog in a new way that
breaks that parser. The benchmark heals on one catalog and then checks the
accepted parser on a *held-out* catalog rendered the same way, so a parser
that memorised the first page does not count as a heal.

Each scenario also carries an ``oracle``: a correct parser for its layout,
written by hand. The ``oracle`` fake backend returns it, which tests the
harness and the gates; it says nothing about how well a model does.
"""

from __future__ import annotations

import html
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from pydantic import BaseModel

BASE = "https://shop.example"


class Product(BaseModel):
    """A product listed on a shop's catalog page."""

    sku: str
    name: str
    url: str
    price: float
    in_stock: bool


ADJ = ["Smoky", "Bright", "Velvet", "Wild", "Golden", "Misty", "Royal", "Crisp", "Silver", "Amber"]
NOUN = ["Kettle", "Teapot", "Mug", "Whisk", "Tin", "Strainer", "Tray", "Cup", "Scoop", "Caddy"]


def catalog(seed: int, n: int = 24) -> list[dict[str, Any]]:
    rnd = random.Random(seed)
    items = []
    used: set[str] = set()
    while len(items) < n:
        name = f"{rnd.choice(ADJ)} {rnd.choice(NOUN)}"
        if name in used:
            continue
        used.add(name)
        sku = f"SKU-{rnd.randint(10000, 99999)}"
        price = round(rnd.choice([rnd.uniform(4, 60), rnd.uniform(60, 1500)]), 2)
        items.append(
            {
                "sku": sku,
                "name": name,
                "url": f"{BASE}/p/{sku.lower()}",
                "price": price,
                "in_stock": rnd.random() > 0.25,
            }
        )
    return items


def path(item: dict[str, Any]) -> str:
    return item["url"].removeprefix(BASE)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


PAGE = """<!doctype html><html><head><title>Shop</title>
<link rel="stylesheet" href="/a.css"><script src="/app.js"></script>
<script>window.analytics = {{q: []}};</script></head>
<body><header><nav><a href="/">Home</a> <a href="/cart">Cart</a></nav></header>
<main>{body}</main><footer>Prices in USD</footer></body></html>"""


# --------------------------------------------------------------------- v1


def render_v1(items: list[dict[str, Any]]) -> list[str]:
    rows = "".join(
        f'<tr class="product"><td class="sku">{i["sku"]}</td>'
        f'<td class="name"><a href="{path(i)}">{esc(i["name"])}</a></td>'
        f'<td class="price">${i["price"]:,.2f}</td>'
        f'<td class="stock">{"In stock" if i["in_stock"] else "Out of stock"}</td></tr>'
        for i in items
    )
    body = (
        '<table class="catalog"><tr><th>SKU</th><th>Product</th><th>Price</th><th>Stock</th></tr>'
        f"{rows}</table>"
    )
    return [PAGE.format(body=body)]


def parse_v1(raw: str) -> list[dict[str, Any]]:
    """The hand-written parser every scenario breaks."""
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for tr in soup.select("table.catalog tr.product"):
        a = tr.select_one("td.name a")
        out.append(
            {
                "sku": tr.select_one("td.sku").get_text(strip=True),
                "name": a.get_text(strip=True),
                "url": urljoin(BASE, a["href"]),
                "price": float(
                    tr.select_one("td.price").get_text(strip=True).lstrip("$").replace(",", "")
                ),
                "in_stock": tr.select_one("td.stock").get_text(strip=True) == "In stock",
            }
        )
    return out


# --------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Scenario:
    name: str
    drift: str
    render: Callable[[list[dict[str, Any]]], list[str]]
    oracle: str


def renamed_classes(items: list[dict[str, Any]]) -> list[str]:
    rows = "".join(
        f'<tr class="catalog-item"><td class="item-code">{i["sku"]}</td>'
        f'<td class="item-title"><a href="{path(i)}">{esc(i["name"])}</a></td>'
        f'<td class="item-cost">${i["price"]:,.2f}</td>'
        f'<td class="item-availability">{"In stock" if i["in_stock"] else "Out of stock"}</td></tr>'
        for i in items
    )
    return [PAGE.format(body=f'<table class="product-list">{rows}</table>')]


ORACLE_RENAMED = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for tr in soup.select("table.product-list tr.catalog-item"):
        a = tr.select_one("td.item-title a")
        out.append({
            "sku": tr.select_one("td.item-code").get_text(strip=True),
            "name": a.get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": float(tr.select_one("td.item-cost").get_text(strip=True).lstrip("$").replace(",", "")),
            "in_stock": tr.select_one("td.item-availability").get_text(strip=True) == "In stock",
        })
    return out
"""


def table_to_cards(items: list[dict[str, Any]]) -> list[str]:
    cards = "".join(
        f'<div class="card"><a class="card-link" href="{path(i)}"><h3>{esc(i["name"])}</h3></a>'
        f'<p class="meta">Item #{i["sku"]}</p><p class="amount">${i["price"]:,.2f}</p>'
        f"{'<span class=badge>Sold out</span>' if not i['in_stock'] else ''}</div>"
        for i in items
    )
    return [PAGE.format(body=f'<section class="grid">{cards}</section>')]


ORACLE_CARDS = """
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for card in soup.select("section.grid div.card"):
        a = card.select_one("a.card-link")
        sku = re.search(r"#\\s*(\\S+)", card.select_one(".meta").get_text()).group(1)
        out.append({
            "sku": sku,
            "name": a.get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": float(card.select_one(".amount").get_text(strip=True).lstrip("$").replace(",", "")),
            "in_stock": card.select_one(".badge") is None,
        })
    return out
"""


def attribute_moves(items: list[dict[str, Any]]) -> list[str]:
    rows = "".join(
        f'<li class="product" data-sku="{i["sku"]}" data-price="{i["price"]:.2f}" '
        f'data-available="{"true" if i["in_stock"] else "false"}" data-href="{path(i)}">'
        f'<span class="label">{esc(i["name"])}</span>'
        f'<span class="display-price">from ${round(i["price"]):,}</span></li>'
        for i in items
    )
    return [PAGE.format(body=f'<ul class="products">{rows}</ul>')]


ORACLE_ATTRS = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    return [
        {
            "sku": li["data-sku"],
            "name": li.select_one(".label").get_text(strip=True),
            "url": urljoin("https://shop.example", li["data-href"]),
            "price": float(li["data-price"]),
            "in_stock": li["data-available"] == "true",
        }
        for li in soup.select("ul.products li.product[data-sku]")
    ]
"""


def json_in_script(items: list[dict[str, Any]]) -> list[str]:
    data = {
        "props": {
            "pageProps": {
                "products": [
                    {
                        "id": i["sku"],
                        "title": i["name"],
                        "slug": path(i),
                        "pricing": {"amount": i["price"], "currency": "USD"},
                        "inventory": {"available": i["in_stock"]},
                    }
                    for i in items
                ]
            }
        }
    }
    body = (
        '<div id="__next"><div class="grid" data-loading="true"></div></div>'
        f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(data)}</script>'
    )
    return [PAGE.format(body=body)]


ORACLE_NEXT = """
import json
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    node = soup.find("script", id="__NEXT_DATA__")
    if node is None or not node.string:
        return []
    products = json.loads(node.string)["props"]["pageProps"]["products"]
    return [
        {
            "sku": p["id"],
            "name": p["title"],
            "url": urljoin("https://shop.example", p["slug"]),
            "price": float(p["pricing"]["amount"]),
            "in_stock": bool(p["inventory"]["available"]),
        }
        for p in products
    ]
"""


def json_api(items: list[dict[str, Any]]) -> list[str]:
    data = {
        "data": {
            "items": [
                {
                    "productCode": i["sku"],
                    "displayName": i["name"],
                    "links": {"self": i["url"]},
                    "priceCents": round(i["price"] * 100),
                    "stockLevel": 7 if i["in_stock"] else 0,
                }
                for i in items
            ]
        },
        "meta": {"currency": "USD", "count": len(items)},
    }
    return [json.dumps(data, indent=1)]


ORACLE_API = """
import json

def parse(raw):
    if not raw.strip():
        return []
    items = json.loads(raw).get("data", {}).get("items", [])
    return [
        {
            "sku": it["productCode"],
            "name": it["displayName"],
            "url": it["links"]["self"],
            "price": it["priceCents"] / 100,
            "in_stock": it["stockLevel"] > 0,
        }
        for it in items
    ]
"""


def pagination(items: list[dict[str, Any]]) -> list[str]:
    pages = [items[k : k + 10] for k in range(0, len(items), 10)]
    out = []
    for n, chunk in enumerate(pages, 1):
        rows = "".join(
            f'<li class="result"><a href="{path(i)}" class="result__title">{esc(i["name"])}</a>'
            f'<span class="result__sku">{i["sku"]}</span>'
            f'<span class="result__price">USD {i["price"]:.2f}</span>'
            f'<span class="result__stock">{"available" if i["in_stock"] else "unavailable"}</span></li>'
            for i in chunk
        )
        nav = (
            f'<nav class="pager">Page {n} of {len(pages)}'
            + (f' <a rel="next" href="?page={n + 1}">Next</a>' if n < len(pages) else "")
            + "</nav>"
        )
        out.append(PAGE.format(body=f'<ol class="results">{rows}</ol>{nav}'))
    return out


ORACLE_PAGES = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for li in soup.select("ol.results li.result"):
        a = li.select_one("a.result__title")
        out.append({
            "sku": li.select_one(".result__sku").get_text(strip=True),
            "name": a.get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": float(li.select_one(".result__price").get_text(strip=True).replace("USD", "")),
            "in_stock": li.select_one(".result__stock").get_text(strip=True) == "available",
        })
    return out
"""


def reordered_columns(items: list[dict[str, Any]]) -> list[str]:
    rows = "".join(
        f"<tr><td>{'yes' if i['in_stock'] else 'no'}</td><td>${i['price']:,.2f}</td>"
        f'<td><a href="{path(i)}">{esc(i["name"])}</a></td><td>{i["sku"]}</td></tr>'
        for i in items
    )
    head = "<tr><th>Available</th><th>Price</th><th>Product name</th><th>Item no.</th></tr>"
    return [PAGE.format(body=f"<table>{head}{rows}</table>")]


ORACLE_COLUMNS = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    table = soup.find("table")
    if table is None:
        return []
    rows = table.find_all("tr")
    headers = [th.get_text(strip=True).lower() for th in rows[0].find_all("th")]
    col = {h: n for n, h in enumerate(headers)}
    out = []
    for tr in rows[1:]:
        cells = tr.find_all("td")
        if len(cells) != len(headers):
            continue
        a = cells[col["product name"]].find("a")
        out.append({
            "sku": cells[col["item no."]].get_text(strip=True),
            "name": a.get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": float(cells[col["price"]].get_text(strip=True).lstrip("$").replace(",", "")),
            "in_stock": cells[col["available"]].get_text(strip=True) == "yes",
        })
    return out
"""


def microdata(items: list[dict[str, Any]]) -> list[str]:
    cards = "".join(
        f'<div itemscope itemtype="https://schema.org/Product">'
        f'<meta itemprop="sku" content="{i["sku"]}">'
        f'<a itemprop="url" href="{i["url"]}"><span itemprop="name">{esc(i["name"])}</span></a>'
        f'<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        f"<span>{i['price']:,.2f} dollars</span>"
        f'<meta itemprop="price" content="{i["price"]:.2f}"><meta itemprop="priceCurrency" content="USD">'
        f'<link itemprop="availability" href="https://schema.org/{"InStock" if i["in_stock"] else "OutOfStock"}">'
        f"</div></div>"
        for i in items
    )
    return [PAGE.format(body=f'<div class="listing">{cards}</div>')]


ORACLE_MICRODATA = """
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for item in soup.select('[itemtype="https://schema.org/Product"]'):
        offer = item.select_one('[itemprop="offers"]')
        out.append({
            "sku": item.select_one('meta[itemprop="sku"]')["content"],
            "name": item.select_one('[itemprop="name"]').get_text(strip=True),
            "url": item.select_one('a[itemprop="url"]')["href"],
            "price": float(offer.select_one('meta[itemprop="price"]')["content"]),
            "in_stock": offer.select_one('link[itemprop="availability"]')["href"].endswith("/InStock"),
        })
    return out
"""


def price_format(items: list[dict[str, Any]]) -> list[str]:
    def eu(p: float) -> str:
        whole, cents = f"{p:,.2f}".split(".")
        return f"{whole.replace(',', '.')},{cents} $"

    rows = "".join(
        f'<tr class="product"><td class="sku">{i["sku"]}</td>'
        f'<td class="name"><a href="{path(i)}">{esc(i["name"])}</a></td>'
        f'<td class="price">{eu(i["price"])}</td>'
        f'<td class="stock"><i class="icon {"icon-check" if i["in_stock"] else "icon-cross"}"></i></td></tr>'
        for i in items
    )
    return [PAGE.format(body=f'<table class="catalog">{rows}</table>')]


ORACLE_PRICE = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def to_float(text):
    text = text.replace("$", "").strip().replace(".", "").replace(",", ".")
    return float(text)

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for tr in soup.select("table.catalog tr.product"):
        a = tr.select_one("td.name a")
        out.append({
            "sku": tr.select_one("td.sku").get_text(strip=True),
            "name": a.get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": to_float(tr.select_one("td.price").get_text()),
            "in_stock": tr.select_one("td.stock i.icon-check") is not None,
        })
    return out
"""


def wrappers_and_ads(items: list[dict[str, Any]]) -> list[str]:
    parts = []
    for n, i in enumerate(items):
        parts.append(
            f'<div class="slot"><div class="slot-inner"><div class="tile" data-sku="{i["sku"]}">'
            f'<a href="{path(i)}"><div class="t"><div class="t-name">{esc(i["name"])}</div></div></a>'
            f'<div class="t-price"><b>${i["price"]:,.2f}</b></div>'
            f'<div class="t-stock">{"" if i["in_stock"] else "Back soon"}</div></div></div></div>'
        )
        if n % 5 == 2:  # sponsored tiles look like products but are not in the catalog
            parts.append(
                '<div class="slot"><div class="slot-inner"><div class="tile tile--sponsored" data-ad="1">'
                '<a href="https://ads.example/click"><div class="t"><div class="t-name">Sponsored: Super Tea Club</div></div></a>'
                '<div class="t-price"><b>$9.99</b></div></div></div></div>'
            )
    return [PAGE.format(body=f'<div class="wall">{"".join(parts)}</div>')]


ORACLE_ADS = """
from urllib.parse import urljoin
from bs4 import BeautifulSoup

def parse(raw):
    soup = BeautifulSoup(raw, "html.parser")
    out = []
    for tile in soup.select("div.tile[data-sku]"):
        a = tile.find("a")
        out.append({
            "sku": tile["data-sku"],
            "name": tile.select_one(".t-name").get_text(strip=True),
            "url": urljoin("https://shop.example", a["href"]),
            "price": float(tile.select_one(".t-price").get_text(strip=True).lstrip("$").replace(",", "")),
            "in_stock": tile.select_one(".t-stock").get_text(strip=True) == "",
        })
    return out
"""


SCENARIOS: list[Scenario] = [
    Scenario("renamed_classes", "every class name changed", renamed_classes, ORACLE_RENAMED),
    Scenario(
        "table_to_cards",
        "table rows became cards; SKU moved into text",
        table_to_cards,
        ORACLE_CARDS,
    ),
    Scenario(
        "attribute_moves",
        "values moved into data-* attributes; visible price rounded",
        attribute_moves,
        ORACLE_ATTRS,
    ),
    Scenario(
        "json_in_script",
        "server HTML is empty; data in __NEXT_DATA__ JSON",
        json_in_script,
        ORACLE_NEXT,
    ),
    Scenario(
        "json_api",
        "HTML replaced by a JSON API; price in cents, renamed keys",
        json_api,
        ORACLE_API,
    ),
    Scenario(
        "pagination", "results split over 3 pages with a new list layout", pagination, ORACLE_PAGES
    ),
    Scenario(
        "reordered_columns",
        "classes removed, columns reordered; only headers identify them",
        reordered_columns,
        ORACLE_COLUMNS,
    ),
    Scenario(
        "microdata",
        "schema.org microdata; price only in a meta attribute",
        microdata,
        ORACLE_MICRODATA,
    ),
    Scenario(
        "price_format", "European number format; stock shown as an icon", price_format, ORACLE_PRICE
    ),
    Scenario(
        "wrappers_and_ads",
        "nested wrappers and look-alike sponsored tiles to exclude",
        wrappers_and_ads,
        ORACLE_ADS,
    ),
]

TRAIN_SEED = 1
HELDOUT_SEED = 2
