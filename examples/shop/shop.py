"""The scraper a developer wrote for the Kettle & Leaf shop, before the redesign.

`parse_products` reads the v1 catalog table. It knows nothing about the v2
card layout, which is exactly the situation parsemend is for.
"""

from __future__ import annotations

from urllib.parse import urljoin

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from parsemend import in_range, min_records, not_blank, unique

BASE = "https://kettleandleaf.example"


class Product(BaseModel):
    """A tea for sale on the Kettle & Leaf shop page."""

    sku: str = Field(description="Shop SKU, e.g. KL-001")
    name: str
    url: str = Field(description="Absolute URL of the product page")
    price: float = Field(description="Price in US dollars")
    in_stock: bool


VALIDATORS = [
    min_records(5),
    unique("sku"),
    not_blank("name", "url"),
    in_range("price", 1, 500),
]


def parse_products(raw: str) -> list[Product]:
    """Hand-written parser for the v1 layout (one table row per tea)."""
    soup = BeautifulSoup(raw, "html.parser")
    products = []
    for row in soup.select("table#catalog tr.product-row"):
        link = row.select_one("td.title a")
        products.append(
            Product(
                sku=row.select_one("td.sku").get_text(strip=True),
                name=link.get_text(strip=True),
                url=urljoin(BASE, link["href"]),
                price=float(row.select_one("td.price").get_text(strip=True).lstrip("$")),
                in_stock=row.select_one("td.stock").get_text(strip=True) == "In stock",
            )
        )
    return products
