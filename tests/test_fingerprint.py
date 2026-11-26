"""Structural fingerprints: same layout, same fingerprint; new layout, new one."""

from __future__ import annotations

import json

from parsemend.fingerprint import structural_fingerprint as fp

from .conftest import ITEMS, page_v1, page_v2


def test_data_changes_do_not_change_the_fingerprint() -> None:
    other = [(f"X{i}", f"Other {i}", i * 9.99) for i in range(1, 40)]
    assert fp(page_v1()) == fp(page_v1(ITEMS[:3])) == fp(page_v1(other))
    assert fp(page_v2()) == fp(page_v2(other))


def test_layout_changes_change_the_fingerprint() -> None:
    assert fp(page_v1()) != fp(page_v2())
    renamed = page_v2().replace('class="cost"', 'class="price-tag"')
    assert fp(renamed) != fp(page_v2())
    moved = page_v2().replace("data-id=", "data-sku=")
    assert fp(moved) != fp(page_v2())


def test_ignores_noise_that_slimming_drops() -> None:
    noisy = page_v2().replace(
        "<main>", "<main><style>.x{}</style><!-- build 1234 --><svg><path d='M0'/></svg>"
    )
    assert fp(noisy) == fp(page_v2())


def test_card_variants_in_any_order() -> None:
    plain = '<article class="card"><h3>A</h3></article>'
    badge = '<article class="card"><h3>B</h3><em class="sold-out">x</em></article>'
    first = f"<main>{badge}{plain}{plain}</main>"
    later = f"<main>{plain}{plain}{plain}{badge}</main>"
    assert fp(first) == fp(later)
    assert fp(first) != fp(f"<main>{plain}</main>")


def test_digits_in_class_names_are_normalized() -> None:
    assert fp('<div class="col-3 item-17"><p>x</p></div>') == fp(
        '<div class="col-4 item-2"><p>y</p></div>'
    )


def test_json_shape() -> None:
    a = json.dumps({"items": [{"sku": "A", "price": 1}, {"sku": "B", "price": 2.5}]})
    b = json.dumps({"items": [{"price": 9.75, "sku": "Z"}]})
    c = json.dumps({"products": [{"sku": "A", "price": 1}]})
    d = json.dumps({"items": [{"sku": "A", "price": "1.00"}]})
    assert fp(a) == fp(b)
    assert len({fp(a), fp(c), fp(d)}) == 3


def test_json_islands_in_html_are_shaped_as_json() -> None:
    def page(data: object) -> str:
        return (
            f'<html><body><script type="application/json">{json.dumps(data)}</script></body></html>'
        )

    assert fp(page({"items": [{"sku": "A"}]})) == fp(page({"items": [{"sku": "B"}, {"sku": "C"}]}))
    assert fp(page({"items": [{"sku": "A"}]})) != fp(page({"rows": [{"sku": "A"}]}))


def test_text_shape() -> None:
    assert fp("Price: 12.50 EUR\nStock: 3") == fp("Price: 7.99 USD\nStock: 120")
    assert fp("Price: 12.50 EUR") != fp("12.50 | EUR")


def test_multiple_inputs_are_a_set() -> None:
    assert fp([page_v2(ITEMS[:4]), page_v2(ITEMS[4:])]) == fp(page_v2())
    assert fp([page_v1(), page_v2()]) == fp([page_v2(), page_v1()])
    assert fp([page_v1(), page_v2()]) not in {fp(page_v1()), fp(page_v2())}


def test_deep_nesting_does_not_recurse_forever() -> None:
    deep = "<div>" * 3000 + "x" + "</div>" * 3000
    assert len(fp(deep)) == 32
