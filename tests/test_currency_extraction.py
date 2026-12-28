"""Regression cases for explicitly denominated unit prices in datasheet text."""

import pytest

from src.extraction.extractor import _extract_with_regex


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Unit Price: USD 1,234.56", 1234.56),
        ("Price: US$120", 120.0),
        ("Price: 125.50 USD", 125.5),
        ("  unit price: usd 0", 0.0),
        ("Unit Price USD 50", 50.0),
        ("Price: USD 100\r\nMass: 1 kg", 100.0),
        ("Price: USD 100\nPrice: 100 USD", 100.0),
        ("Price: USD 100\nPrice: EUR 80", 100.0),
        ("Price: EUR 100", None),
        ("Price: 100 EUR", None),
        ("Price: 100", None),
        ("Price: $100", None),
        ("Price: CAD 100", None),
        ("Price: 100 CAD", None),
        ("Total Price: USD 100", None),
        ("Price: USD 1.234,56", None),
        ("Price: USD 12,34", None),
        ("Price: USD 100-200", None),
        ("Price: USD 100 per lot", None),
        ("Price: USD 100 EUR", None),
        ("Price: USD -100", None),
        ("Price: USD\n100", None),
        ("Price: USD 100\nPrice: USD 150", None),
        ("Power: 5 W\nPrice: 100 EUR", None),
    ],
)
def test_unit_price_requires_unambiguous_usd(text, expected):
    assert _extract_with_regex(text)["unit_price_usd"] == expected


def test_price_rejection_does_not_remove_other_extracted_fields():
    record = _extract_with_regex("Product Name: Example\nPower: 5 W\nPrice: 100 EUR")
    assert record["product_name"] == "Example"
    assert record["power_w"] == 5.0
    assert record["unit_price_usd"] is None
