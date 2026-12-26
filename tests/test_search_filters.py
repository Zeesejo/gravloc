"""Offline regression tests for numeric constraint handling in catalog search."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.search import searcher


class FixtureModel:
    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings
        return np.array([[1.0, 0.0]], dtype=np.float32)


class FixtureIndex:
    def __init__(self, count):
        self.ntotal = count

    def search(self, vector, count):
        assert count == self.ntotal
        return (
            np.linspace(1.0, 0.1, count, dtype=np.float32)[None, :],
            np.arange(count, dtype=np.int64)[None, :],
        )


INVALID_NUMBERS = (
    None,
    np.nan,
    pd.NA,
    "NaN",
    "inf",
    "-inf",
    float("inf"),
    float("-inf"),
    "not measured",
    -1,
    True,
    np.bool_(False),
    10**400,
)
FILTERS = (
    ("max_mass_kg", "mass_kg"),
    ("max_power_w", "power_w"),
    ("min_radiation_krad", "radiation_tolerance_krad"),
)


class SearchFilterTests(unittest.TestCase):
    def search(self, rows, filters, top_k=100):
        frame = pd.DataFrame(rows, dtype=object)
        with (
            patch.object(searcher, "_model", FixtureModel()),
            patch.object(searcher, "_index", FixtureIndex(len(frame))),
            patch.object(searcher, "_df", frame),
        ):
            return searcher.search("synthetic component fixtures", top_k, filters)

    def test_invalid_thresholds_fail_before_resources_load(self):
        for filter_name, field_name in FILTERS:
            frame = pd.DataFrame([{"part_number": "FIXTURE", field_name: 5}])
            for limit in (*INVALID_NUMBERS[1:], ""):
                with self.subTest(filter_name=filter_name, limit=repr(limit)):
                    with (
                        patch.object(searcher, "_model", FixtureModel()),
                        patch.object(searcher, "_index", FixtureIndex(len(frame))),
                        patch.object(searcher, "_df", frame),
                        patch.object(
                            searcher, "_load_resources", wraps=searcher._load_resources
                        ) as load,
                    ):
                        with self.assertRaisesRegex(ValueError, filter_name):
                            searcher.search("fixture", filters={filter_name: limit})
                        load.assert_not_called()

    def test_invalid_catalog_values_do_not_pass_an_active_constraint(self):
        for filter_name, field_name in FILTERS:
            rows = [
                {"part_number": f"INVALID-{i}", field_name: value}
                for i, value in enumerate(INVALID_NUMBERS)
            ]
            rows += [
                {"part_number": "BOUNDARY", field_name: "5.0"},
                {"part_number": "LOW", field_name: 0},
                {"part_number": "HIGH", field_name: np.float32(9)},
            ]
            with self.subTest(filter_name=filter_name):
                results = self.search(rows, {filter_name: 5}, top_k=2)
                expected = (
                    ["BOUNDARY", "HIGH"]
                    if filter_name == "min_radiation_krad"
                    else ["BOUNDARY", "LOW"]
                )
                self.assertEqual([row["part_number"] for row in results], expected)

    def test_none_means_unset_and_zero_is_a_valid_bound(self):
        rows = [
            {"part_number": "MISSING", "power_w": None},
            {"part_number": "ZERO", "power_w": 0},
            {"part_number": "POSITIVE", "power_w": 1.0},
        ]
        for filters in ({}, {"max_power_w": None}):
            with self.subTest(filters=filters):
                self.assertEqual(len(self.search(rows, filters)), 3)
        results = self.search(rows, {"max_power_w": 0})
        self.assertEqual([row["part_number"] for row in results], ["ZERO"])

    def test_combined_constraints_keep_order_and_review_metadata(self):
        rows = [
            {
                "part_number": "TOO-HEAVY",
                "product_type": "component",
                "mass_kg": 6,
                "power_w": 5,
                "radiation_tolerance_krad": 10,
            },
            {
                "part_number": "UNKNOWN-RADIATION",
                "product_type": "component",
                "mass_kg": 5,
                "power_w": 5,
                "radiation_tolerance_krad": "NaN",
            },
            {
                "part_number": "VALID",
                "product_type": "component",
                "mass_kg": 5,
                "power_w": 5,
                "radiation_tolerance_krad": 10,
                "verification_status": "unverified_synthetic",
            },
        ]
        results = self.search(
            rows,
            {
                "product_type": "component",
                "max_mass_kg": "5.0",
                "max_power_w": np.float32(5),
                "min_radiation_krad": 10,
            },
            top_k=1,
        )
        self.assertEqual([row["part_number"] for row in results], ["VALID"])
        self.assertTrue(results[0]["requires_engineering_review"])
        self.assertTrue(results[0]["match_status"].startswith("UNVERIFIED"))


if __name__ == "__main__":
    unittest.main()
