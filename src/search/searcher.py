"""Semantic component search with explicit engineering-review metadata."""

from __future__ import annotations

from math import isfinite
from typing import Any, Dict, List, Mapping

import numpy as np
import pandas as pd

from config import (
    EMBEDDING_MODEL,
    ENGINEERING_REVIEW_TYPES,
    MODEL_CACHE_DIR,
    PARTS_CSV,
    VERIFIED_STATUSES,
    pipeline_is_current,
)
from src.search.index import load_index

_model = None
_index = None
_df = None


def reset_cache() -> None:
    global _model, _index, _df
    _model = _index = _df = None


def _load_resources() -> None:
    global _model, _index, _df
    if _model is None or _index is None or _df is None:
        if not pipeline_is_current():
            raise RuntimeError("Generated search data is missing or stale. Run the pipeline again.")
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL, cache_folder=str(MODEL_CACHE_DIR))
    if _index is None:
        _index = load_index()
    if _df is None:
        _df = pd.read_csv(PARTS_CSV)
    if int(_index.ntotal) != len(_df):
        raise RuntimeError("FAISS index and catalog row counts differ. Rebuild the pipeline.")


def _python_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _number(value: Any) -> float | None:
    """Return a finite, nonnegative measurement or bound, if available."""
    value = _python_value(value)
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) and number >= 0 else None


NUMERIC_FILTERS = (
    ("max_mass_kg", "mass_kg", "max"),
    ("max_power_w", "power_w", "max"),
    ("min_radiation_krad", "radiation_tolerance_krad", "min"),
)


def _validated_filters(filters: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Parse active constraints once; an invalid bound is never silently ignored."""
    validated = dict(filters or {})
    for filter_name, _, _ in NUMERIC_FILTERS:
        raw_limit = validated.get(filter_name)
        if raw_limit is None:
            continue
        limit = _number(raw_limit)
        if limit is None:
            raise ValueError(f"{filter_name} must be a finite nonnegative number or None.")
        validated[filter_name] = limit
    return validated


def _matches_filters(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    product_type = str(filters.get("product_type") or "").strip().lower()
    if product_type and product_type != "all":
        if str(row.get("product_type") or "").strip().lower() != product_type:
            return False

    for filter_name, field_name, direction in NUMERIC_FILTERS:
        limit = filters.get(filter_name)
        if limit is None:
            continue
        actual = _number(row.get(field_name))
        if actual is None or (direction == "max" and actual > limit) or (
            direction == "min" and actual < limit
        ):
            return False
    return True


def search(
    query: str,
    top_k: int = 5,
    filters: Mapping[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Rank records; similarity and filters are not compliance determinations.

    Numeric constraints accept finite nonnegative numbers (including numeric strings)
    or None to leave a constraint unset. An invalid bound raises ValueError before
    model loading. Records with missing or invalid values for an active constraint
    cannot pass that constraint.
    """
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    filters = _validated_filters(filters)
    _load_resources()

    candidate_count = len(_df)
    query_vector = np.asarray(
        _model.encode([query], normalize_embeddings=True), dtype="float32"
    )
    scores, indices = _index.search(query_vector, candidate_count)

    results: List[Dict[str, Any]] = []
    for score, index_position in zip(scores[0], indices[0]):
        if index_position < 0 or index_position >= len(_df):
            continue
        row = {key: _python_value(value) for key, value in _df.iloc[index_position].items()}
        if filters and not _matches_filters(row, filters):
            continue

        product_type = str(row.get("product_type") or "").lower()
        verification_status = str(row.get("verification_status") or "unknown").lower()
        is_verified_source = verification_status in VERIFIED_STATUSES
        row.update(
            {
                "score": float(score),
                "source_verified": is_verified_source,
                "requires_engineering_review": (
                    not is_verified_source or product_type in ENGINEERING_REVIEW_TYPES
                ),
                "safety_warning": (
                    not is_verified_source or product_type in ENGINEERING_REVIEW_TYPES
                ),
                "match_status": (
                    "SOURCE VERIFIED - APPLICATION REVIEW REQUIRED"
                    if is_verified_source
                    else "UNVERIFIED - ENGINEERING REVIEW REQUIRED"
                ),
            }
        )
        results.append(row)
        if len(results) >= min(top_k, len(_df)):
            break
    return results


COMPARISON_FIELDS = (
    "part_number",
    "product_name",
    "product_type",
    "manufacturer",
    "mass_kg",
    "power_w",
    "supply_voltage_v",
    "operating_temperature_c",
    "radiation_tolerance_krad",
    "qualification_status",
    "lead_time_weeks",
    "unit_price_usd",
    "datasheet_source",
    "verification_status",
    "match_status",
)


def build_comparison(results: List[Mapping[str, Any]]) -> pd.DataFrame:
    """Return a presentation-safe comparison table with one string type."""
    rows = []
    for result in results:
        rows.append(
            {
                field: "Not provided" if _python_value(result.get(field)) is None else str(result.get(field))
                for field in COMPARISON_FIELDS
            }
        )
    return pd.DataFrame(rows, columns=COMPARISON_FIELDS)


if __name__ == "__main__":
    for result in search("reaction wheel for a radiation-tolerant small spacecraft"):
        print(f"[{result['score']:.3f}] {result['product_name']} - {result['match_status']}")
