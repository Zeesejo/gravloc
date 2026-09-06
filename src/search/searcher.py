"""Hybrid chunk retrieval with explicit engineering-review metadata."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping

import numpy as np
import pandas as pd

from config import (
    CHUNKS_JSONL,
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
_chunks = None

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def reset_cache() -> None:
    global _model, _index, _df, _chunks
    _model = _index = _df = _chunks = None


def _identity_chunks(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "catalog_row": int(position),
            "page": None,
            "text": str(row.get("description") or row.get("product_name") or ""),
            "datasheet_source": str(row.get("datasheet_source") or ""),
        }
        for position, row in frame.iterrows()
    ]


def _load_resources() -> None:
    global _model, _index, _df, _chunks
    if _model is None or _index is None or _df is None:
        if not pipeline_is_current():
            raise RuntimeError("Generated search data is missing or stale. Run the pipeline again.")
    if _model is None:
        import truststore

        truststore.inject_into_ssl()
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(
            EMBEDDING_MODEL,
            cache_folder=str(MODEL_CACHE_DIR),
            local_files_only=True,
        )
    if _index is None:
        _index = load_index()
    if _df is None:
        _df = pd.read_csv(PARTS_CSV)
    if _chunks is None:
        if CHUNKS_JSONL.exists():
            with CHUNKS_JSONL.open("r", encoding="utf-8") as handle:
                loaded = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = []
        if len(loaded) == int(_index.ntotal):
            _chunks = loaded
        elif int(_index.ntotal) == len(_df):
            _chunks = _identity_chunks(_df)
        else:
            raise RuntimeError("FAISS index and chunk-map row counts differ. Rebuild the pipeline.")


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
    value = _python_value(value)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _matches_filters(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    product_type = str(filters.get("product_type") or "").strip().lower()
    if product_type and product_type != "all":
        if str(row.get("product_type") or "").strip().lower() != product_type:
            return False

    polarization = str(filters.get("polarization") or "").strip().lower()
    if polarization and polarization != "all":
        if polarization not in str(row.get("polarization") or "").lower():
            return False

    numeric_rules = (
        ("max_mass_kg", "mass_kg", "max"),
        ("max_power_w", "power_w", "max"),
        ("min_radiation_krad", "radiation_tolerance_krad", "min"),
        ("min_gain_dbi", "gain_dbi", "min"),
        ("max_vswr", "vswr_max", "max"),
    )
    for filter_name, field_name, direction in numeric_rules:
        limit = _number(filters.get(filter_name))
        if limit is None:
            continue
        actual = _number(row.get(field_name))
        if actual is None or (direction == "max" and actual > limit) or (
            direction == "min" and actual < limit
        ):
            return False

    frequency = _number(filters.get("frequency_ghz"))
    if frequency is not None:
        low = _number(row.get("frequency_min_ghz"))
        high = _number(row.get("frequency_max_ghz"))
        if low is None or high is None or not low <= frequency <= high:
            return False
    return True


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9][a-z0-9+./-]*", text.lower())
        if token not in _STOP_WORDS and len(token) > 1
    }


def _lexical_score(query: str, row: Mapping[str, Any], passage: str) -> float:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    identity = " ".join(
        str(row.get(field) or "")
        for field in ("part_number", "product_name", "product_type", "manufacturer")
    ).lower()
    haystack = f"{identity} {passage}".lower()
    overlap = sum(token in haystack for token in query_tokens) / len(query_tokens)
    phrase_bonus = 0.25 if query.strip().lower() in haystack else 0.0
    identity_bonus = 0.15 if any(token in identity for token in query_tokens) else 0.0
    return min(1.0, overlap + phrase_bonus + identity_bonus)


def _query_text(query: str) -> str:
    if "bge" in EMBEDDING_MODEL.lower():
        return f"Represent this sentence for searching relevant passages: {query}"
    return query


def search(
    query: str,
    top_k: int = 5,
    filters: Mapping[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Rank documents by semantic and exact-term evidence, then apply filters."""
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    _load_resources()

    query_vector = np.asarray(
        _model.encode([_query_text(query)], normalize_embeddings=True), dtype="float32"
    )
    scores, indices = _index.search(query_vector, int(_index.ntotal))

    best_by_row: dict[int, dict[str, Any]] = {}
    for vector_score, chunk_position in zip(scores[0], indices[0]):
        if chunk_position < 0 or chunk_position >= len(_chunks):
            continue
        chunk = _chunks[int(chunk_position)]
        catalog_row = int(chunk.get("catalog_row", -1))
        if catalog_row < 0 or catalog_row >= len(_df):
            continue
        row = {key: _python_value(value) for key, value in _df.iloc[catalog_row].items()}
        if filters and not _matches_filters(row, filters):
            continue

        passage = str(chunk.get("text") or "")
        lexical = _lexical_score(query, row, passage)
        combined = 0.82 * float(vector_score) + 0.18 * lexical
        previous = best_by_row.get(catalog_row)
        if previous is None or combined > previous["score"]:
            best_by_row[catalog_row] = {
                **row,
                "score": combined,
                "vector_score": float(vector_score),
                "lexical_score": lexical,
                "matched_page": chunk.get("page"),
                "matched_excerpt": passage[-900:],
            }

    results: List[Dict[str, Any]] = []
    for row in sorted(best_by_row.values(), key=lambda item: item["score"], reverse=True):
        product_type = str(row.get("product_type") or "").lower()
        verification_status = str(row.get("verification_status") or "unknown").lower()
        is_verified_source = verification_status in VERIFIED_STATUSES
        row.update(
            {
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
    "catalog_id",
    "part_number",
    "product_name",
    "product_type",
    "manufacturer",
    "frequency_min_ghz",
    "frequency_max_ghz",
    "gain_dbi",
    "polarization",
    "impedance_ohm",
    "vswr_max",
    "connector",
    "dimensions_mm",
    "mass_kg",
    "power_w",
    "supply_voltage_v",
    "operating_temperature_c",
    "radiation_tolerance_krad",
    "qualification_status",
    "lead_time_weeks",
    "unit_price_usd",
    "datasheet_source",
    "matched_page",
    "verification_status",
    "match_status",
)


def build_comparison(results: List[Mapping[str, Any]]) -> pd.DataFrame:
    """Return a presentation-safe comparison table with one string type."""
    rows = []
    for result in results:
        rows.append(
            {
                field: "Not provided"
                if _python_value(result.get(field)) is None
                else str(result.get(field))
                for field in COMPARISON_FIELDS
            }
        )
    return pd.DataFrame(rows, columns=COMPARISON_FIELDS)


if __name__ == "__main__":
    for result in search("X-band circular antenna above 8 dBi"):
        print(f"[{result['score']:.3f}] {result['product_name']} - {result['match_status']}")
