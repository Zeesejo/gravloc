"""Create local semantic-search embeddings from catalog records."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import EMBEDDING_MODEL, EMBEDDINGS_NPY, MODEL_CACHE_DIR, PARTS_CSV


def _clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def build_text_for_embedding(row: pd.Series) -> str:
    """Build labelled text without leaking pandas NaN strings into the index."""
    labelled_fields = (
        ("name", "product_name"),
        ("component type", "product_type"),
        ("manufacturer", "manufacturer"),
        ("mass kg", "mass_kg"),
        ("power W", "power_w"),
        ("supply voltage V", "supply_voltage_v"),
        ("operating temperature C", "operating_temperature_c"),
        ("radiation tolerance krad", "radiation_tolerance_krad"),
        ("qualification", "qualification_status"),
        ("certifications", "certifications"),
        ("description", "description"),
    )
    parts = []
    for label, field in labelled_fields:
        value = _clean(row.get(field))
        if value:
            parts.append(f"{label}: {value}")
    return " | ".join(parts)


def build_embeddings(df: pd.DataFrame | None = None, model=None) -> np.ndarray:
    """Build normalized embeddings; a model may be injected for offline tests."""
    if df is None:
        if not PARTS_CSV.exists():
            raise FileNotFoundError(f"{PARTS_CSV} not found. Run extraction first.")
        df = pd.read_csv(PARTS_CSV)
    if df.empty:
        raise ValueError("Cannot embed an empty component catalog.")

    if model is None:
        from sentence_transformers import SentenceTransformer

        print(f"  Loading embedding model: {EMBEDDING_MODEL}")
        model = SentenceTransformer(EMBEDDING_MODEL, cache_folder=str(MODEL_CACHE_DIR))

    texts = [build_text_for_embedding(row) for _, row in df.iterrows()]
    embeddings = np.asarray(
        model.encode(texts, show_progress_bar=False, normalize_embeddings=True),
        dtype="float32",
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(df):
        raise ValueError("Embedding model returned an unexpected matrix shape.")

    np.save(EMBEDDINGS_NPY, embeddings)
    print(f"  Saved embeddings shape {embeddings.shape} to {EMBEDDINGS_NPY}")
    return embeddings


if __name__ == "__main__":
    matrix = build_embeddings()
    print(f"Done: {matrix.shape}")
