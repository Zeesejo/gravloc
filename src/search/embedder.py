"""Create chunk-level semantic-search embeddings from catalog records."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from config import (
    CHUNKS_JSONL,
    EMBEDDING_MODEL,
    EMBEDDINGS_NPY,
    MODEL_CACHE_DIR,
    PARTS_CSV,
    RETRIEVAL_CHUNK_CHARS,
    RETRIEVAL_CHUNK_OVERLAP,
)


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
    """Build labelled technical metadata without leaking pandas NaN strings."""
    labelled_fields = (
        ("catalog id", "catalog_id"),
        ("part number", "part_number"),
        ("name", "product_name"),
        ("component type", "product_type"),
        ("manufacturer", "manufacturer"),
        ("mass kg", "mass_kg"),
        ("power W", "power_w"),
        ("supply voltage V", "supply_voltage_v"),
        ("frequency minimum GHz", "frequency_min_ghz"),
        ("frequency maximum GHz", "frequency_max_ghz"),
        ("gain dBi", "gain_dbi"),
        ("polarization", "polarization"),
        ("impedance ohm", "impedance_ohm"),
        ("VSWR maximum", "vswr_max"),
        ("connector", "connector"),
        ("dimensions mm", "dimensions_mm"),
        ("operating temperature C", "operating_temperature_c"),
        ("radiation tolerance krad", "radiation_tolerance_krad"),
        ("qualification", "qualification_status"),
        ("certifications", "certifications"),
        ("datasheet", "datasheet_source"),
    )
    parts = []
    for label, field in labelled_fields:
        value = _clean(row.get(field))
        if value:
            parts.append(f"{label}: {value}")
    return " | ".join(parts)


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")
    normalized = re.sub(r"[ \t]+", " ", text).strip()
    if not normalized:
        return [""]
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + size, len(normalized))
        if end < len(normalized):
            break_at = normalized.rfind("\n", start + size // 2, end)
            if break_at < 0:
                break_at = normalized.rfind(" ", start + size // 2, end)
            if break_at > start:
                end = break_at
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks or [normalized]


def _page_sections(content: str, fallback: str) -> list[tuple[int | None, str]]:
    if not content.strip():
        return [(None, fallback)]
    parts = re.split(r"(?m)^\[Page (\d+)\]\s*$", content)
    sections: list[tuple[int | None, str]] = []
    if parts[0].strip():
        sections.append((None, parts[0].strip()))
    for position in range(1, len(parts), 2):
        page = int(parts[position])
        text = parts[position + 1].strip() if position + 1 < len(parts) else ""
        sections.append((page, text))
    return sections or [(None, fallback)]


def build_chunks(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build page-aware chunks while retaining their catalog-row mapping."""
    chunks: list[dict[str, Any]] = []
    for catalog_row, row in df.reset_index(drop=True).iterrows():
        prefix = build_text_for_embedding(row)
        content = _clean(row.get("content"))
        fallback = _clean(row.get("description")) or prefix
        chunk_number = 0
        for page_number, page_text in _page_sections(content, fallback):
            for passage in _split_text(
                page_text or fallback,
                RETRIEVAL_CHUNK_CHARS,
                RETRIEVAL_CHUNK_OVERLAP,
            ):
                chunks.append(
                    {
                        "chunk_id": f"{_clean(row.get('catalog_id')) or catalog_row}:{chunk_number}",
                        "catalog_row": int(catalog_row),
                        "catalog_id": _clean(row.get("catalog_id")),
                        "datasheet_source": _clean(row.get("datasheet_source")),
                        "page": page_number,
                        "text": f"{prefix}\npassage: {passage}".strip(),
                    }
                )
                chunk_number += 1
    return chunks


def _write_chunks(chunks: list[dict[str, Any]]) -> None:
    temporary = CHUNKS_JSONL.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(json.dumps(chunk, ensure_ascii=True) + "\n" for chunk in chunks),
        encoding="utf-8",
    )
    temporary.replace(CHUNKS_JSONL)


def build_embeddings(df: pd.DataFrame | None = None, model=None) -> np.ndarray:
    """Build normalized chunk embeddings; a model may be injected for offline tests."""
    if df is None:
        if not PARTS_CSV.exists():
            raise FileNotFoundError(f"{PARTS_CSV} not found. Run extraction first.")
        df = pd.read_csv(PARTS_CSV)
    if df.empty:
        raise ValueError("Cannot embed an empty component catalog.")

    chunks = build_chunks(df)
    if not chunks:
        raise ValueError("Cannot embed a catalog that produced no text chunks.")
    _write_chunks(chunks)

    if model is None:
        import truststore

        truststore.inject_into_ssl()
        from sentence_transformers import SentenceTransformer

        print(f"  Loading embedding model: {EMBEDDING_MODEL}")
        try:
            model = SentenceTransformer(
                EMBEDDING_MODEL,
                cache_folder=str(MODEL_CACHE_DIR),
                local_files_only=True,
            )
        except OSError:
            model = SentenceTransformer(EMBEDDING_MODEL, cache_folder=str(MODEL_CACHE_DIR))

    embeddings = np.asarray(
        model.encode(
            [chunk["text"] for chunk in chunks],
            show_progress_bar=len(chunks) > 50,
            normalize_embeddings=True,
        ),
        dtype="float32",
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding model returned an unexpected matrix shape.")

    np.save(EMBEDDINGS_NPY, embeddings)
    print(f"  Saved embeddings shape {embeddings.shape} to {EMBEDDINGS_NPY}")
    return embeddings


if __name__ == "__main__":
    matrix = build_embeddings()
    print(f"Done: {matrix.shape}")
