"""Central configuration and generated-pipeline state for Gravloc."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

SAMPLE_PARTS_CSV = DATA_PROCESSED / "parts_sample.csv"
PARTS_CSV = DATA_PROCESSED / "parts.csv"
EMBEDDINGS_NPY = DATA_PROCESSED / "embeddings.npy"
FAISS_INDEX = DATA_PROCESSED / "faiss.index"
PIPELINE_MANIFEST = DATA_PROCESSED / "pipeline_manifest.json"
CHUNKS_JSONL = DATA_PROCESSED / "chunks.jsonl"
DRIVE_SYNC_MANIFEST = DATA_PROCESSED / "drive_sync_manifest.json"
DRIVE_FILE_INDEX = DATA_PROCESSED / "drive_file_index.json"
EXTRACTION_REPORT = DATA_PROCESSED / "extraction_report.json"
CORPUS_AUDIT = DATA_PROCESSED / "corpus_audit.json"
MODEL_CACHE_DIR = Path(
    os.getenv("GRAVLOC_MODEL_CACHE") or DATA_PROCESSED / "model_cache"
).expanduser()
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_CACHE_DIR / "hub"))
os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE_DIR / "xet"))
PIPELINE_SCHEMA_VERSION = 3

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
).strip()
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama").strip().lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b").strip()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
RETRIEVAL_CHUNK_CHARS = int(os.getenv("RETRIEVAL_CHUNK_CHARS", "1400"))
RETRIEVAL_CHUNK_OVERLAP = int(os.getenv("RETRIEVAL_CHUNK_OVERLAP", "220"))

PART_SCHEMA = [
    "catalog_id",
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
    "certifications",
    "lead_time_weeks",
    "unit_price_usd",
    "frequency_min_ghz",
    "frequency_max_ghz",
    "gain_dbi",
    "polarization",
    "impedance_ohm",
    "vswr_max",
    "connector",
    "dimensions_mm",
    "datasheet_source",
    "source_url",
    "source_kind",
    "verification_status",
    "page_count",
    "text_page_count",
    "table_count",
    "image_count",
    "source_sha256",
    "duplicate_sources",
    "field_sources_json",
    "extraction_warnings",
    "description",
    "content",
]

ENGINEERING_REVIEW_TYPES = {
    "attitude determination and control",
    "battery",
    "flight computer",
    "power system",
    "propulsion",
    "reaction wheel",
    "star tracker",
    "transceiver",
}

# Kept as an alias for callers written against the first prototype.
SAFETY_CRITICAL_TYPES = ENGINEERING_REVIEW_TYPES
VERIFIED_STATUSES = {"supplier_verified", "datasheet_verified"}


def _hash_file(path: Path, digest: "hashlib._Hash") -> None:
    digest.update(path.name.encode("utf-8"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def catalog_fingerprint() -> str:
    """Return a stable fingerprint for the source PDFs or synthetic sample."""
    digest = hashlib.sha256(f"schema:{PIPELINE_SCHEMA_VERSION}".encode("utf-8"))
    pdf_files = sorted(DATA_RAW.glob("*.pdf"))
    source_files = pdf_files or [SAMPLE_PARTS_CSV]
    for path in source_files:
        if path.exists():
            _hash_file(path, digest)
    return digest.hexdigest()


def pipeline_is_current() -> bool:
    """Reject missing or stale generated catalogs, embeddings, and indexes."""
    required = (
        PARTS_CSV,
        CHUNKS_JSONL,
        EMBEDDINGS_NPY,
        FAISS_INDEX,
        PIPELINE_MANIFEST,
    )
    if not all(path.exists() for path in required):
        return False
    try:
        manifest = json.loads(PIPELINE_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return (
        manifest.get("schema_version") == PIPELINE_SCHEMA_VERSION
        and manifest.get("source_fingerprint") == catalog_fingerprint()
        and manifest.get("embedding_model") == EMBEDDING_MODEL
        and isinstance(manifest.get("row_count"), int)
        and manifest["row_count"] > 0
        and isinstance(manifest.get("chunk_count"), int)
        and manifest["chunk_count"] >= manifest["row_count"]
    )


def write_pipeline_manifest(row_count: int, chunk_count: int | None = None) -> dict[str, Any]:
    """Record the inputs used only after the complete pipeline succeeds."""
    if row_count <= 0:
        raise ValueError("Cannot mark an empty catalog as pipeline-ready.")
    if chunk_count is None:
        chunk_count = row_count
    if chunk_count < row_count:
        raise ValueError("Chunk count cannot be smaller than catalog row count.")
    manifest: dict[str, Any] = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "source_fingerprint": catalog_fingerprint(),
        "embedding_model": EMBEDDING_MODEL,
        "row_count": int(row_count),
        "chunk_count": int(chunk_count),
    }
    PIPELINE_MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
