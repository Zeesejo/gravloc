"""Central configuration and generated-pipeline state for Gravloc."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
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
MODEL_CACHE_DIR = Path(
    os.getenv("GRAVLOC_MODEL_CACHE") or DATA_PROCESSED / "model_cache"
).expanduser()
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_CACHE_DIR / "hub"))
os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE_DIR / "xet"))
PIPELINE_SCHEMA_VERSION = 3

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai").strip().lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

PART_SCHEMA = [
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
    "datasheet_source",
    "source_url",
    "source_kind",
    "verification_status",
    "description",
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


def _artifact_fingerprints() -> dict[str, str]:
    """Hash the exact set of generated files; missing or empty files fail."""
    fingerprints = {}
    for name, path in (
        ("catalog", PARTS_CSV),
        ("embeddings", EMBEDDINGS_NPY),
        ("index", FAISS_INDEX),
    ):
        if path.stat().st_size == 0:
            raise ValueError(f"Generated artifact is empty: {path.name}")
        digest = hashlib.sha256()
        _hash_file(path, digest)
        fingerprints[name] = digest.hexdigest()
    return fingerprints


def pipeline_is_current() -> bool:
    """Reject missing, stale or subsequently changed generated artifacts."""
    try:
        manifest = json.loads(PIPELINE_MANIFEST.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        return (
            manifest.get("schema_version") == PIPELINE_SCHEMA_VERSION
            and manifest.get("source_fingerprint") == catalog_fingerprint()
            and manifest.get("embedding_model") == EMBEDDING_MODEL
            and type(manifest.get("row_count")) is int
            and manifest["row_count"] > 0
            and manifest.get("artifact_fingerprints") == _artifact_fingerprints()
        )
    except (OSError, ValueError, TypeError):
        return False


def write_pipeline_manifest(row_count: int) -> dict[str, Any]:
    """Record inputs and generated outputs after the complete pipeline succeeds."""
    if type(row_count) is not int or row_count <= 0:
        raise ValueError("Cannot mark a catalog with an invalid row count as pipeline-ready.")
    manifest: dict[str, Any] = {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "source_fingerprint": catalog_fingerprint(),
        "embedding_model": EMBEDDING_MODEL,
        "row_count": row_count,
        "artifact_fingerprints": _artifact_fingerprints(),
    }
    # Publish only a complete manifest. A failed replacement leaves the old
    # manifest in place, where artifact checks will reject inconsistent data.
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=PIPELINE_MANIFEST.parent,
            prefix=PIPELINE_MANIFEST.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary_path.replace(PIPELINE_MANIFEST)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return manifest
