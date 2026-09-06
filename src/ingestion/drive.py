"""Synchronize and audit a public Google Drive PDF corpus."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CORPUS_AUDIT, DATA_RAW, DRIVE_FILE_INDEX, DRIVE_SYNC_MANIFEST


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def list_local_pdfs(input_dir: Path = DATA_RAW) -> list[Path]:
    """Return PDFs recursively so Drive subfolders remain supported."""
    return sorted(path for path in Path(input_dir).rglob("*.pdf") if path.is_file())


def _download_dependencies():
    try:
        import gdown
        import requests
        import truststore
    except ImportError as exc:
        raise RuntimeError(
            "Google Drive sync requires gdown and truststore. Install project requirements."
        ) from exc
    truststore.inject_into_ssl()
    return gdown, requests


def _safe_filename(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).replace("\u00ad", "")
    normalized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", normalized).strip(" .")
    return normalized or "unnamed-file"


def _valid_download(path: Path, expected_suffix: str | None = None) -> bool:
    if not path.exists():
        return False
    header = path.read_bytes()[:8]
    suffix = (expected_suffix or path.suffix).lower()
    if suffix == ".pdf":
        return header.startswith(b"%PDF-")
    if suffix == ".png":
        return header == b"\x89PNG\r\n\x1a\n"
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    return bool(header)


def sync_google_drive_index(
    index_path: Path = DRIVE_FILE_INDEX,
    output_dir: Path = DATA_RAW,
    expected_count: int | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Download every file in an exported Drive index, resuming by valid PDF header."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(f"Drive file index not found: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    indexed_files = payload.get("files") if isinstance(payload, dict) else payload
    if not isinstance(indexed_files, list) or not indexed_files:
        raise ValueError("Drive file index contains no files.")
    expected = expected_count or payload.get("expected_count") or len(indexed_files)
    if len(indexed_files) < int(expected):
        raise RuntimeError(
            f"Drive file index is incomplete: {len(indexed_files)} entries, expected {expected}."
        )

    _, requests = _download_dependencies()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    def download_one(position: int, item: dict[str, Any]):
        file_id = str(item.get("id") or "").strip()
        original_name = str(item.get("name") or "").strip()
        if not file_id or not original_name:
            raise ValueError("missing file id or name")
        target = output_dir / _safe_filename(original_name)
        if not _valid_download(target):
            print(f"[{position}/{len(indexed_files)}] Downloading {original_name}", flush=True)
            temporary = target.with_suffix(target.suffix + ".download")
            url = (
                "https://drive.usercontent.google.com/download"
                f"?id={file_id}&export=download&authuser=0&confirm=t"
            )
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            handle.write(block)
            if not _valid_download(temporary, target.suffix):
                raise RuntimeError("downloaded content does not match its file type")
            temporary.replace(target)
        return {
            "drive_file_id": file_id,
            "name": original_name,
            "path": target.relative_to(output_dir).as_posix(),
            "bytes": target.stat().st_size,
            "sha256": _sha256(target),
        }

    workers = max(1, min(int(max_workers), 8))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_items = {
            executor.submit(download_one, position, item): item
            for position, item in enumerate(indexed_files, 1)
        }
        for future in as_completed(future_items):
            item = future_items[future]
            try:
                completed.append(future.result())
            except Exception as exc:
                failures.append(
                    {
                        "name": str(item.get("name") or ""),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    completed.sort(key=lambda item: item["name"].casefold())

    result_payload = {
        "folder_url": payload.get("folder_url"),
        "index_path": str(index_path),
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "indexed_count": len(indexed_files),
        "expected_count": int(expected),
        "downloaded_count": len(completed),
        "pdf_count": sum(item["path"].lower().endswith(".pdf") for item in completed),
        "image_count": sum(
            item["path"].lower().endswith((".png", ".jpg", ".jpeg"))
            for item in completed
        ),
        "failures": failures,
        "files": completed,
    }
    _write_json(DRIVE_SYNC_MANIFEST, result_payload)
    if failures or len(completed) < int(expected):
        raise RuntimeError(
            f"Drive sync incomplete: {len(completed)}/{expected} files ready and "
            f"{len(failures)} failures. Re-run to resume."
        )
    return result_payload


def sync_google_drive_folder(
    folder_url: str,
    output_dir: Path = DATA_RAW,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Download a public Drive folder and record a resumable local manifest."""
    if not folder_url.startswith("https://drive.google.com/drive/folders/"):
        raise ValueError("Expected a public Google Drive folder URL.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gdown, _ = _download_dependencies()

    downloaded = gdown.download_folder(
        url=folder_url,
        output=str(output_dir),
        quiet=False,
        use_cookies=False,
        remaining_ok=True,
    )
    pdfs = list_local_pdfs(output_dir)
    files = []
    invalid = []
    for path in pdfs:
        relative = path.relative_to(output_dir).as_posix()
        try:
            header = path.read_bytes()[:5]
            valid = header == b"%PDF-"
            item = {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "valid_pdf_header": valid,
            }
            files.append(item)
            if not valid:
                invalid.append(relative)
        except OSError as exc:
            invalid.append(f"{relative}: {exc}")

    payload = {
        "folder_url": folder_url,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "gdown_reported_paths": len(downloaded or []),
        "pdf_count": len(pdfs),
        "expected_count": expected_count,
        "invalid_files": invalid,
        "files": files,
    }
    _write_json(DRIVE_SYNC_MANIFEST, payload)

    if invalid:
        raise RuntimeError(
            f"Drive sync produced {len(invalid)} invalid PDF file(s); see {DRIVE_SYNC_MANIFEST}."
        )
    if expected_count is not None and len(pdfs) < expected_count:
        raise RuntimeError(
            f"Drive sync is incomplete: found {len(pdfs)} PDFs, expected at least "
            f"{expected_count}. Re-run the sync to resume."
        )
    return payload


def audit_corpus(input_dir: Path = DATA_RAW) -> dict[str, Any]:
    """Check readability, page text coverage, sizes, and byte-identical duplicates."""
    from pypdf import PdfReader

    pdfs = list_local_pdfs(input_dir)
    documents = []
    errors = []
    hashes: dict[str, list[str]] = {}
    total_pages = 0
    text_pages = 0

    for path in pdfs:
        relative = path.relative_to(input_dir).as_posix()
        try:
            digest = _sha256(path)
            reader = PdfReader(path)
            page_count = len(reader.pages)
            readable_pages = 0
            for page in reader.pages:
                if (page.extract_text() or "").strip():
                    readable_pages += 1
            total_pages += page_count
            text_pages += readable_pages
            hashes.setdefault(digest, []).append(relative)
            documents.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "pages": page_count,
                    "text_pages": readable_pages,
                    "needs_ocr": readable_pages == 0,
                }
            )
        except Exception as exc:
            errors.append({"path": relative, "error": f"{type(exc).__name__}: {exc}"})

    duplicates = [names for names in hashes.values() if len(names) > 1]
    payload = {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "pdf_count": len(pdfs),
        "readable_count": len(documents),
        "error_count": len(errors),
        "total_pages": total_pages,
        "text_pages": text_pages,
        "ocr_required_count": sum(item["needs_ocr"] for item in documents),
        "duplicate_groups": duplicates,
        "documents": documents,
        "errors": errors,
    }
    _write_json(CORPUS_AUDIT, payload)
    return payload
