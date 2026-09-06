"""Command-line entry point for the Gravloc prototype."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_pipeline():
    """Run extraction, chunk embedding, indexing, then mark outputs current."""
    print("[1/3] Extracting component records...")
    from src.extraction.extractor import run_extraction

    parts_df = run_extraction()
    if parts_df.empty:
        raise RuntimeError("No component records were extracted.")
    print(f"  Prepared {len(parts_df)} records -> data/processed/parts.csv")

    print("[2/3] Building page-aware chunk embeddings...")
    from src.search.embedder import build_embeddings

    embeddings = build_embeddings(parts_df)
    print("  Embeddings saved -> data/processed/embeddings.npy")

    print("[3/3] Building FAISS index...")
    from src.search.index import build_index

    index = build_index(embeddings)
    if index.ntotal != len(embeddings):
        raise RuntimeError("Index row count does not match the chunk embeddings.")

    from config import write_pipeline_manifest

    write_pipeline_manifest(len(parts_df), len(embeddings))
    print("  Index saved -> data/processed/faiss.index")
    print("\nPipeline complete. Technical and commercial values still require verification.")
    return parts_df


def run_sync(
    drive_url: str,
    expected_files: int | None = None,
    drive_index: str = "",
):
    """Synchronize a public Drive folder into the ignored raw-data directory."""
    from src.ingestion.drive import sync_google_drive_folder, sync_google_drive_index

    if drive_index.strip():
        result = sync_google_drive_index(drive_index, expected_count=expected_files)
    elif drive_url.strip():
        result = sync_google_drive_folder(drive_url, expected_count=expected_files)
    else:
        raise ValueError("--drive-url or --drive-index is required for Drive sync.")
    downloaded_count = result.get("downloaded_count", result.get("pdf_count", 0))
    image_count = result.get("image_count", 0)
    print(
        f"Drive sync complete: {downloaded_count} files in data/raw "
        f"({result['pdf_count']} PDFs, {image_count} images)"
    )
    return result


def run_audit():
    """Write and print a compact corpus-readiness audit."""
    from src.ingestion.drive import audit_corpus

    result = audit_corpus()
    print(
        "Corpus audit: "
        f"{result['readable_count']}/{result['pdf_count']} readable PDFs, "
        f"{result['text_pages']}/{result['total_pages']} text-readable pages, "
        f"{result['ocr_required_count']} documents requiring OCR, "
        f"{len(result['duplicate_groups'])} duplicate groups, "
        f"{result['error_count']} errors."
    )
    return result


def run_prepare(
    drive_url: str,
    expected_files: int | None = None,
    drive_index: str = "",
):
    """Synchronize, audit, extract, and index the complete corpus."""
    run_sync(drive_url, expected_files, drive_index)
    audit = run_audit()
    if audit["error_count"]:
        raise RuntimeError("Corpus audit found unreadable PDFs; inspect data/processed/corpus_audit.json.")
    return run_pipeline()


def run_demo() -> None:
    """Launch Streamlit and propagate startup or runtime failures."""
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "demo/app.py"],
        check=True,
    )


def run_search(query: str, top_k: int = 5) -> None:
    """Run a quick command-line search."""
    from src.search.searcher import search

    results = search(query, top_k=top_k)
    print(f"\nTop results for: {query!r}")
    print("-" * 72)
    for position, result in enumerate(results, 1):
        identifier = result.get("part_number") or result.get("catalog_id") or "unidentified"
        print(
            f"{position}. [{identifier}] {result['product_name']} "
            f"(similarity: {result['score']:.3f})"
        )
        print(
            f"   Type: {result['product_type']} | Mass: {result.get('mass_kg') or 'N/A'} kg "
            f"| Power: {result.get('power_w') or 'N/A'} W"
        )
        print(
            f"   Source: {result.get('datasheet_source') or 'N/A'} | "
            f"Page: {result.get('matched_page') or 'N/A'} | "
            f"Verification: {result.get('verification_status') or 'unknown'}"
        )
        print("   NOTE: Similarity is not evidence of compliance or suitability.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gravloc spacecraft-hardware prototype")
    parser.add_argument(
        "--mode",
        choices=["pipeline", "demo", "search", "sync", "audit", "prepare"],
        default="pipeline",
        help=(
            "pipeline: extract+embed+index | prepare: Drive sync+audit+pipeline | "
            "sync: Drive only | audit: PDFs only | demo: Streamlit | search: CLI search"
        ),
    )
    parser.add_argument("--query", default="", help="Query used with --mode search")
    parser.add_argument("--top-k", type=int, default=5, help="Results used with --mode search")
    parser.add_argument("--drive-url", default="", help="Public Google Drive folder URL")
    parser.add_argument(
        "--drive-index",
        default="",
        help="JSON file containing Drive file ids and names (supports folders over 50 files)",
    )
    parser.add_argument(
        "--expected-files",
        type=int,
        default=None,
        help="Fail Drive sync when fewer files are present than expected",
    )
    arguments = parser.parse_args()

    if arguments.mode == "pipeline":
        run_pipeline()
    elif arguments.mode == "prepare":
        run_prepare(arguments.drive_url, arguments.expected_files, arguments.drive_index)
    elif arguments.mode == "sync":
        run_sync(arguments.drive_url, arguments.expected_files, arguments.drive_index)
    elif arguments.mode == "audit":
        run_audit()
    elif arguments.mode == "demo":
        run_demo()
    elif not arguments.query.strip():
        parser.error("--mode search requires a non-empty --query")
    else:
        run_search(arguments.query, arguments.top_k)
