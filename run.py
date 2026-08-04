"""Command-line entry point for the Gravloc prototype."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_pipeline():
    """Run extraction, embedding, indexing, then mark the outputs current."""
    print("[1/3] Extracting component records...")
    from src.extraction.extractor import run_extraction

    parts_df = run_extraction()
    if parts_df.empty:
        raise RuntimeError("No component records were extracted.")
    print(f"  Prepared {len(parts_df)} records -> data/processed/parts.csv")

    print("[2/3] Building embeddings...")
    from src.search.embedder import build_embeddings

    embeddings = build_embeddings(parts_df)
    print("  Embeddings saved -> data/processed/embeddings.npy")

    print("[3/3] Building FAISS index...")
    from src.search.index import build_index

    index = build_index(embeddings)
    if index.ntotal != len(parts_df):
        raise RuntimeError("Index row count does not match the catalog.")

    from config import write_pipeline_manifest

    write_pipeline_manifest(len(parts_df))
    print("  Index saved -> data/processed/faiss.index")
    print("\nPipeline complete. Technical and commercial values still require verification.")
    return parts_df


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
        print(
            f"{position}. [{result['part_number']}] {result['product_name']} "
            f"(similarity: {result['score']:.3f})"
        )
        print(
            f"   Type: {result['product_type']} | Mass: {result.get('mass_kg') or 'N/A'} kg "
            f"| Power: {result.get('power_w') or 'N/A'} W"
        )
        print(
            f"   Source: {result.get('datasheet_source') or 'N/A'} | "
            f"Verification: {result.get('verification_status') or 'unknown'}"
        )
        print("   NOTE: Similarity is not evidence of compliance or suitability.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gravloc spacecraft-hardware prototype")
    parser.add_argument(
        "--mode",
        choices=["pipeline", "demo", "search"],
        default="pipeline",
        help="pipeline: extract+embed+index | demo: Streamlit | search: CLI search",
    )
    parser.add_argument("--query", default="", help="Query used with --mode search")
    parser.add_argument("--top-k", type=int, default=5, help="Results used with --mode search")
    arguments = parser.parse_args()

    if arguments.mode == "pipeline":
        run_pipeline()
    elif arguments.mode == "demo":
        run_demo()
    elif not arguments.query.strip():
        parser.error("--mode search requires a non-empty --query")
    else:
        run_search(arguments.query, arguments.top_k)
