"""Main entry point for the Gravloc AI pipeline."""
import argparse
import sys
from pathlib import Path

def run_pipeline():
    """Run the full extraction → embed → index pipeline."""
    print("[1/3] Extracting datasheets...")
    from src.extraction.extractor import run_extraction
    parts_df = run_extraction()
    print(f"  Extracted {len(parts_df)} parts -> data/processed/parts.csv")

    print("[2/3] Building embeddings...")
    from src.search.embedder import build_embeddings
    build_embeddings(parts_df)
    print("  Embeddings saved -> data/processed/embeddings.npy")

    print("[3/3] Building FAISS index...")
    from src.search.index import build_index
    build_index()
    print("  Index saved -> data/processed/faiss.index")

    print("\nPipeline complete. Run 'python run.py --mode demo' to launch the app.")

def run_demo():
    """Launch the Streamlit demo."""
    import subprocess
    subprocess.run([sys.executable, "-m", "streamlit", "run", "demo/app.py"])

def run_search(query: str):
    """Quick CLI search."""
    from src.search.searcher import search
    results = search(query, top_k=5)
    print(f"\nTop results for: '{query}'")
    print("-" * 60)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['part_number']}] {r['product_name']} (score: {r['score']:.3f})")
        print(f"   Type: {r['product_type']} | Load: {r['rated_load_kn']} kN | Flange: {r['flange_size_mm']} mm")
        print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gravloc AI Pipeline")
    parser.add_argument(
        "--mode",
        choices=["pipeline", "demo", "search"],
        default="pipeline",
        help="pipeline: extract+embed+index | demo: Streamlit app | search: CLI search",
    )
    parser.add_argument("--query", type=str, default="", help="Query for --mode search")
    args = parser.parse_args()

    if args.mode == "pipeline":
        run_pipeline()
    elif args.mode == "demo":
        run_demo()
    elif args.mode == "search":
        if not args.query:
            print("Please provide --query 'your search query'")
            sys.exit(1)
        run_search(args.query)
