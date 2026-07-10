"""
Semantic Searcher
=================
Given a natural-language query, returns ranked parts from the catalog.

Usage:
    from src.search.searcher import search
    results = search("coupler for 45mm flange, 10kN, excavator, cold climate")
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from config import PARTS_CSV, EMBEDDINGS_NPY, FAISS_INDEX, EMBEDDING_MODEL, SAFETY_CRITICAL_TYPES
from src.search.index import load_index

_model = None
_index = None
_df = None


def _load_resources():
    global _model, _index, _df
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    if _index is None:
        _index = load_index()
    if _df is None:
        _df = pd.read_csv(PARTS_CSV)


def search(query: str, top_k: int = 5) -> List[Dict]:
    """
    Semantic search over the parts catalog.

    Args:
        query: Natural language or engineering spec query
        top_k: Number of results to return

    Returns:
        List of dicts with part fields + score + safety_warning flag
    """
    _load_resources()

    query_vec = _model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = _index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        row = _df.iloc[idx].to_dict()
        row["score"] = float(score)
        row["safety_warning"] = (
            str(row.get("product_type", "")).lower() in SAFETY_CRITICAL_TYPES
        )
        results.append(row)

    return results


if __name__ == "__main__":
    results = search("tilt valve cold climate excavator")
    for r in results:
        print(f"[{r['score']:.3f}] {r['product_name']} ({r['product_type']})")
        if r["safety_warning"]:
            print("  ⚠️  SAFETY-CRITICAL: Verify with Gravloc Engineering before ordering")
