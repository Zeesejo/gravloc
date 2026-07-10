"""
Embedding Builder
=================
Builds sentence embeddings from parts catalog for semantic search.
Uses SentenceTransformers (free, runs locally, no API key needed).

Outputs:
  data/processed/embeddings.npy   - numpy array [N x D]
  data/processed/parts.csv        - re-saved with integer index column
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from config import PARTS_CSV, EMBEDDINGS_NPY, EMBEDDING_MODEL


def build_text_for_embedding(row: pd.Series) -> str:
    """Concatenate key fields into a rich text string for embedding."""
    parts = [
        row.get("product_name") or "",
        row.get("product_type") or "",
        f"rated load {row.get('rated_load_kn')} kN" if row.get("rated_load_kn") else "",
        f"flange {row.get('flange_size_mm')} mm" if row.get("flange_size_mm") else "",
        f"pressure {row.get('operating_pressure_bar')} bar" if row.get("operating_pressure_bar") else "",
        f"temperature {row.get('temperature_range_c')}" if row.get("temperature_range_c") else "",
        row.get("material") or "",
        row.get("certifications") or "",
        row.get("description") or "",
    ]
    return " | ".join(p for p in parts if p)


def build_embeddings(df: pd.DataFrame = None) -> np.ndarray:
    """Build and save embeddings from parts DataFrame."""
    if df is None:
        if not PARTS_CSV.exists():
            raise FileNotFoundError(f"{PARTS_CSV} not found. Run extraction first.")
        df = pd.read_csv(PARTS_CSV)

    print(f"  Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [build_text_for_embedding(row) for _, row in df.iterrows()]

    print(f"  Encoding {len(texts)} parts...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    np.save(EMBEDDINGS_NPY, embeddings)
    print(f"  Saved embeddings shape {embeddings.shape} to {EMBEDDINGS_NPY}")
    return embeddings


if __name__ == "__main__":
    embs = build_embeddings()
    print(f"Done: {embs.shape}")
