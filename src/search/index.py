"""
FAISS Index Builder
===================
Builds a FAISS flat L2 index from pre-computed embeddings.
For production, swap to Pinecone by setting PINECONE_API_KEY in .env

Outputs: data/processed/faiss.index
"""
import numpy as np
import faiss
from config import EMBEDDINGS_NPY, FAISS_INDEX, USE_PINECONE


def build_index(embeddings: np.ndarray = None) -> faiss.Index:
    """Build and persist FAISS index."""
    if embeddings is None:
        if not EMBEDDINGS_NPY.exists():
            raise FileNotFoundError(f"{EMBEDDINGS_NPY} not found. Run embedder first.")
        embeddings = np.load(EMBEDDINGS_NPY).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (works with normalized vectors = cosine sim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX))
    print(f"  FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def load_index() -> faiss.Index:
    """Load persisted FAISS index."""
    if not FAISS_INDEX.exists():
        raise FileNotFoundError(f"{FAISS_INDEX} not found. Run 'python run.py --mode pipeline' first.")
    return faiss.read_index(str(FAISS_INDEX))


if __name__ == "__main__":
    idx = build_index()
    print(f"Index ready with {idx.ntotal} entries.")
