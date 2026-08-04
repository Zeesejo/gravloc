"""Build and load the local FAISS cosine-similarity index."""

from __future__ import annotations

import numpy as np

from config import EMBEDDINGS_NPY, FAISS_INDEX


def build_index(embeddings: np.ndarray | None = None):
    if embeddings is None:
        if not EMBEDDINGS_NPY.exists():
            raise FileNotFoundError(f"{EMBEDDINGS_NPY} not found. Run embedding first.")
        embeddings = np.load(EMBEDDINGS_NPY)
    embeddings = np.asarray(embeddings, dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("FAISS requires a non-empty two-dimensional embedding matrix.")

    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX))
    print(f"  FAISS index built: {index.ntotal} vectors, dim={embeddings.shape[1]}")
    return index


def load_index():
    if not FAISS_INDEX.exists():
        raise FileNotFoundError(f"{FAISS_INDEX} not found. Run the pipeline first.")
    import faiss

    return faiss.read_index(str(FAISS_INDEX))


if __name__ == "__main__":
    loaded_index = build_index()
    print(f"Index ready with {loaded_index.ntotal} entries.")
