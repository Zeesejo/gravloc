"""Exercise the actual generated artifacts without downloading a model."""

import numpy as np
import pytest

import config
from src.extraction import extractor
from src.search import embedder, index, searcher


class FixtureModel:
    """Two deterministic orthogonal catalog vectors and a matching query."""

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        assert normalize_embeddings
        if len(texts) == 1:
            return np.array([[1.0, 0.0]], dtype=np.float32)
        assert len(texts) == 2
        return np.eye(2, dtype=np.float32)


def test_offline_catalog_index_and_search_roundtrip(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    sample = tmp_path / "sample.csv"
    sample.write_text(
        "part_number,product_name,product_type,mass_kg\n"
        "DEMO-1,Light wheel,reaction wheel,5\n"
        "DEMO-2,Heavy wheel,reaction wheel,9\n",
        encoding="utf-8",
    )
    paths = {
        "DATA_RAW": raw,
        "SAMPLE_PARTS_CSV": sample,
        "PARTS_CSV": tmp_path / "parts.csv",
        "EMBEDDINGS_NPY": tmp_path / "embeddings.npy",
        "FAISS_INDEX": tmp_path / "faiss.index",
        "PIPELINE_MANIFEST": tmp_path / "pipeline_manifest.json",
    }
    for name, path in paths.items():
        monkeypatch.setattr(config, name, path)
        for module in (extractor, embedder, index, searcher):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, path)

    model = FixtureModel()
    parts = extractor.run_extraction()
    embeddings = embedder.build_embeddings(parts, model=model)
    persisted_index = index.build_index(embeddings)
    assert persisted_index.ntotal == 2
    assert np.array_equal(np.load(paths["EMBEDDINGS_NPY"]), embeddings)
    assert index.load_index().ntotal == len(parts)
    config.write_pipeline_manifest(len(parts))
    assert config.pipeline_is_current()

    monkeypatch.setattr(searcher, "_model", model)
    monkeypatch.setattr(searcher, "_index", None)
    monkeypatch.setattr(searcher, "_df", None)
    results = searcher.search(
        "reaction wheel", top_k=2, filters={"max_mass_kg": 6}
    )
    assert [row["part_number"] for row in results] == ["DEMO-1"]
    assert results[0]["verification_status"] == "unverified_synthetic"

    # A cached catalog must not be reloaded against a changed artifact set.
    # Simulate a fresh resource load without creating a real model.
    paths["PARTS_CSV"].write_bytes(paths["PARTS_CSV"].read_bytes() + b"\n")
    monkeypatch.setattr(searcher, "_index", None)
    monkeypatch.setattr(searcher, "_df", None)
    assert not config.pipeline_is_current()
    with pytest.raises(RuntimeError, match="missing or stale"):
        searcher.search("reaction wheel")
