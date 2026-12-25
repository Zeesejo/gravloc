"""Offline checks for generated-artifact consistency, without model downloads."""

import json
from pathlib import Path

import pytest

import config


@pytest.fixture
def pipeline_files(monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    sample = tmp_path / "parts_sample.csv"
    sample.write_text("part_number\nDEMO-1\n", encoding="utf-8")
    monkeypatch.setattr(config, "DATA_RAW", raw)
    monkeypatch.setattr(config, "SAMPLE_PARTS_CSV", sample)
    monkeypatch.setattr(config, "PARTS_CSV", tmp_path / "parts.csv")
    monkeypatch.setattr(config, "EMBEDDINGS_NPY", tmp_path / "embeddings.npy")
    monkeypatch.setattr(config, "FAISS_INDEX", tmp_path / "faiss.index")
    monkeypatch.setattr(config, "PIPELINE_MANIFEST", tmp_path / "pipeline_manifest.json")
    config.PARTS_CSV.write_text("part_number\nDEMO-1\n", encoding="utf-8")
    config.EMBEDDINGS_NPY.write_bytes(b"mock-embedding")
    config.FAISS_INDEX.write_bytes(b"mock-index")
    config.write_pipeline_manifest(1)
    return tmp_path


@pytest.mark.parametrize("path_name", ["PARTS_CSV", "EMBEDDINGS_NPY", "FAISS_INDEX"])
def test_changed_artifact_with_same_length_requires_rebuild(pipeline_files, path_name):
    path = getattr(config, path_name)
    original = path.read_bytes()
    assert config.pipeline_is_current()
    changed = bytes([original[0] ^ 1]) + original[1:]
    path.write_bytes(changed)
    assert len(changed) == len(original)
    assert config.pipeline_is_current() is False
    path.write_bytes(original)
    assert config.pipeline_is_current()


@pytest.mark.parametrize("invalid_manifest", [[], None, "manifest", 17])
def test_non_object_manifest_is_rejected(pipeline_files, invalid_manifest):
    config.PIPELINE_MANIFEST.write_text(json.dumps(invalid_manifest), encoding="utf-8")
    assert config.pipeline_is_current() is False


def test_invalid_count_and_missing_fingerprints_are_rejected(pipeline_files):
    manifest = json.loads(config.PIPELINE_MANIFEST.read_text(encoding="utf-8"))
    manifest["row_count"] = True
    config.PIPELINE_MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    assert config.pipeline_is_current() is False
    manifest["row_count"] = 1
    manifest.pop("artifact_fingerprints", None)
    config.PIPELINE_MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    assert config.pipeline_is_current() is False


def test_missing_artifact_cannot_publish_new_manifest(pipeline_files):
    old_manifest = config.PIPELINE_MANIFEST.read_bytes()
    config.FAISS_INDEX.unlink()
    with pytest.raises(OSError):
        config.write_pipeline_manifest(1)
    assert config.PIPELINE_MANIFEST.read_bytes() == old_manifest
    assert config.pipeline_is_current() is False


def test_modified_source_and_legacy_schema_require_rebuild(pipeline_files):
    config.SAMPLE_PARTS_CSV.write_text("part_number\nDEMO-2\n", encoding="utf-8")
    assert config.pipeline_is_current() is False
    config.write_pipeline_manifest(1)
    assert config.pipeline_is_current()
    manifest = json.loads(config.PIPELINE_MANIFEST.read_text(encoding="utf-8"))
    manifest["schema_version"] = config.PIPELINE_SCHEMA_VERSION - 1
    config.PIPELINE_MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    assert config.pipeline_is_current() is False


def test_empty_artifact_cannot_publish_new_manifest(pipeline_files):
    old_manifest = config.PIPELINE_MANIFEST.read_bytes()
    config.EMBEDDINGS_NPY.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        config.write_pipeline_manifest(1)
    assert config.PIPELINE_MANIFEST.read_bytes() == old_manifest
    assert config.pipeline_is_current() is False


def test_failed_manifest_replacement_preserves_old_manifest_and_cleans_temp(
    pipeline_files, monkeypatch
):
    old_manifest = config.PIPELINE_MANIFEST.read_bytes()
    config.PARTS_CSV.write_text("part_number\nDEMO-2\n", encoding="utf-8")

    def fail_replace(self, target):
        raise OSError("simulated interrupted publish")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted publish"):
        config.write_pipeline_manifest(1)
    assert config.PIPELINE_MANIFEST.read_bytes() == old_manifest
    assert list(pipeline_files.glob("pipeline_manifest.json.*.tmp")) == []
    assert config.pipeline_is_current() is False


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_row_count_cannot_replace_manifest(pipeline_files, count):
    old_manifest = config.PIPELINE_MANIFEST.read_bytes()
    with pytest.raises(ValueError, match="row count"):
        config.write_pipeline_manifest(count)
    assert config.PIPELINE_MANIFEST.read_bytes() == old_manifest
    assert config.pipeline_is_current()
