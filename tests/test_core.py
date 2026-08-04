from __future__ import annotations

import json

import numpy as np
import pandas as pd


def test_extractor_reads_spacecraft_fields_and_marks_type():
    from src.extraction.extractor import _extract_with_regex, _infer_product_type

    text = """Product Name: Orbital Computer
Part Number: FC-900
Manufacturer: Example Supplier
Mass: 1.8 kg
Power Consumption: 24 W
Radiation Tolerance: 50 krad
This flight computer is intended for spacecraft command and data handling.
"""
    record = _extract_with_regex(text)
    assert record["part_number"] == "FC-900"
    assert record["mass_kg"] == 1.8
    assert record["power_w"] == 24.0
    assert record["radiation_tolerance_krad"] == 50.0
    assert _infer_product_type(text) == "flight computer"


def test_embedding_text_uses_labels_and_omits_nan():
    from src.search.embedder import build_text_for_embedding

    row = pd.Series(
        {
            "product_name": "Demo Star Tracker",
            "product_type": "star tracker",
            "mass_kg": 2.1,
            "power_w": np.nan,
            "description": "Optical attitude sensor",
        }
    )
    text = build_text_for_embedding(row)
    assert "component type: star tracker" in text
    assert "mass kg: 2.1" in text
    assert "nan" not in text.lower()


def test_search_applies_filters_and_preserves_verification_warning(monkeypatch):
    from src.search import searcher

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            assert normalize_embeddings is True
            return np.array([[1.0, 0.0]], dtype="float32")

    class FakeIndex:
        ntotal = 2

        def search(self, vector, count):
            assert count == 2
            return (
                np.array([[0.91, 0.82]], dtype="float32"),
                np.array([[0, 1]], dtype="int64"),
            )

    monkeypatch.setattr(searcher, "_model", FakeModel())
    monkeypatch.setattr(searcher, "_index", FakeIndex())
    monkeypatch.setattr(
        searcher,
        "_df",
        pd.DataFrame(
            [
                {
                    "part_number": "DEMO-1",
                    "product_name": "Light wheel",
                    "product_type": "reaction wheel",
                    "mass_kg": 5.0,
                    "verification_status": "unverified_synthetic",
                },
                {
                    "part_number": "DEMO-2",
                    "product_name": "Heavy wheel",
                    "product_type": "reaction wheel",
                    "mass_kg": 9.0,
                    "verification_status": "supplier_verified",
                },
            ]
        ),
    )

    results = searcher.search("reaction wheel", top_k=10, filters={"max_mass_kg": 6})
    assert [result["part_number"] for result in results] == ["DEMO-1"]
    assert results[0]["requires_engineering_review"] is True
    assert results[0]["match_status"].startswith("UNVERIFIED")


def test_no_key_chatbot_uses_grounded_fallback(monkeypatch):
    from src.chatbot import rag

    monkeypatch.setattr(rag, "OPENAI_API_KEY", "")
    monkeypatch.setattr(rag, "LLM_BACKEND", "openai")
    monkeypatch.setattr(
        rag,
        "search",
        lambda query, top_k: [
            {
                "part_number": "DEMO-ADCS-001",
                "product_name": "Synthetic Reaction Wheel",
                "mass_kg": 5.4,
                "power_w": 45,
                "radiation_tolerance_krad": 20,
                "datasheet_source": "synthetic_demo_catalog_v1.csv",
                "verification_status": "unverified_synthetic",
                "score": 0.8,
            }
        ],
    )

    answer = rag.GravlocChatbot().chat("What reaction wheel is available?")
    assert "DEMO-ADCS-001" in answer
    assert "synthetic_demo_catalog_v1.csv" in answer
    assert "unverified_synthetic" in answer
    assert "ENGINEERING REVIEW REQUIRED" in answer


def test_pipeline_manifest_rejects_changed_source(monkeypatch, tmp_path):
    import config

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()
    sample = processed_dir / "parts_sample.csv"
    sample.write_text("part_number\nDEMO-1\n", encoding="utf-8")

    monkeypatch.setattr(config, "DATA_RAW", raw_dir)
    monkeypatch.setattr(config, "SAMPLE_PARTS_CSV", sample)
    monkeypatch.setattr(config, "PARTS_CSV", processed_dir / "parts.csv")
    monkeypatch.setattr(config, "EMBEDDINGS_NPY", processed_dir / "embeddings.npy")
    monkeypatch.setattr(config, "FAISS_INDEX", processed_dir / "faiss.index")
    monkeypatch.setattr(config, "PIPELINE_MANIFEST", processed_dir / "pipeline_manifest.json")

    config.PARTS_CSV.write_text("part_number\nDEMO-1\n", encoding="utf-8")
    config.EMBEDDINGS_NPY.write_bytes(b"embeddings")
    config.FAISS_INDEX.write_bytes(b"index")
    config.write_pipeline_manifest(1)
    assert config.pipeline_is_current() is True

    sample.write_text("part_number\nDEMO-2\n", encoding="utf-8")
    assert config.pipeline_is_current() is False
    manifest = json.loads(config.PIPELINE_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == config.PIPELINE_SCHEMA_VERSION


def test_rfq_pdf_generation_and_supplier_neutral_email(tmp_path):
    from src.rfq.generator import generate_rfq_email, generate_rfq_pdf

    part = {
        "part_number": "../../DEMO PROP 1",
        "product_name": "Synthetic µ-Propulsion Module",
        "product_type": "propulsion",
        "manufacturer": "Synthetic Demo Supplier",
        "mass_kg": 7.9,
        "power_w": 55,
        "supply_voltage_v": 28,
        "operating_temperature_c": "5 to 50",
        "radiation_tolerance_krad": 20,
        "qualification_status": "Synthetic example - not qualified",
        "datasheet_source": "synthetic_demo_catalog_v1.csv",
        "source_kind": "synthetic_demo",
        "verification_status": "unverified_synthetic",
    }
    customer = {
        "name": "Test Engineer Δ",
        "company": "Orbital Systems",
        "email": "engineer@example.com",
        "quantity": 2,
        "mission_application": "technology demonstrator",
        "notes": "Confirm interfaces and qualification evidence.",
    }

    path = generate_rfq_pdf(part, customer, output_dir=tmp_path)
    assert path.parent == tmp_path
    assert path.exists() and path.stat().st_size > 500
    assert ".." not in path.name

    email = generate_rfq_email(part, customer)
    assert "Dear Supplier or Distributor" in email
    assert "does not constitute a purchase order" in email
    assert "Gravloc Sales Team" not in email
    assert "unverified_synthetic" in email
