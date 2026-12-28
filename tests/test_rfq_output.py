"""Regression coverage for independently generated RFQ drafts."""

from src.rfq.generator import generate_rfq_pdf


def test_same_part_rfq_drafts_keep_separate_files(tmp_path):
    part = {"part_number": "DEMO-1", "product_name": "Fixture component"}

    first = generate_rfq_pdf(part, {"name": "First requester"}, tmp_path)
    original = first.read_bytes()
    second = generate_rfq_pdf(part, {"name": "Second requester"}, tmp_path)

    assert first != second
    assert first.parent == second.parent == tmp_path
    assert first.suffix == second.suffix == ".pdf"
    assert first.read_bytes() == original
    assert original.startswith(b"%PDF-")
    assert second.read_bytes().startswith(b"%PDF-")
    assert second.read_bytes() != original
