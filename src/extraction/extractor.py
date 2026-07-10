"""
Datasheet Extraction Pipeline
================================
Reads PDFs from data/raw/ and extracts structured fields using:
  - pdfplumber for text extraction
  - regex patterns for known Gravloc field formats
  - spaCy NER for fallback field extraction

Outputs: data/processed/parts.csv
"""
import re
import pandas as pd
import pdfplumber
import spacy
from pathlib import Path
from tqdm import tqdm
from config import DATA_RAW, DATA_PROCESSED, PARTS_CSV, PART_SCHEMA

# ── Regex patterns for Gravloc datasheet fields ────────────────────────────
PATTERNS = {
    "part_number":           r"(?:Part(?:\s+No\.?|\s+Number|#)[:\s]+)([A-Z0-9\-]{4,20})",
    "product_name":          r"(?:Product(?:\s+Name)?[:\s]+)(.+?)(?:\n|$)",
    "rated_load_kn":         r"(?:Rated\s+Load|Working\s+Load)[:\s]+([\d.]+)\s*kN",
    "flange_size_mm":        r"(?:Flange\s+(?:Size|Diameter)|DN)[:\s]+([\d.]+)\s*(?:mm)?",
    "operating_pressure_bar":r"(?:Operating|Working|Max)\s+Pressure[:\s]+([\d.]+)\s*bar",
    "temperature_range_c":   r"(?:Temp(?:erature)?\s+Range|Operating\s+Temp)[:\s]+([-\d]+\s*to\s*[-\d]+)\s*[°]?C",
    "material":              r"(?:Material|Body\s+Material)[:\s]+(.+?)(?:\n|$)",
    "certifications":        r"(?:Cert(?:ification)?s?|Approvals?)[:\s]+(.+?)(?:\n|$)",
    "weight_kg":             r"(?:Weight|Mass)[:\s]+([\d.]+)\s*kg",
    "product_type":          r"(?:Product\s+Type|Type)[:\s]+(.+?)(?:\n|$)",
}

PRODUCT_TYPE_KEYWORDS = {
    "tilt valve": ["tilt valve", "tilt-valve"],
    "seismic valve": ["seismic", "earthquake valve"],
    "coupler": ["coupler", "quick hitch", "quick-hitch"],
    "emergency release valve": ["emergency release", "emergency valve"],
    "excavator stability valve": ["stability valve", "stabilizer valve", "outrigger valve"],
}


def _infer_product_type(text: str) -> str:
    text_lower = text.lower()
    for ptype, keywords in PRODUCT_TYPE_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return ptype
    return "unknown"


def _extract_with_regex(text: str) -> dict:
    result = {}
    for field, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        result[field] = match.group(1).strip() if match else None
    return result


def _extract_with_spacy(text: str, nlp) -> dict:
    """Fallback: use spaCy NER to pick up values regex missed."""
    doc = nlp(text[:5000])  # limit for speed
    ents = {ent.label_: ent.text for ent in doc.ents}
    return {
        "material": ents.get("PRODUCT"),
        "certifications": ents.get("ORG"),
    }


def extract_pdf(pdf_path: Path, nlp) -> dict:
    """Extract one PDF into a parts dict."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            full_text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            )
    except Exception as e:
        print(f"  Warning: could not read {pdf_path.name}: {e}")
        return None

    record = _extract_with_regex(full_text)

    # Fallback for missing fields
    if not record.get("product_type"):
        record["product_type"] = _infer_product_type(full_text)

    spacy_extras = _extract_with_spacy(full_text, nlp)
    for field, val in spacy_extras.items():
        if not record.get(field) and val:
            record[field] = val

    # Store full text as description for RAG
    record["description"] = full_text[:2000].strip()
    record["datasheet_source"] = pdf_path.name

    # Ensure all schema keys exist
    for key in PART_SCHEMA:
        record.setdefault(key, None)

    return record


def run_extraction(input_dir: Path = None) -> pd.DataFrame:
    """Run extraction on all PDFs in data/raw/. Returns DataFrame."""
    input_dir = input_dir or DATA_RAW
    pdf_files = list(input_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"  No PDFs found in {input_dir}. Loading sample data instead.")
        sample_csv = DATA_PROCESSED / "parts_sample.csv"
        if sample_csv.exists():
            df = pd.read_csv(sample_csv)
            df.to_csv(PARTS_CSV, index=False)
            return df
        return pd.DataFrame(columns=PART_SCHEMA)

    print(f"  Loading spaCy model...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("  spaCy model not found. Run: python -m spacy download en_core_web_sm")
        nlp = spacy.blank("en")

    records = []
    for pdf_path in tqdm(pdf_files, desc="Extracting PDFs"):
        record = extract_pdf(pdf_path, nlp)
        if record:
            records.append(record)

    df = pd.DataFrame(records, columns=PART_SCHEMA)
    df.to_csv(PARTS_CSV, index=False)
    print(f"  Saved {len(df)} parts to {PARTS_CSV}")
    return df


if __name__ == "__main__":
    df = run_extraction()
    print(df.to_string())
