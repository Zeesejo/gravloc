"""Extract a reviewable spacecraft-component catalog from PDF datasheets."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pdfplumber

from config import DATA_RAW, PARTS_CSV, PART_SCHEMA, SAMPLE_PARTS_CSV

PATTERNS = {
    "part_number": r"(?:Part(?:\s+No\.?|\s+Number|#)|Model)[:\s]+([A-Z0-9][A-Z0-9._/-]{2,39})",
    "product_name": r"(?:Product(?:\s+Name)?|Component(?:\s+Name)?)[:\s]+(.+?)(?:\n|$)",
    "product_type": r"(?:Product\s+Type|Component\s+Type|Type)[:\s]+(.+?)(?:\n|$)",
    "manufacturer": r"(?:Manufacturer|Supplier)[:\s]+(.+?)(?:\n|$)",
    "mass_kg": r"(?:Mass|Weight)[:\s]+([\d.]+)\s*kg",
    "power_w": r"(?:Power(?:\s+Consumption)?|Nominal\s+Power)[:\s]+([\d.]+)\s*W",
    "supply_voltage_v": r"(?:Supply|Input|Bus)\s+Voltage[:\s]+([\d.]+)\s*V",
    "operating_temperature_c": r"(?:Operating\s+Temperature|Temperature\s+Range|Operating\s+Temp)[:\s]+([+\-\d.]+\s*(?:to|–|-)\s*[+\-\d.]+)\s*°?C",
    "radiation_tolerance_krad": r"(?:Radiation(?:\s+Tolerance)?|TID)[:\s]+([\d.]+)\s*krad",
    "qualification_status": r"(?:Qualification(?:\s+Status)?|Heritage)[:\s]+(.+?)(?:\n|$)",
    "certifications": r"(?:Certifications?|Standards?|Compliance)[:\s]+(.+?)(?:\n|$)",
    "lead_time_weeks": r"(?:Lead\s+Time)[:\s]+([\d.]+)\s*weeks?",
    "source_url": r"(?:Datasheet\s+URL|Source\s+URL)[:\s]+(https?://\S+)",
}

# Accept only scalar price lines explicitly denominated in US dollars.
# A bare dollar sign can refer to several currencies; never infer or convert it.
_USD_AMOUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?"
_USD_PRICE_LINE = re.compile(
    rf"[ \t]*(?:Unit[ \t]+Price|Price)(?:[ \t]*:[ \t]*|[ \t]+)"
    rf"(?:(?:USD[ \t]+|US\$[ \t]*)(?P<prefix>{_USD_AMOUNT})|"
    rf"(?P<suffix>{_USD_AMOUNT})[ \t]+USD)[ \t]*",
    re.IGNORECASE,
)

PRODUCT_TYPE_KEYWORDS = {
    "reaction wheel": ("reaction wheel", "momentum wheel"),
    "star tracker": ("star tracker", "stellar sensor"),
    "attitude determination and control": ("adcs", "attitude determination"),
    "flight computer": ("flight computer", "onboard computer", "on-board computer"),
    "transceiver": ("transceiver", "telemetry tracking and command", "tt&c"),
    "power system": ("power distribution", "pdu", "electrical power system"),
    "battery": ("battery module", "lithium-ion battery", "spacecraft battery"),
    "propulsion": ("thruster", "propulsion", "propellant"),
    "thermal control": ("heater controller", "thermal control", "radiator"),
}

NUMERIC_FIELDS = {
    "mass_kg",
    "power_w",
    "supply_voltage_v",
    "radiation_tolerance_krad",
    "lead_time_weeks",
}


def _infer_product_type(text: str) -> str:
    text_lower = text.lower()
    for product_type, keywords in PRODUCT_TYPE_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            return product_type
    return "unknown"


def _extract_usd_price(text: str) -> float | None:
    """Return one explicit USD amount, or unknown when the price is ambiguous."""
    amounts = set()
    for line in text.splitlines():
        match = _USD_PRICE_LINE.fullmatch(line)
        if match:
            amount = match.group("prefix") or match.group("suffix")
            amounts.add(Decimal(amount.replace(",", "")))

    if len(amounts) != 1:
        return None
    price = float(amounts.pop())
    return price if math.isfinite(price) else None


def _extract_with_regex(text: str) -> dict:
    """Extract literal fields; no field is treated as verified automatically."""
    record = {}
    for field, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        value = match.group(1).strip().rstrip(".,") if match else None
        if field in NUMERIC_FIELDS and value is not None:
            try:
                value = float(value.replace(",", ""))
            except ValueError:
                value = None
        record[field] = value
    record["unit_price_usd"] = _extract_usd_price(text)
    return record


def extract_pdf(pdf_path: Path) -> dict | None:
    """Extract one PDF and retain explicit provenance and review status."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            full_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as exc:
        print(f"  Warning: could not read {pdf_path.name}: {exc}")
        return None

    if not full_text.strip():
        print(f"  Warning: no extractable text in {pdf_path.name}")
        return None

    record = _extract_with_regex(full_text)
    if not record.get("product_type"):
        record["product_type"] = _infer_product_type(full_text)
    record.update(
        {
            "datasheet_source": pdf_path.name,
            "source_kind": "uploaded_datasheet",
            "verification_status": "requires_engineering_review",
            "description": full_text[:4000].strip(),
        }
    )
    for key in PART_SCHEMA:
        record.setdefault(key, None)
    return record


def _load_synthetic_sample() -> pd.DataFrame:
    if not SAMPLE_PARTS_CSV.exists():
        return pd.DataFrame(columns=PART_SCHEMA)
    frame = pd.read_csv(SAMPLE_PARTS_CSV)
    for field in PART_SCHEMA:
        if field not in frame:
            frame[field] = None
    frame["source_kind"] = "synthetic_demo"
    frame["verification_status"] = "unverified_synthetic"
    return frame[PART_SCHEMA]


def run_extraction(input_dir: Path | None = None) -> pd.DataFrame:
    """Extract sorted PDFs, or load the clearly labelled synthetic catalog."""
    input_dir = Path(input_dir or DATA_RAW)
    pdf_files = sorted(input_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"  No PDFs found in {input_dir}. Using labelled synthetic demo data.")
        frame = _load_synthetic_sample()
    else:
        records = []
        for pdf_path in pdf_files:
            record = extract_pdf(pdf_path)
            if record:
                records.append(record)
        frame = pd.DataFrame(records, columns=PART_SCHEMA)

    frame.to_csv(PARTS_CSV, index=False)
    print(f"  Saved {len(frame)} records to {PARTS_CSV}")
    return frame


if __name__ == "__main__":
    print(run_extraction().to_string(index=False))
