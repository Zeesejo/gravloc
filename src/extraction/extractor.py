"""Extract a reviewable, page-aware catalog from supplier PDF datasheets."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber

from config import (
    DATA_RAW,
    DRIVE_FILE_INDEX,
    EXTRACTION_REPORT,
    PARTS_CSV,
    PART_SCHEMA,
    SAMPLE_PARTS_CSV,
)

PATTERNS = {
    "part_number": r"(?:Part(?:\s+No\.?|\s+Number|#)|Model)\s*[:#=]?\s*([A-Z0-9][A-Z0-9._/-]{2,39})",
    "product_name": r"(?:Product(?:\s+Name)?|Component(?:\s+Name)?)\s*[:=]\s*(.+?)(?:\n|$)",
    "product_type": r"(?m)^(?:Product\s+Type|Component\s+Type)\s*[:=]\s*(.+?)(?:\n|$)",
    "manufacturer": r"(?:Manufacturer|Supplier)\s*[:=]\s*(.+?)(?:\n|$)",
    "power_w": r"(?:Power(?:\s+Consumption)?|Nominal\s+Power)\s*[:=]?\s*([\d.]+)\s*W\b",
    "supply_voltage_v": r"(?:Supply|Input|Bus)\s+Voltage\s*[:=]?\s*([\d.]+)\s*V\b",
    "operating_temperature_c": r"(?:Operating\s+Temperature|Temperature\s+Range|Operating\s+Temp)\s*[:=]?\s*([+\-\d.]+\s*(?:to|\u2013|-)\s*[+\-\d.]+)\s*(?:deg(?:rees?)?\s*)?C\b",
    "radiation_tolerance_krad": r"(?:Radiation(?:\s+Tolerance)?|TID)\s*[:=]?\s*([\d.]+)\s*krad\b",
    "qualification_status": r"(?:Qualification(?:\s+Status)?|Heritage)\s*[:=]\s*(.+?)(?:\n|$)",
    "certifications": r"(?:Certifications?|Standards?|Compliance)\s*[:=]\s*(.+?)(?:\n|$)",
    "lead_time_weeks": r"Lead\s+Time\s*[:=]?\s*([\d.]+)\s*weeks?",
    "unit_price_usd": r"(?:Unit\s+Price|Price)\s*[:=]?\s*(?:USD|US\$|\$)?\s*([\d,.]+)",
    "source_url": r"(?:Datasheet\s+URL|Source\s+URL)\s*[:=]\s*(https?://\S+)",
}

PRODUCT_TYPE_KEYWORDS = {
    "patch antenna": ("patch antenna", "microstrip antenna"),
    "horn antenna": ("horn antenna", "corrugated horn"),
    "helical antenna": ("helical antenna", "helix antenna"),
    "reflector antenna": ("reflector antenna", "cassegrain reflector"),
    "deployable antenna": ("deployable antenna", "unfurlable antenna"),
    "gnss antenna": ("gnss antenna", "gps antenna", "galileo antenna"),
    "antenna array": ("antenna array", "array antenna"),
    "antenna feed": ("antenna feed", "band feed"),
    "antenna": ("antenna", "aerial"),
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
    "power_w",
    "supply_voltage_v",
    "radiation_tolerance_krad",
    "lead_time_weeks",
    "unit_price_usd",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: str) -> float | None:
    try:
        return float(value.replace(",", "").strip())
    except (AttributeError, ValueError):
        return None


def _infer_product_type(text: str) -> str:
    text_lower = text.lower()
    for product_type, keywords in PRODUCT_TYPE_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            return product_type
    return "unknown"


def _extract_mass_kg(text: str) -> float | None:
    match = re.search(
        r"(?:Mass|Weight)\s*[:=]?\s*([\d.]+)\s*(kg|g|grams?|lb|lbs)\b",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = _number(match.group(1))
    if value is None:
        return None
    unit = match.group(2).lower()
    if unit in {"g", "gram", "grams"}:
        return value / 1000.0
    if unit in {"lb", "lbs"}:
        return value * 0.45359237
    return value


def _frequency_to_ghz(value: str, unit: str) -> float | None:
    number = _number(value)
    if number is None:
        return None
    return number / 1000.0 if unit.lower() == "mhz" else number


def _extract_frequency_range(text: str) -> tuple[float | None, float | None]:
    range_match = re.search(
        r"(?:Frequency(?:\s+(?:Range|Band))?|Operating\s+Frequency|Bandwidth)"
        r"\s*[:=]?\s*([\d.]+)\s*(MHz|GHz)?\s*(?:to|\u2013|-)\s*"
        r"([\d.]+)\s*(MHz|GHz)\b",
        text,
        re.IGNORECASE,
    )
    if range_match:
        unit_2 = range_match.group(4)
        unit_1 = range_match.group(2) or unit_2
        low = _frequency_to_ghz(range_match.group(1), unit_1)
        high = _frequency_to_ghz(range_match.group(3), unit_2)
        if low is not None and high is not None:
            return (min(low, high), max(low, high))

    single_match = re.search(
        r"(?:Center|Centre|Operating|Nominal)?\s*Frequency\s*[:=]?\s*"
        r"([\d.]+)\s*(MHz|GHz)\b",
        text,
        re.IGNORECASE,
    )
    if single_match:
        value = _frequency_to_ghz(single_match.group(1), single_match.group(2))
        return value, value
    return None, None


def _extract_antenna_fields(text: str) -> dict[str, Any]:
    frequency_min, frequency_max = _extract_frequency_range(text)
    gain_match = re.search(
        r"(?:Peak\s+|Typical\s+|Nominal\s+)?Gain\s*[:=]?\s*"
        r"(?:>=|>|up\s+to)?\s*([+\-]?[\d.]+)\s*dBi\b",
        text,
        re.IGNORECASE,
    )
    impedance_match = re.search(
        r"(?:Impedance|Input\s+Impedance)\s*[:=]?\s*([\d.]+)\s*(?:ohm|ohms|Omega|\u03a9)",
        text,
        re.IGNORECASE,
    )
    vswr_match = re.search(
        r"VSWR\s*[:=]?\s*(?:<=|<|max\.?\s*)?\s*([\d.]+)(?:\s*:\s*1)?",
        text,
        re.IGNORECASE,
    )
    connector_match = re.search(
        r"(?:RF\s+Connector|Connector|RF\s+Interface)\s*[:=]\s*([^\n|]{2,60})",
        text,
        re.IGNORECASE,
    )
    dimensions_match = re.search(
        r"(?:Dimensions?|Size)\s*[:=]?\s*"
        r"([\d.]+\s*[xX]\s*[\d.]+(?:\s*[xX]\s*[\d.]+)?\s*mm)\b",
        text,
        re.IGNORECASE,
    )

    lower = text.lower()
    polarization = None
    if "dual circular" in lower or ("rhcp" in lower and "lhcp" in lower):
        polarization = "dual circular (RHCP/LHCP)"
    elif "rhcp" in lower or "right hand circular" in lower:
        polarization = "RHCP"
    elif "lhcp" in lower or "left hand circular" in lower:
        polarization = "LHCP"
    elif "circular polarization" in lower or "circularly polarized" in lower:
        polarization = "circular"
    elif "linear polarization" in lower or "linearly polarized" in lower:
        polarization = "linear"

    return {
        "frequency_min_ghz": frequency_min,
        "frequency_max_ghz": frequency_max,
        "gain_dbi": _number(gain_match.group(1)) if gain_match else None,
        "polarization": polarization,
        "impedance_ohm": _number(impedance_match.group(1)) if impedance_match else None,
        "vswr_max": _number(vswr_match.group(1)) if vswr_match else None,
        "connector": connector_match.group(1).strip().rstrip(".,") if connector_match else None,
        "dimensions_mm": dimensions_match.group(1).strip() if dimensions_match else None,
    }


def _extract_with_regex(text: str) -> dict[str, Any]:
    """Extract literal fields; no field is treated as verified automatically."""
    record: dict[str, Any] = {}
    for field, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        value = match.group(1).strip().rstrip(".,") if match else None
        if field in NUMERIC_FIELDS and value is not None:
            value = _number(value)
        record[field] = value
    record["mass_kg"] = _extract_mass_kg(text)
    record.update(_extract_antenna_fields(text))
    return record


def _name_from_filename(path: Path) -> str:
    name = re.sub(r"(?i)(?:[-_ ]?datasheet)$", "", path.stem)
    name = re.sub(r"[_-]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def _part_number_from_filename(path: Path) -> str | None:
    prefix = re.split(r"\s+-\s+", path.stem, maxsplit=1)[0].strip()
    if len(prefix) <= 30 and re.search(r"[A-Za-z]", prefix) and re.search(r"\d", prefix):
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", prefix):
            return prefix
    return None


def _field_sources(record: dict[str, Any], page_texts: list[str]) -> dict[str, int]:
    sources: dict[str, int] = {}
    for page_number, page_text in enumerate(page_texts, 1):
        page_values = _extract_with_regex(page_text)
        for field, value in page_values.items():
            if field not in sources and value is not None and record.get(field) == value:
                sources[field] = page_number
    return sources


def _ocr_pdf_page(pdf_path: Path, page_number: int) -> str:
    """OCR one page when both Poppler and Tesseract are available locally."""
    pdftoppm = shutil.which("pdftoppm")
    tesseract = shutil.which("tesseract")
    if not pdftoppm or not tesseract:
        return ""
    try:
        with tempfile.TemporaryDirectory(prefix="gravloc-ocr-") as directory:
            image_prefix = Path(directory) / "page"
            subprocess.run(
                [
                    pdftoppm,
                    "-f",
                    str(page_number),
                    "-l",
                    str(page_number),
                    "-singlefile",
                    "-png",
                    "-r",
                    "180",
                    str(pdf_path),
                    str(image_prefix),
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            result = subprocess.run(
                [tesseract, str(image_prefix.with_suffix(".png")), "stdout", "-l", "eng"],
                check=True,
                capture_output=True,
                text=True,
                timeout=90,
            )
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def extract_pdf(pdf_path: Path) -> dict[str, Any] | None:
    """Extract one PDF with page markers, table text, provenance, and QA flags."""
    warnings: list[str] = []
    page_texts: list[str] = []
    page_sections: list[str] = []
    table_count = 0
    image_count = 0

    try:
        digest = _sha256(pdf_path)
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, 1):
                text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
                table_lines: list[str] = []
                try:
                    for table in page.extract_tables() or []:
                        table_count += 1
                        for row in table or []:
                            cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
                            if any(cells):
                                table_lines.append(" | ".join(cells))
                except Exception as exc:
                    warnings.append(f"page {page_number}: table extraction {type(exc).__name__}")
                image_count += len(page.images or [])
                combined = "\n".join(part for part in (text, "\n".join(table_lines)) if part)
                page_texts.append(combined)
                page_sections.append(f"[Page {page_number}]\n{combined}".strip())
    except Exception as exc:
        print(f"  Warning: could not read {pdf_path.name}: {exc}")
        return None

    for page_index, page_text in enumerate(page_texts):
        if page_text.strip():
            continue
        ocr_text = _ocr_pdf_page(pdf_path, page_index + 1)
        if ocr_text:
            page_texts[page_index] = ocr_text
            page_sections[page_index] = f"[Page {page_index + 1}]\n{ocr_text}"
            warnings.append(f"page {page_index + 1}: OCR fallback applied")

    text_page_count = sum(bool(text.strip()) for text in page_texts)
    if text_page_count == 0:
        print(f"  Warning: no extractable text in {pdf_path.name}")
        return None
    if text_page_count < page_count:
        warnings.append(f"{page_count - text_page_count} page(s) have no extractable text")

    full_text = "\n\n".join(page_sections)
    record = _extract_with_regex(full_text)
    if not record.get("product_type"):
        record["product_type"] = _infer_product_type(full_text + " " + pdf_path.stem)
    if not record.get("product_name"):
        record["product_name"] = _name_from_filename(pdf_path)
        warnings.append("product name inferred from filename")
    if not record.get("part_number"):
        record["part_number"] = _part_number_from_filename(pdf_path)
        if record["part_number"] is None:
            warnings.append("supplier part number not found")

    record.update(
        {
            "catalog_id": f"DOC-{digest[:12].upper()}",
            "datasheet_source": pdf_path.name,
            "source_kind": "uploaded_datasheet",
            "verification_status": "requires_engineering_review",
            "page_count": page_count,
            "text_page_count": text_page_count,
            "table_count": table_count,
            "image_count": image_count,
            "source_sha256": digest,
            "duplicate_sources": "",
            "field_sources_json": json.dumps(_field_sources(record, page_texts), sort_keys=True),
            "extraction_warnings": "; ".join(warnings),
            "description": re.sub(r"\s+", " ", full_text)[:4000].strip(),
            "content": full_text,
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
    frame["catalog_id"] = frame["catalog_id"].fillna(frame["part_number"])
    frame["source_kind"] = "synthetic_demo"
    frame["verification_status"] = "unverified_synthetic"
    return frame[PART_SCHEMA]


def _write_report(payload: dict[str, Any]) -> None:
    temporary = EXTRACTION_REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(EXTRACTION_REPORT)


def _drive_source_urls() -> dict[str, str]:
    if not DRIVE_FILE_INDEX.exists():
        return {}
    try:
        payload = json.loads(DRIVE_FILE_INDEX.read_text(encoding="utf-8"))
        return {
            str(item["name"]): f"https://drive.google.com/file/d/{item['id']}/view"
            for item in payload.get("files", [])
            if item.get("name") and item.get("id")
        }
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def run_extraction(input_dir: Path | None = None) -> pd.DataFrame:
    """Extract PDFs, deduplicate identical bytes, and write an auditable catalog."""
    input_dir = Path(input_dir or DATA_RAW)
    pdf_files = sorted(input_dir.rglob("*.pdf"))
    failures: list[str] = []
    duplicates: dict[str, list[str]] = {}
    drive_urls = _drive_source_urls()

    if not pdf_files:
        print(f"  No PDFs found in {input_dir}. Using labelled synthetic demo data.")
        frame = _load_synthetic_sample()
    else:
        records_by_hash: dict[str, dict[str, Any]] = {}
        for pdf_path in pdf_files:
            record = extract_pdf(pdf_path)
            if not record:
                failures.append(pdf_path.name)
                continue
            if not record.get("source_url"):
                record["source_url"] = drive_urls.get(pdf_path.name)
            digest = str(record["source_sha256"])
            if digest in records_by_hash:
                existing = records_by_hash[digest]
                names = duplicates.setdefault(digest, [str(existing["datasheet_source"])])
                names.append(pdf_path.name)
                existing["duplicate_sources"] = "; ".join(names[1:])
                continue
            records_by_hash[digest] = record
        frame = pd.DataFrame(list(records_by_hash.values()), columns=PART_SCHEMA)

    temporary = PARTS_CSV.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(PARTS_CSV)
    _write_report(
        {
            "input_pdf_count": len(pdf_files),
            "catalog_row_count": len(frame),
            "failed_files": failures,
            "duplicate_groups": list(duplicates.values()),
            "rows_with_warnings": int(
                frame.get("extraction_warnings", pd.Series(dtype=str)).fillna("").ne("").sum()
            ),
        }
    )
    print(f"  Saved {len(frame)} records to {PARTS_CSV}")
    return frame


if __name__ == "__main__":
    print(run_extraction().to_string(index=False))
