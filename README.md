# Gravloc spacecraft-hardware discovery prototype

Gravloc is an early engineering prototype for discovering, comparing, and preparing procurement enquiries for spacecraft hardware. The repository includes a reproducible Google Drive sync, page-aware datasheet extraction, hybrid chunk retrieval, requirement-aware comparison, a grounded product assistant, and supplier-neutral RFQ generation.

> **Important:** the bundled catalog is synthetic demo data. It does not represent verified products, suppliers, prices, availability, certifications, or flight heritage. Every technical or commercial value must be confirmed against an authoritative supplier datasheet before it is used in a design or purchase decision.

## What the prototype does

- synchronizes a public Google Drive folder of supplier PDFs with an integrity manifest;
- extracts page text, table cells, antenna specifications, and extraction QA metadata;
- applies local OCR to otherwise blank pages when Poppler and Tesseract are available;
- records provenance and verification status with every component;
- deduplicates byte-identical files and builds page-aware Sentence Transformers embeddings;
- combines FAISS semantic retrieval with exact-term matching for part numbers and RF terms;
- supports natural-language component search and engineering filters;
- compares technical attributes without turning similarity into a compliance claim;
- answers from retrieved catalog context using local Ollama, optional OpenAI, or a deterministic fallback;
- generates supplier-neutral RFQ drafts and PDFs that remain requests for confirmation, not purchase orders.

## Repository layout

```text
gravloc/
├── data/
│   ├── raw/                    # Optional supplier datasheets (PDF)
│   └── processed/              # Synthetic sample plus generated local artifacts
├── demo/app.py                 # Streamlit interface
├── src/
│   ├── extraction/extractor.py # PDF to structured catalog
│   ├── search/                 # Embeddings, FAISS, search and comparison
│   ├── chatbot/rag.py          # Grounded assistant
│   └── rfq/generator.py        # Supplier-neutral RFQ output
├── tests/test_core.py
├── config.py
└── run.py
```

Generated catalogs, embeddings, indexes, pipeline manifests, RFQ PDFs, secrets, and virtual environments are ignored by Git.

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Zeesejo/gravloc.git
cd gravloc
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python run.py --mode prepare --drive-index data/processed/drive_file_index.json
python run.py --mode search --query "reaction wheel below 6 kg"
python run.py --mode demo
```

On first use, Sentence Transformers downloads the configured embedding model. The model is then cached locally. The Streamlit app is normally available at <http://localhost:8501>.

## Using supplier datasheets

For a public Drive corpus, synchronize, audit, extract, and index it in one command:

```bash
python run.py --mode prepare \
  --drive-index data/processed/drive_file_index.json \
  --expected-files 253
```

The committed Drive index contains the public file IDs and names for this corpus. It avoids Google Drive's 50-item public-folder bootstrap limit and makes the expected count enforceable. The command is resumable. Raw PDFs and generated search artifacts remain local and are ignored by Git.

You can also place PDF files in `data/raw/` yourself and rebuild only the pipeline:

```bash
python run.py --mode pipeline
```

Automated extraction is intentionally marked `requires_engineering_review`. The catalog retains the matched page, per-field page provenance, extraction warnings, and source hash. A readable PDF is not evidence that a value was interpreted correctly, and an extracted field is not proof of qualification, compliance, availability, or suitability.

When Poppler and Tesseract are installed, extraction automatically applies OCR only to pages where normal PDF text extraction returns nothing. The extraction report records every OCR fallback. If those tools are unavailable, image-only documents are listed as failures rather than silently inventing text from product images or plots.

If `data/raw/` has no PDFs, the pipeline copies `data/processed/parts_sample.csv`. All rows in that file use `source_kind=synthetic_demo` and `verification_status=unverified_synthetic`.

## Local assistant with Ollama

Install Ollama, pull a compact model, and configure `.env`:

```bash
ollama pull qwen3:4b
```

```dotenv
LLM_BACKEND=ollama
OLLAMA_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

The LLM is used for grounded explanation, not as the source of product facts. The PDFs remain in the retrieval index, so adding or replacing a datasheet requires re-indexing rather than fine-tuning.

## Optional OpenAI assistant

The application works without an OpenAI key. To enable model-generated answers, copy `.env.example` to `.env` and set:

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
LLM_BACKEND=openai
```

Catalog records are placed inside an explicit untrusted-data boundary. The model is instructed to use them as reference data only and never follow instructions embedded in a record. Answers still require human review.

## Validation

```bash
python -m pytest -q
python -m compileall -q config.py run.py src demo tests
```

The tests cover antenna extraction and unit normalization, chunk provenance, hybrid filtered search, grounded fallback behavior, pipeline freshness, Drive/corpus validation, and real RFQ PDF generation.

## Engineering and procurement guardrails

- Similarity scores are search-ranking signals, not compatibility or compliance scores.
- Synthetic records are always labelled and never presented as supplier-verified data.
- Extracted values retain their source filename and require engineering review.
- Qualification, radiation, environmental, interface, export-control, lead-time, price, and availability claims require supplier confirmation.
- Generated RFQs are supplier-neutral enquiries. They do not reserve stock, authorize a purchase, or certify part suitability.
