# Gravloc spacecraft-hardware discovery prototype

Gravloc is an early engineering prototype for discovering, comparing, and preparing procurement enquiries for spacecraft hardware. The current repository demonstrates a local pipeline for datasheet extraction, semantic search, requirement-aware comparison, a grounded product assistant, and supplier-neutral RFQ generation.

> **Important:** the bundled catalog is synthetic demo data. It does not represent verified products, suppliers, prices, availability, certifications, or flight heritage. Every technical or commercial value must be confirmed against an authoritative supplier datasheet before it is used in a design or purchase decision.

## What the prototype does

- extracts common spacecraft-component fields from uploaded PDF datasheets;
- records provenance and verification status with every component;
- builds local Sentence Transformers embeddings and a FAISS index;
- supports natural-language component search and engineering filters;
- compares technical attributes without turning similarity into a compliance claim;
- answers from retrieved catalog context, with an OpenAI-backed mode when a key is supplied and a deterministic no-key fallback;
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

python run.py --mode pipeline
python run.py --mode search --query "reaction wheel below 6 kg"
python run.py --mode demo
```

On first use, Sentence Transformers downloads the configured embedding model. The model is then cached locally. The Streamlit app is normally available at <http://localhost:8501>.

## Using supplier datasheets

Place PDF files in `data/raw/` and rebuild the pipeline:

```bash
python run.py --mode pipeline
```

Automated extraction is intentionally marked `requires_engineering_review`. A readable PDF is not evidence that the parser interpreted a value correctly, and a field extracted from a datasheet is not automatically proof of qualification, compliance, availability, or suitability.

The PDF price parser accepts a single, explicit USD amount on a `Price` or `Unit Price` line (for example, `USD 1,200.50`, `US$120`, or `120 USD`). Bare amounts, ambiguous dollar signs, non-USD currencies, ranges, lot prices, malformed numbers, and conflicting USD amounts are left unknown. No currency conversion is performed.

If `data/raw/` has no PDFs, the pipeline copies `data/processed/parts_sample.csv`. All rows in that file use `source_kind=synthetic_demo` and `verification_status=unverified_synthetic`.

The pipeline manifest records the source fingerprint, embedding model, and SHA-256 fingerprints of the generated catalog, embeddings, and FAISS index. If a generated file is missing, empty, changed, or associated with an older manifest schema, rebuild with `python run.py --mode pipeline`. Upgrading to manifest schema 4 requires a one-time rebuild so earlier inferred USD amounts are not reused. These checks detect inconsistent cached files; they do not establish supplier authenticity, engineering validity, or suitability for flight.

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

The tests cover extraction, embedding text, filtered search and verification warnings, no-key grounded answers, pipeline freshness, and real RFQ PDF generation.

For CI and contributor checks without downloading a language model, install `python -m pip install -r requirements-test.txt` instead of the full runtime dependencies, then run `python -m pytest -q`. The offline suite includes a real FAISS index round trip using deterministic fixture embeddings. It does not evaluate the production embedding model or require external API credentials.

## Engineering and procurement guardrails

- Similarity scores are search-ranking signals, not compatibility or compliance scores.
- Synthetic records are always labelled and never presented as supplier-verified data.
- Extracted values retain their source filename and require engineering review.
- Qualification, radiation, environmental, interface, export-control, lead-time, price, and availability claims require supplier confirmation.
- Generated RFQs are supplier-neutral enquiries. They do not reserve stock, authorize a purchase, or certify part suitability.
