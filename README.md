# Gravloc AI Pipeline

AI-powered product discovery, semantic search, RAG chatbot, and RFQ automation for Gravloc mechanical safety valves and couplers.

## Architecture

```
gravloc/
├── data/                    # Raw datasheets (PDFs) and outputs
│   ├── raw/                 # Drop your PDFs here
│   └── processed/           # Auto-generated structured CSV
├── src/
│   ├── extraction/          # PDF → structured data
│   ├── search/              # Embeddings + vector search
│   ├── chatbot/             # RAG chatbot
│   └── rfq/                 # RFQ generation
├── demo/                    # Minimal Streamlit demo app
├── requirements.txt
├── config.py
└── run.py                   # Entry point
```

## Quickstart

```bash
# 1. Clone
git clone https://github.com/Zeesejo/gravloc.git
cd gravloc

# 2. Install
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Add your PDFs
cp your_datasheets/*.pdf data/raw/

# 4. Run full pipeline
python run.py --mode pipeline

# 5. Launch demo
python run.py --mode demo
```

## Pipeline Stages

| Stage | Script | Output |
|-------|--------|--------|
| 1. Extract | `src/extraction/extractor.py` | `data/processed/parts.csv` |
| 2. Embed | `src/search/embedder.py` | `data/processed/embeddings.npy` |
| 3. Index | `src/search/index.py` | In-memory / Pinecone index |
| 4. Search | `src/search/searcher.py` | Ranked results |
| 5. RAG | `src/chatbot/rag.py` | Grounded answers |
| 6. RFQ | `src/rfq/generator.py` | PDF / email draft |

## Configuration

Copy `.env.example` to `.env` and fill in your keys:

```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...        # optional, uses local FAISS by default
PINECONE_ENV=us-east-1
```

## Running the Demo

```bash
python run.py --mode demo
# Opens Streamlit at http://localhost:8501
```

The demo includes:
- Semantic product search
- RAG chatbot (answers grounded in datasheets)
- RFQ generator (prefilled PDF/email)

## Safety Rules (Non-Negotiable)

- All chatbot answers cite the source datasheet field + confidence score
- No hard safety claims without `[VERIFY WITH GRAVLOC ENGINEERING]` tag
- For safety-critical parts (excavator stability valves, emergency release), always append human-verification prompt

## Tech Stack

- **Extraction**: `pdfplumber`, `tabula-py`, `spaCy` NER
- **Embeddings**: `sentence-transformers` (free, local)
- **Vector search**: `FAISS` (local) or `Pinecone` (managed)
- **LLM/RAG**: OpenAI GPT-4o or local `llama.cpp`
- **UI**: Streamlit
- **RFQ**: `fpdf2`
