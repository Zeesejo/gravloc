"""Central configuration for the Gravloc AI pipeline."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
ROOT_DIR = Path(__file__).parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

PARTS_CSV = DATA_PROCESSED / "parts.csv"
EMBEDDINGS_NPY = DATA_PROCESSED / "embeddings.npy"
FAISS_INDEX = DATA_PROCESSED / "faiss.index"

# --- Embedding model ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM = 384  # matches all-MiniLM-L6-v2

# --- LLM ---
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai")  # 'openai' or 'local'
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o"

# --- Pinecone (optional) ---
USE_PINECONE = bool(os.getenv("PINECONE_API_KEY", ""))
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENV = os.getenv("PINECONE_ENV", "us-east-1")
PINECONE_INDEX = os.getenv("PINECONE_INDEX_NAME", "gravloc-parts")

# --- Extraction schema ---
# These are the fields we extract from every datasheet
PART_SCHEMA = [
    "part_number",
    "product_name",
    "product_type",       # valve / coupler / stabilizer / etc.
    "rated_load_kn",
    "flange_size_mm",
    "operating_pressure_bar",
    "temperature_range_c",
    "material",
    "certifications",
    "weight_kg",
    "datasheet_source",
    "description",        # full text for RAG
]

# --- Safety-critical types (always add human-verification prompt) ---
SAFETY_CRITICAL_TYPES = [
    "emergency release valve",
    "excavator stability valve",
    "tilt valve",
    "seismic valve",
]

# --- RFQ template ---
RFQ_TEMPLATE = ROOT_DIR / "src" / "rfq" / "rfq_template.html"
