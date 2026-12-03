"""
config.py
----------
Centralized configuration for the AI-Powered Government Knowledge Repository.
All paths, model names, and tunable constants live here so nothing is
hardcoded deep inside pipeline logic. Change behavior by editing ONE file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  

# ---------- Base paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent          # project root
DATA_DIR = BASE_DIR / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Ensure required directories exist at startup
RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ---------- LLM (Ollama - local, free) ----------
# Requires the Ollama app running locally and the model pulled via:
#   ollama pull llama3.2
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ---------- LLM (Claude) - kept for easy switch-back later ----------
# Only used if you restore the Claude implementation in llm_client.py.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = "claude-sonnet-4-6"          # main generation model
LLM_MAX_TOKENS = 1024
LLM_TEMPERATURE = 0.0                     # deterministic, factual answers only

# ---------- Embeddings ----------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # local, free, 384-dim, fast

# ---------- Chunking ----------
CHUNK_SIZE = 1200          # characters per chunk (roughly ~150-200 words)
CHUNK_OVERLAP = 300       # overlap so context isn't lost at chunk boundaries

# ---------- Retrieval ----------
TOP_K_RESULTS = 5         # number of chunks retrieved per query
CHROMA_COLLECTION_NAME = "govt_documents"

# ---------- OCR ----------
OCR_DPI = 300              # image resolution for scanned page rendering
# If a native-text page yields fewer than this many characters,
# we treat it as a scanned/image page and fall back to OCR.
MIN_TEXT_LENGTH_FOR_NATIVE = 30

# ---------- Safety ----------
MAX_UPLOAD_SIZE_MB = 50
ALLOWED_EXTENSIONS = {".pdf"}
