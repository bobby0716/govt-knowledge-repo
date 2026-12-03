# AI-Powered Government Knowledge Repository

A working **prototype** that turns uploaded government documents (orders, circulars,
notifications, policies, manuals) into a searchable, conversational knowledge base.
Officers ask questions in plain language; the system answers **only from the uploaded
documents** and shows **verifiable citations** (document name, page number, excerpt).

Built for the UKIS Hackathon 2026. Status: local prototype, not deployed, not yet piloted with real users.

## How it works

```
PDF upload -> text extraction (OCR fallback for scans) -> page-tagged chunking
           -> embeddings -> ChromaDB
Question   -> embed query -> top-K chunks -> grounded prompt -> local LLM (Ollama)
           -> answer + citations resolved from stored metadata
```

- **PyMuPDF** extracts native PDF text with page numbers; **Tesseract OCR** is used only for scanned pages.
- **sentence-transformers (all-MiniLM-L6-v2)** creates embeddings locally.
- **ChromaDB** stores vectors plus metadata (file, page) for citations.
- **Ollama (llama3.2)** generates answers locally, free, with no API key.
- **Citations are resolved by the app, not trusted from the model**: `[Source N]` tags are mapped back to the stored chunk metadata.
- If nothing relevant is found, the system says so instead of guessing.
- **FastAPI** backend and **Streamlit** frontend.

## Setup

### 1. System dependencies
- **Python 3.10+**
- **Ollama**: install from https://ollama.com, then run `ollama pull llama3.2`
- **Tesseract OCR** (Windows: UB-Mannheim build; Mac: `brew install tesseract`; Linux: `sudo apt install tesseract-ocr`)
- **Poppler** (Windows: add the `bin/` folder to PATH; Mac: `brew install poppler`; Linux: `sudo apt install poppler-utils`)

### 2. Python environment
```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env           # Windows: copy .env.example .env
```
Edit `.env` if your Tesseract path or model name differs. No API key is needed.

> The first run downloads the embedding model (about 90 MB), so internet is needed once. After that, everything runs offline.

### 3. Run (two terminals, Ollama must be running)
```bash
uvicorn backend.main:app --reload       # backend  -> http://localhost:8000/docs
streamlit run frontend/app.py           # frontend -> http://localhost:8501
```

## Usage
1. Upload a PDF (digital or scanned) in the sidebar and click **Ingest Document**.
2. Ask a question in the chat box.
3. Open the **Citations** panel to see the document, page and excerpt behind each answer.

## Security notes
- No authentication yet; do not use with confidential data until login and access control are added.
- CORS is open (`allow_origins=["*"]`) for local demo only; restrict it before any deployment.
- Uploads are validated by file type and size (`config.py`).
- All processing, including the LLM, runs on the local machine. No document data is sent to any external service.
- `.env` and uploaded documents are git-ignored.

## Known limitations
- Answer quality depends on the small local model (llama3.2); it can miss or misstate details, so always check the citations.
- Relevance cutoff (`MAX_RELEVANT_DISTANCE` in `retriever.py`) is a heuristic and may need tuning per document set.
- OCR quality depends on scan clarity; English text only at present.
- Single-node ChromaDB, suitable for a prototype only.
- No automated tests or formal accuracy benchmark yet.

## Roadmap
Officer login and role-based access, Hindi and regional-language support, Docker deployment on a government server, accuracy benchmark on real department documents, pilot with one department.

## Project structure
```
backend/
  main.py            FastAPI app and routes (/upload, /documents, /query)
  config.py          paths, model names, tunables
  ingestion/         pdf_extractor.py, ocr_processor.py, chunker.py
  vectorstore/       embedder.py, chroma_store.py
  rag/               retriever.py, prompt_builder.py, llm_client.py
  models/schemas.py  request/response models
frontend/app.py      Streamlit upload and chat UI
data/                raw_pdfs/ and chroma_db/ (created at runtime, git-ignored)
requirements.txt
.env.example
```
