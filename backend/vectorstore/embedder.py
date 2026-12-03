"""
embedder.py
------------
Wraps the sentence-transformers model so the rest of the app never
touches the embedding library directly. If you ever swap embedding
models (e.g. to a multilingual one for regional-language govt docs),
this is the ONLY file that changes.

Loaded once as a module-level singleton -- loading the model on every
call would be far too slow for a live demo.
"""

from typing import List
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL_NAME

_model = None  # lazy-loaded singleton


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[embedder] Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a batch of texts (used for document chunks at ingestion time).

    Args:
        texts: list of chunk strings.

    Returns:
        List of embedding vectors (list of floats), same order as input.
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """
    Embed a single user query at search time.

    Args:
        query: the user's natural-language question.

    Returns:
        A single embedding vector.
    """
    model = _get_model()
    embedding = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    return embedding[0].tolist()
