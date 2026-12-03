"""
chroma_store.py
-----------------
All ChromaDB interaction lives here -- add, query, delete, list documents.
Nothing else in the app should import chromadb directly. This isolation
means swapping to FAISS or another vector DB later only touches this file.

ChromaDB persists to disk (CHROMA_DIR), so uploaded documents survive
a server restart -- important for a hackathon demo that might run over
multiple sessions.
"""

from typing import List, Dict, Any
import chromadb

from backend.config import CHROMA_DIR, CHROMA_COLLECTION_NAME
from backend.ingestion.chunker import Chunk
from backend.vectorstore.embedder import embed_texts, embed_query

_client = None
_collection = None


def _get_collection():
    """Lazy-init the persistent Chroma client + collection (singleton)."""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity for text embeddings
        )
    return _collection


def add_chunks(chunks: List[Chunk]) -> int:
    """
    Embed and store a list of chunks in ChromaDB.

    Args:
        chunks: output of chunker.chunk_pages().

    Returns:
        Number of chunks successfully added.
    """
    if not chunks:
        return 0

    collection = _get_collection()

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "source_file": c.source_file,
                "page_number": c.page_number,
                "chunk_index_on_page": c.chunk_index_on_page,
            }
            for c in chunks
        ],
    )
    return len(chunks)


def query_top_k(query_text: str, top_k: int) -> List[Dict[str, Any]]:
    """
    Retrieve the top-k most similar chunks for a user query.

    Args:
        query_text: the user's natural-language question.
        top_k: number of chunks to retrieve.

    Returns:
        List of dicts, each with: text, source_file, page_number,
        distance (lower = more similar).
    """
    collection = _get_collection()
    query_embedding = embed_query(query_text)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    output = []
    if not results["ids"] or not results["ids"][0]:
        return output

    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        output.append({
            "text": results["documents"][0][i],
            "source_file": metadata["source_file"],
            "page_number": metadata["page_number"],
            "distance": results["distances"][0][i],
        })

    return output


def list_ingested_documents() -> List[str]:
    """Return a de-duplicated list of all document filenames currently indexed."""
    collection = _get_collection()
    all_data = collection.get(include=["metadatas"])
    files = {m["source_file"] for m in all_data["metadatas"]}
    return sorted(files)


def get_document_count() -> int:
    """Total number of chunks currently stored (useful for demo stats/UI)."""
    collection = _get_collection()
    return collection.count()


def delete_document(source_file: str) -> None:
    """Remove all chunks belonging to a specific document (for re-uploads)."""
    collection = _get_collection()
    collection.delete(where={"source_file": source_file})
