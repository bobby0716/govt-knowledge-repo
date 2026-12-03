"""
retriever.py
-------------
Thin orchestration layer between the user's question and ChromaDB.
Adds a relevance cutoff: if the best match is still too dissimilar,
we treat it as "not found in documents" rather than forcing the LLM
to answer from weak/irrelevant context (this directly protects the
"answer only from documents" requirement).
"""

from typing import List, Dict, Any

from backend.config import TOP_K_RESULTS
from backend.vectorstore.chroma_store import query_top_k

# Cosine distance cutoff -- ChromaDB returns distance, not similarity.
# 0 = identical, 2 = opposite. Empirically, > 1.1 usually means
# "not actually relevant" for MiniLM embeddings. Tune during testing.
MAX_RELEVANT_DISTANCE = 1.1

# For "related provisions" -- a wider net than the answer-generation
# chunks, used only to surface additional sections a user might want
# to review. Looser cutoff on purpose: these are suggestions, not
# claims, so we can afford to be more permissive.
RELATED_MAX_DISTANCE = 1.3
RELATED_TOP_K = 8


def retrieve_relevant_chunks(query: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """
    Retrieve and filter the most relevant chunks for a query.

    Args:
        query: user's natural-language question.
        top_k: how many chunks to fetch before filtering.

    Returns:
        Filtered list of chunk dicts (text, source_file, page_number,
        distance). Empty list means "nothing relevant found" --
        the caller should tell the user rather than hallucinate.
    """
    raw_results = query_top_k(query, top_k)
    relevant = [r for r in raw_results if r["distance"] <= MAX_RELEVANT_DISTANCE]
    return relevant


def retrieve_related_provisions(
    query: str,
    exclude_chunks: List[Dict[str, Any]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """
    Find additional sections related to the query, beyond what was used
    to generate the direct answer. This is a lightweight stand-in for
    "find precedent cases and suggest relevant regulations": rather than
    a separate precedent-matching system, we widen the same semantic
    search and surface nearby provisions the officer may also want to
    check -- clearly separated from the LLM-generated, citation-backed
    answer, and never fed to the LLM itself.

    Args:
        query: the officer's original question.
        exclude_chunks: chunks already used in the direct answer
                         (skipped here so suggestions add new material).
        limit: max number of related provisions to return.

    Returns:
        List of chunk dicts (text, source_file, page_number, distance),
        excluding anything already shown in the main answer.
    """
    raw_results = query_top_k(query, RELATED_TOP_K)
    used_keys = {
        (c["source_file"], c["page_number"], c["text"][:50])
        for c in exclude_chunks
    }

    related = []
    for r in raw_results:
        key = (r["source_file"], r["page_number"], r["text"][:50])
        if key in used_keys:
            continue
        if r["distance"] > RELATED_MAX_DISTANCE:
            continue
        related.append(r)
        if len(related) >= limit:
            break

    return related
