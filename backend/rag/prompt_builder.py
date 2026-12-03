"""
prompt_builder.py
-------------------
Builds the system + user prompt sent to the LLM. This is the single
most important file for meeting the "answer only from documents with
verifiable citations" requirement -- the instructions here are what
stop the model from hallucinating or using outside knowledge.

Design choices:
  - Each retrieved chunk is numbered and tagged with its source file
    and page number BEFORE being shown to the model, so the model can
    cite "[Source 2]" and we map that back to real metadata.
  - The system prompt explicitly forbids outside knowledge and forces
    an "insufficient information" fallback answer.
"""

from typing import List, Dict, Any


SYSTEM_PROMPT = """You are an AI assistant for a Government Knowledge Repository.
You help government officers find accurate information from official documents
(orders, circulars, notifications, policies, manuals, and departmental records).

STRICT RULES YOU MUST FOLLOW:
1. Answer ONLY using the information in the "CONTEXT" sources provided below.
2. Do NOT use any outside knowledge, assumptions, or general facts not present in the context.
3. Every factual claim in your answer MUST be followed by a citation tag like [Source 1], [Source 2], etc., referring to the numbered sources below.
4. If the context does not contain enough information to answer the question, respond EXACTLY with:
   "I could not find sufficient information in the uploaded documents to answer this question."
5. Do not guess, infer beyond the text, or fabricate document names, page numbers, or content.
6. EACH numbered [Source N] is a SEPARATE passage, often from a different section or
   page of the document. Do NOT merge, blend, or attribute content from one source to
   a claim that belongs under a different source. If [Source 1] answers the question
   completely, use only [Source 1] -- do not pad the answer with loosely related
   material from [Source 2] or [Source 3] just because it was also retrieved.
7. Before including a sentence from a source, check that it actually answers the
   QUESTION asked, not merely that it appeared in the CONTEXT. Retrieved sources may
   include tangential or unrelated material -- skip it rather than including it.
8. Keep answers precise and professional, suitable for a government officer's use.
"""


def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """
    Format retrieved chunks into a numbered context block the LLM can
    cite by index. This numbering is also used later to map [Source N]
    back to real (file, page, excerpt) metadata for the UI.

    Args:
        chunks: filtered output of retriever.retrieve_relevant_chunks().

    Returns:
        A single formatted string block.
    """
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[Source {i}] (Document: {chunk['source_file']}, Page: {chunk['page_number']})\n"
            f"{chunk['text']}\n"
        )
    return "\n".join(lines)


def build_user_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Build the full user-turn prompt: context block + the actual question.

    Args:
        question: the officer's natural-language query.
        chunks: filtered, retrieved chunks.

    Returns:
        A single string ready to send as the user message to the LLM.
    """
    context_block = build_context_block(chunks)

    return f"""CONTEXT:
{context_block}

QUESTION:
{question}

Answer the question using ONLY the CONTEXT above, citing sources as [Source N] for every claim.
"""
