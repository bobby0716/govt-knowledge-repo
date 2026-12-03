"""
llm_client.py
--------------
Wraps the LLM call (Ollama, running fully local and free) and post-processes
the response to attach REAL, verifiable citation metadata (document name,
page number, excerpt) -- not just the [Source N] tags the model outputs.

Why post-process rather than trust the model's citation text directly:
LLMs can still misquote or slightly alter page numbers if asked to type
them out freely. Since we already KNOW which chunk is "[Source N]" from
prompt_builder's numbering, we map N -> real metadata ourselves. This
guarantees citation accuracy regardless of what the model generates.

NOTE: This was originally built against the Claude API. It now calls a
local Ollama model instead so the prototype runs at zero cost -- no API
key or billing required. To switch back to Claude later (e.g. for a
sharper final demo), see the commented-out block at the bottom of this
file for the original implementation.
"""

import re
from typing import List, Dict, Any

import ollama

from backend.config import OLLAMA_MODEL
from backend.rag.prompt_builder import SYSTEM_PROMPT, build_user_prompt


def generate_answer(question: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Call the local Ollama model with a grounded prompt and return the
    answer plus resolved citation metadata.

    Args:
        question: the officer's natural-language query.
        chunks: filtered, retrieved chunks (from retriever.py). If empty,
                we skip the LLM call entirely and return the standard
                "not found" response -- guarantees correctness when
                there's nothing to answer from.

    Returns:
        {
            "answer": str,              # model's answer text (with [Source N] tags)
            "citations": [               # resolved, verifiable citations
                {
                    "marker": "Source 1",
                    "document": "circular_45_2023.pdf",
                    "page": 3,
                    "excerpt": "first ~200 chars of the chunk..."
                }, ...
            ],
            "grounded": bool             # False if no relevant context existed
        }
    """
    if not chunks:
        return {
            "answer": "I could not find sufficient information in the uploaded documents to answer this question.",
            "citations": [],
            "grounded": False,
        }

    user_prompt = build_user_prompt(question, chunks)

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.0},
        )
        answer_text = response["message"]["content"].strip()
    except Exception as e:
        # Most common cause: Ollama app isn't running, or the model
        # hasn't been pulled yet (`ollama pull llama3.2`).
        return {
            "answer": f"LLM error: could not reach Ollama ({e}). "
                      f"Make sure the Ollama app is running and you've run "
                      f"'ollama pull {OLLAMA_MODEL}'.",
            "citations": [],
            "grounded": False,
        }

    citations = _resolve_citations(answer_text, chunks)

    return {
        "answer": answer_text,
        "citations": citations,
        "grounded": len(citations) > 0,
    }


def _resolve_citations(answer_text: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Find every [Source N] marker actually used in the answer text and
    map it back to the real chunk metadata (document, page, excerpt).

    Args:
        answer_text: raw text returned by the LLM.
        chunks: the same ordered list of chunks passed into the prompt
                (index N-1 corresponds to "[Source N]").

    Returns:
        De-duplicated list of citation dicts, in order of first appearance.
    """
    used_indices = sorted(set(
        int(match) for match in re.findall(r"\[Source (\d+)\]", answer_text)
    ))

    citations = []
    for idx in used_indices:
        if 1 <= idx <= len(chunks):
            chunk = chunks[idx - 1]
            excerpt = chunk["text"][:200].strip()
            if len(chunk["text"]) > 200:
                excerpt += "..."
            citations.append({
                "marker": f"Source {idx}",
                "document": chunk["source_file"],
                "page": chunk["page_number"],
                "excerpt": excerpt,
            })

    return citations


# ---------------------------------------------------------------------------
# ORIGINAL CLAUDE API IMPLEMENTATION (kept for reference / easy switch-back)
# ---------------------------------------------------------------------------
# To go back to Claude once you have API credits, replace the Ollama call
# above with this block instead, and restore ANTHROPIC_API_KEY / LLM_MODEL /
# LLM_MAX_TOKENS / LLM_TEMPERATURE in config.py.
#
# import anthropic
# from backend.config import ANTHROPIC_API_KEY, LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE
#
# _client = None
#
# def _get_client() -> anthropic.Anthropic:
#     global _client
#     if _client is None:
#         if not ANTHROPIC_API_KEY:
#             raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
#         _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
#     return _client
#
# def generate_answer_claude(question, chunks):
#     if not chunks:
#         return {"answer": "I could not find sufficient information in the uploaded documents to answer this question.",
#                 "citations": [], "grounded": False}
#     client = _get_client()
#     user_prompt = build_user_prompt(question, chunks)
#     response = client.messages.create(
#         model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=LLM_TEMPERATURE,
#         system=SYSTEM_PROMPT, messages=[{"role": "user", "content": user_prompt}],
#     )
#     answer_text = "".join(block.text for block in response.content if block.type == "text")
#     citations = _resolve_citations(answer_text, chunks)
#     return {"answer": answer_text, "citations": citations, "grounded": len(citations) > 0}
