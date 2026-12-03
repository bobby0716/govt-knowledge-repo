"""
chunker.py
-----------
Splits page-level text (from pdf_extractor / ocr_processor) into smaller
overlapping chunks suitable for embedding.

Why chunk at all: embedding models and LLM context windows work best on
small, semantically coherent pieces of text -- not whole pages. But we
MUST preserve page_number and source_file on every chunk, because that
is exactly what the citation requirement needs later.

We chunk PER PAGE (not across pages) so a chunk never spans two page
numbers -- this keeps citations unambiguous ("Page 3" always means
the chunk came only from page 3).
"""

from dataclasses import dataclass
from typing import List
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP
from backend.ingestion.pdf_extractor import PageContent


@dataclass
class Chunk:
    """A single retrievable unit of text with full citation metadata."""
    chunk_id: str
    text: str
    source_file: str
    page_number: int
    chunk_index_on_page: int   # 0, 1, 2... useful for debugging/ordering


def chunk_pages(pages: List[PageContent]) -> List[Chunk]:
    """
    Convert a list of PageContent into a list of Chunk objects.

    Args:
        pages: output of extract_native_text() + process_ocr_fallback().

    Returns:
        List of Chunk, each carrying source_file + page_number for
        downstream citation generation. Empty pages produce zero chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # try paragraph breaks first
    )

    all_chunks: List[Chunk] = []

    for page in pages:
        if not page.text or not page.text.strip():
            continue  # nothing to chunk (blank page or failed OCR)

        page_text_splits = splitter.split_text(page.text)

        for idx, split_text in enumerate(page_text_splits):
            clean_text = split_text.strip()
            if not clean_text:
                continue

            all_chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=clean_text,
                    source_file=page.source_file,
                    page_number=page.page_number,
                    chunk_index_on_page=idx,
                )
            )

    return all_chunks
