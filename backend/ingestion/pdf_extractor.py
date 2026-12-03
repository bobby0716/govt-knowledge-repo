"""
pdf_extractor.py
-----------------
Extracts text from NATIVE (digitally created) PDFs using PyMuPDF.

Government files come in two flavors:
  1. Digitally generated PDFs (Word/LaTeX exports) -> text extracts cleanly.
  2. Scanned paper documents saved as PDF -> extraction returns empty/garbage.

This module handles case (1) and DETECTS case (2), so the caller
(ocr_processor.py / ingestion pipeline) knows which pages need OCR.

Output is page-level, because citations must include page numbers.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from backend.config import MIN_TEXT_LENGTH_FOR_NATIVE


@dataclass
class PageContent:
    """Represents extracted content for a single PDF page."""
    page_number: int          # 1-indexed, for human-readable citations
    text: str
    needs_ocr: bool           # True if native extraction likely failed
    source_file: str          # original filename, for citation metadata


def extract_native_text(pdf_path: str) -> List[PageContent]:
    """
    Extract text page-by-page from a PDF using its embedded text layer.

    Args:
        pdf_path: absolute or relative path to the PDF file.

    Returns:
        List of PageContent, one entry per page, in page order.
        Pages with insufficient text are marked needs_ocr=True but
        still returned (with empty/partial text) so the pipeline can
        route them to OCR without losing track of page numbering.
    """
    file_name = Path(pdf_path).name
    pages: List[PageContent] = []

    doc = fitz.open(pdf_path)
    try:
        for index in range(len(doc)):
            page = doc.load_page(index)
            text = page.get_text("text").strip()

            # Heuristic: if very little text was found, this page is
            # almost certainly a scanned image, not real text.
            needs_ocr = len(text) < MIN_TEXT_LENGTH_FOR_NATIVE

            pages.append(
                PageContent(
                    page_number=index + 1,  # human-readable, 1-indexed
                    text=text,
                    needs_ocr=needs_ocr,
                    source_file=file_name,
                )
            )
    finally:
        doc.close()

    return pages


def get_page_count(pdf_path: str) -> int:
    """Quick helper to get total page count without full extraction."""
    doc = fitz.open(pdf_path)
    count = len(doc)
    doc.close()
    return count
