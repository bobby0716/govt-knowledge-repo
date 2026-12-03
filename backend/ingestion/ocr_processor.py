"""
ocr_processor.py
------------------
Handles OCR extraction for scanned PDF pages that pdf_extractor.py
flagged as needs_ocr=True (i.e. pages with no usable embedded text).

Approach:
  1. Render only the flagged page(s) to an image (via pdf2image + poppler).
  2. Run Tesseract OCR on that image.
  3. Return cleaned text, still tagged with the correct page number.

Keeping this isolated from pdf_extractor.py means OCR quality tuning
(DPI, language packs, preprocessing) never touches native-text logic.
"""

import os
from pathlib import Path
from typing import List

import pytesseract
from pdf2image import convert_from_path

from backend.config import OCR_DPI
from backend.ingestion.pdf_extractor import PageContent

# On Windows, Tesseract is often not on PATH even after installation.
# If TESSERACT_CMD is set (in .env or the environment), point pytesseract
# directly at the executable instead of relying on PATH lookup.
_tesseract_cmd = os.getenv("TESSERACT_CMD")
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd


def ocr_page(pdf_path: str, page_number: int) -> str:
    """
    Run OCR on a single PDF page (1-indexed) and return extracted text.

    Args:
        pdf_path: path to the source PDF.
        page_number: 1-indexed page number to OCR.

    Returns:
        OCR-extracted text, whitespace-trimmed. Empty string if OCR
        finds nothing (e.g. blank page) rather than raising.
    """
    # pdf2image uses 1-indexed first_page/last_page, matching our convention
    images = convert_from_path(
        pdf_path,
        dpi=OCR_DPI,
        first_page=page_number,
        last_page=page_number,
    )

    if not images:
        return ""

    # Tesseract works best on a clean grayscale image
    image = images[0].convert("L")
    text = pytesseract.image_to_string(image, lang="eng")
    return text.strip()


def process_ocr_fallback(pdf_path: str, pages: List[PageContent]) -> List[PageContent]:
    """
    Given the page list from pdf_extractor.extract_native_text(), run OCR
    on every page flagged needs_ocr=True and fill in its text in-place.

    Args:
        pdf_path: path to the source PDF.
        pages: list of PageContent from native extraction.

    Returns:
        Same list, with OCR text filled in for previously-empty pages.
        Pages that still yield no text after OCR are left as empty string
        (the chunker will simply skip them) rather than crashing the pipeline.
    """
    for page in pages:
        if page.needs_ocr:
            try:
                ocr_text = ocr_page(pdf_path, page.page_number)
                page.text = ocr_text
            except Exception as e:
                # Never let one bad page kill the whole ingestion job.
                # Log and move on -- important for a live hackathon demo.
                print(f"[OCR WARNING] Failed on page {page.page_number} "
                      f"of {Path(pdf_path).name}: {e}")
                page.text = ""

    return pages
