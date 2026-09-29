"""
PDF → Markdown converter.

Extracts the embedded text layer with PyPDF2, then decides whether that
text is "good enough" to stand alone.  Scanned documents, image-only
exports, and PDFs whose text layer covers only part of the page produce
little or nothing from the embedded layer — for those, an OCR pass
(:mod:`src.ingestion.pdf_ocr`) is run and its output is ingested
alongside the extracted text.

Both parts are returned as one document with clearly labelled sections so
every ingestion path (local disk, Google Drive, OneDrive, email
attachments) picks up the combined result through the existing shared
dispatch in :mod:`src.ingestion.content_extract`.

Requires PyPDF2; OCR additionally requires pypdfium2 + rapidocr-onnxruntime
and is skipped gracefully when they are absent.
"""

from __future__ import annotations

import logging

from src.ingestion.binary_io import FileInput, to_stream
from src.ingestion.pdf_ocr import ocr_available, ocr_pdf

logger = logging.getLogger(__name__)

# Below this many extracted characters a PDF is treated as "thin" and worth
# an OCR pass.  Tuned so ordinary one-page forms/receipts still take the
# cheap path while sparse text layers do not.
MIN_CHARS_FOR_CONFIDENCE = 500

# Fraction of pages that must carry an embedded image before we suspect a
# scan.  Covers documents whose text layer is present but partial.
IMAGE_PAGE_RATIO_THRESHOLD = 0.5

# Section headings used when the two sources are combined.
EXTRACTED_HEADING = "## Extracted Text"
OCR_HEADING = "## OCR Text (Scanned Content)"


def _pages_with_images(reader) -> int:
    """Count pages that embed at least one image. 0 when undetectable."""
    count = 0
    for page in getattr(reader, "pages", []):
        try:
            if page.images:
                count += 1
        except Exception:
            # Image inspection is a heuristic aid only — never fail on it.
            continue
    return count


def should_run_ocr(
    extracted_text: str, *, page_count: int, image_pages: int
) -> bool:
    """Decide whether a PDF's embedded text is too thin to ingest alone.

    OCR is triggered when the text layer is sparse **or** when most pages
    carry images, since the second signal catches documents that have a
    partial text layer (a header, say) sitting on top of scanned pages.
    """
    if not extracted_text.strip():
        return True
    if len(extracted_text.strip()) < MIN_CHARS_FOR_CONFIDENCE:
        return True
    if page_count and image_pages / page_count >= IMAGE_PAGE_RATIO_THRESHOLD:
        return True
    return False


def pdf_to_markdown(file_input: FileInput) -> str:
    """Extract text from a PDF, adding OCR when the text layer is thin.

    Parameters
    ----------
    file_input:
        A file path, raw PDF bytes, or an open binary file-like object.

    Returns
    -------
    str
        The embedded text, or — when that is thin and OCR is available —
        the embedded text and the OCR text combined under labelled
        headings.  Empty string if the PDF cannot be read at all.
    """
    import PyPDF2

    stream = to_stream(file_input)
    stream.seek(0)
    payload = stream.getvalue()

    try:
        reader = PyPDF2.PdfReader(stream)
    except Exception:
        return ""

    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append(text.strip())

    extracted = "\n\n".join(pages)

    if not should_run_ocr(
        extracted,
        page_count=len(reader.pages),
        image_pages=_pages_with_images(reader),
    ):
        return extracted

    if not ocr_available():
        # No engine installed — the embedded text is still worth ingesting.
        logger.debug("PDF text is thin but OCR is unavailable — using embedded text only")
        return extracted

    ocr_text = ocr_pdf(payload).strip()
    if not ocr_text:
        return extracted

    if not extracted:
        return f"{OCR_HEADING}\n\n{ocr_text}"

    return f"{EXTRACTED_HEADING}\n\n{extracted}\n\n{OCR_HEADING}\n\n{ocr_text}"
