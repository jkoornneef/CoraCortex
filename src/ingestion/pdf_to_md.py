"""
PDF → Markdown converter.

Extracts text from a PDF's pages using PyPDF2.  Scanned/image-only PDFs
will yield empty or minimal text — OCR is deferred to a future phase.

Requires PyPDF2: pip install PyPDF2
"""

from __future__ import annotations

from src.ingestion.binary_io import FileInput, to_stream


def pdf_to_markdown(file_input: FileInput) -> str:
    """Extract text from a PDF and return it as plain Markdown text.

    Parameters
    ----------
    file_input:
        A file path, raw PDF bytes, or an open binary file-like object.

    Returns
    -------
    str
        Extracted text, one page per paragraph. Empty string if extraction
        fails or the PDF contains no extractable text (e.g. scanned images).
    """
    import PyPDF2

    stream = to_stream(file_input)
    stream.seek(0)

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

    return "\n\n".join(pages)
