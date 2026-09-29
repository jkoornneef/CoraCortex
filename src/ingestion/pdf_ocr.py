"""
OCR fallback for PDFs whose embedded text is thin or missing.

Scanned documents, image-only exports, and PDFs whose text layer barely
covers the page yield little or nothing from :mod:`src.ingestion.pdf_to_md`.
This module rasterizes those pages and reads them with an OCR engine so the
text can be ingested alongside whatever the text layer did provide.

The engine is `rapidocr-onnxruntime <https://pypi.org/project/rapidocr-onnxruntime/>`_
plus `pypdfium2` for rasterization — both pure-Python-installable wheels, so
no system-level Tesseract binary or admin rights are required.  If either is
missing, :func:`ocr_available` reports ``False`` and callers skip OCR rather
than failing the ingestion.

Usage::

    from src.ingestion.pdf_ocr import ocr_pdf, ocr_available

    if ocr_available():
        text = ocr_pdf(pdf_bytes, max_pages=20)
"""

from __future__ import annotations

import logging
from typing import Any

from src.ingestion.binary_io import FileInput, to_stream

logger = logging.getLogger(__name__)

# Render scale applied before OCR.  2.0 ≈ 144 DPI, a good accuracy/speed
# trade-off; 1.0 (72 DPI) is too coarse for small print and 3.0+ is slow
# with little accuracy gain for typical scans.
RENDER_SCALE = 2.0

# Safety valve so a pathological 500-page scan cannot stall an ingestion run.
MAX_PAGES_DEFAULT = 50

# RapidOCR entries below this confidence are treated as noise and dropped.
MIN_CONFIDENCE = 0.5

# Lazily-constructed engine, shared across calls.  Model init is expensive
# (~1s) and the engine is not thread-safe to construct concurrently.
_engine: Any | None = None
_engine_failed = False


class OcrUnavailableError(RuntimeError):
    """Raised when OCR is requested but the engine cannot be loaded."""


def ocr_available() -> bool:
    """Return ``True`` when the OCR engine and rasterizer can be loaded.

    Cheap enough to call before every PDF; the engine itself is only
    constructed on the first real :func:`ocr_pdf` call.
    """
    if _engine is not None:
        return True
    if _engine_failed:
        return False
    try:
        import numpy  # noqa: F401
        import pypdfium2  # noqa: F401
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
    except ImportError:
        return False
    return True


def _get_engine() -> Any:
    """Return the shared RapidOCR engine, constructing it on first use."""
    global _engine, _engine_failed

    if _engine is not None:
        return _engine
    if _engine_failed:
        raise OcrUnavailableError("OCR engine previously failed to load")

    try:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    except Exception as exc:  # pragma: no cover - depends on ONNX runtime
        _engine_failed = True
        raise OcrUnavailableError(f"could not load OCR engine: {exc}") from exc

    return _engine


def _render_pages(
    file_input: FileInput, max_pages: int
) -> list[Any]:
    """Rasterize the PDF to a list of numpy RGB arrays.

    Raises :class:`OcrUnavailableError` if pypdfium2 is missing and returns
    an empty list for a corrupt/unreadable document.
    """
    import numpy as np
    import pypdfium2 as pdfium

    stream = to_stream(file_input)
    stream.seek(0)

    try:
        document = pdfium.PdfDocument(stream.getvalue())
    except Exception as exc:
        logger.debug("OCR skipped — unreadable PDF: %s", exc)
        return []

    pages: list[Any] = []
    try:
        count = min(len(document), max_pages)
        for index in range(count):
            page = document[index]
            bitmap = page.render(scale=RENDER_SCALE)
            image = bitmap.to_pil().convert("RGB")
            pages.append(np.asarray(image))
    except Exception as exc:
        logger.debug("OCR render failed after %d page(s): %s", len(pages), exc)
    finally:
        try:
            document.close()
        except Exception:
            pass

    return pages


def _extract_lines(result: Any) -> list[str]:
    """Normalize RapidOCR output into a list of non-empty text lines.

    RapidOCR returns a list of ``[box, text, confidence]`` entries; some
    versions wrap that in a tuple.  Unrecognized shapes yield ``[]`` rather
    than raising, so an engine upgrade degrades to "no OCR text" instead of
    breaking ingestion.
    """
    entries: Any = result
    if isinstance(result, tuple):
        # Older builds returned (entries, extra); prefer the first element
        # when it looks like a list of per-detection rows.
        for part in result:
            if isinstance(part, list) and part and isinstance(part[0], (list, tuple)):
                entries = part
                break
        else:
            return []

    if not isinstance(entries, list) or not entries:
        return []

    lines: list[str] = []
    for entry in entries:
        try:
            text, confidence = entry[1], entry[2]
        except (TypeError, IndexError, KeyError):
            continue
        text = (text or "").strip()
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        if text and confidence >= MIN_CONFIDENCE:
            lines.append(text)

    return lines


def ocr_pdf(
    file_input: FileInput,
    *,
    max_pages: int = MAX_PAGES_DEFAULT,
) -> str:
    """OCR a PDF and return the recognized text.

    Parameters
    ----------
    file_input:
        A file path, raw PDF bytes, or an open binary file-like object.
    max_pages:
        Upper bound on pages rendered, guarding against huge documents.

    Returns
    -------
    str
        Recognized text, one detected line per line, in page order.
        Empty string when OCR is unavailable, the PDF is unreadable, or
        nothing was recognized above :data:`MIN_CONFIDENCE`.
    """
    if not ocr_available():
        logger.debug("OCR requested but no engine is installed — skipping")
        return ""

    try:
        engine = _get_engine()
    except OcrUnavailableError as exc:
        logger.warning("OCR unavailable: %s", exc)
        return ""

    pages = _render_pages(file_input, max_pages)
    if not pages:
        return ""

    collected: list[str] = []
    for number, image in enumerate(pages, start=1):
        try:
            result = engine(image)
        except Exception as exc:
            logger.debug("OCR failed on page %d: %s", number, exc)
            continue
        lines = _extract_lines(result)
        if lines:
            collected.append("\n".join(lines))

    return "\n\n".join(collected)


def ocr_image(image_bytes: bytes, max_dimension: int = 2000) -> str:
    """OCR a standalone image (PNG/JPEG) and return the recognized text.

    Shares the engine and confidence filter with :func:`ocr_pdf`; only the
    rasterization differs.  Used for text baked into email images —
    screenshots of receipts, ad banners, scanned notices — where the text
    is the point but no vision "describe" call is warranted.

    *max_dimension* downscales very large images before OCR: RapidOCR
    accuracy saturates well below 2000px on the longest edge and huge
    inputs are the slowest to process.
    """
    if not image_bytes or not ocr_available():
        return ""

    try:
        import io

        import numpy as np
        from PIL import Image
    except ImportError:
        return ""

    try:
        engine = _get_engine()
    except OcrUnavailableError as exc:
        logger.warning("OCR unavailable: %s", exc)
        return ""

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            longest = max(img.size)
            if longest > max_dimension:
                scale = max_dimension / float(longest)
                img = img.resize(
                    (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
                )
            array = np.asarray(img)
    except Exception as exc:
        logger.debug("OCR skipped — unreadable image: %s", exc)
        return ""

    try:
        result = engine(array)
    except Exception as exc:
        logger.debug("OCR failed on image: %s", exc)
        return ""

    return "\n".join(_extract_lines(result))
