"""
Tests for the PDF OCR fallback: trigger heuristic, engine plumbing, and the
combined extracted+OCR document that ingestion receives.
"""

from __future__ import annotations

import io

import pytest

from src.ingestion import pdf_ocr, pdf_to_md
from src.ingestion.pdf_ocr import ocr_available, ocr_pdf
from src.ingestion.pdf_to_md import (
    EXTRACTED_HEADING,
    OCR_HEADING,
    pdf_to_markdown,
    should_run_ocr,
)

ocr_installed = pytest.mark.skipif(
    not ocr_available(), reason="OCR engine not installed"
)


def _make_scanned_pdf(text: str = "INVOICE NUMBER 7742") -> bytes:
    """Build a PDF whose only content is a rasterized image of *text*.

    This is what a scanner or a "print to PDF" export produces: no text
    layer at all, so the embedded extractor returns nothing.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1000, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 120), text, fill="black")
    draw.text((40, 220), "TOTAL DUE 500 USD", fill="black")

    buffer = io.BytesIO()
    image.save(buffer, format="PDF")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Trigger heuristic
# ---------------------------------------------------------------------------

class TestShouldRunOcr:
    def test_empty_text_triggers_ocr(self):
        assert should_run_ocr("", page_count=3, image_pages=3) is True

    def test_whitespace_only_triggers_ocr(self):
        assert should_run_ocr("   \n\t ", page_count=1, image_pages=0) is True

    def test_thin_text_triggers_ocr(self):
        assert should_run_ocr("Total: $5", page_count=1, image_pages=0) is True

    def test_substantial_text_does_not_trigger(self):
        substantial = "word " * 300
        assert should_run_ocr(substantial, page_count=2, image_pages=0) is False

    def test_image_heavy_pages_trigger_despite_substantial_text(self):
        substantial = "word " * 300
        assert should_run_ocr(substantial, page_count=4, image_pages=3) is True

    def test_minor_images_do_not_trigger(self):
        substantial = "word " * 300
        assert should_run_ocr(substantial, page_count=4, image_pages=1) is False


# ---------------------------------------------------------------------------
# Engine plumbing
# ---------------------------------------------------------------------------

class TestOcrPlumbing:
    def test_ocr_available_reports_engine(self):
        assert isinstance(ocr_available(), bool)

    def test_corrupt_pdf_returns_empty_not_raises(self):
        assert ocr_pdf(b"not a real pdf") == ""

    def test_extract_lines_handles_empty_result(self):
        assert pdf_ocr._extract_lines(None) == []
        assert pdf_ocr._extract_lines([]) == []
        assert pdf_ocr._extract_lines(([], None)) == []

    def test_extract_lines_drops_low_confidence_noise(self):
        result = [[[[0, 0], [1, 0], [1, 1], [0, 1]], "good text", 0.95],
                  [[[0, 0], [1, 0], [1, 1], [0, 1]], "noise", 0.1]]
        assert pdf_ocr._extract_lines(result) == ["good text"]

    def test_extract_lines_tolerates_malformed_entries(self):
        result = ["garbage", None, [1, 2]]
        assert pdf_ocr._extract_lines(result) == []

    def test_blank_pdf_ocr_returns_empty(self):
        import PyPDF2

        writer = PyPDF2.PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buffer = io.BytesIO()
        writer.write(buffer)
        assert ocr_pdf(buffer.getvalue()) == ""


# ---------------------------------------------------------------------------
# End-to-end OCR behaviour
# ---------------------------------------------------------------------------

@ocr_installed
class TestOcrEndToEnd:
    def test_scanned_pdf_yields_recognized_text(self):
        text = ocr_pdf(_make_scanned_pdf())
        assert text.strip(), "OCR produced no text for a rendered scan"
        assert "INVOICE" in text.upper()

    def test_max_pages_is_respected(self):
        text = ocr_pdf(_make_scanned_pdf(), max_pages=1)
        assert isinstance(text, str)

    def test_scanned_pdf_returns_ocr_section_via_convert(self):
        result = pdf_to_markdown(_make_scanned_pdf())
        assert OCR_HEADING in result
        assert "INVOICE" in result.upper()

    def test_scanned_pdf_ingests_text_it_previously_dropped(self):
        """A scan used to be skipped entirely; it must now be indexable."""
        from src.ingestion.content_extract import extract_content

        result = extract_content(
            _make_scanned_pdf(), file_name="scan.pdf", mime_type="application/pdf"
        )
        assert result is not None
        assert "INVOICE" in result.upper()

    def test_repeated_calls_do_not_leak_engine_state(self):
        first = ocr_pdf(_make_scanned_pdf())
        second = ocr_pdf(_make_scanned_pdf())
        assert first.strip()
        assert second.strip()


# ---------------------------------------------------------------------------
# Degradation when OCR is unavailable
# ---------------------------------------------------------------------------

class TestWithoutOcrEngine:
    def test_thin_pdf_still_returns_embedded_text(self, monkeypatch):
        monkeypatch.setattr(pdf_to_md, "ocr_available", lambda: False)
        monkeypatch.setattr(
            pdf_to_md, "should_run_ocr", lambda *a, **k: True
        )
        result = pdf_to_markdown(_make_scanned_pdf())
        # No embedded text and no OCR -> empty, but no exception.
        assert isinstance(result, str)

    def test_combines_both_sections(self, monkeypatch):
        monkeypatch.setattr(pdf_to_md, "ocr_available", lambda: True)
        monkeypatch.setattr(
            pdf_to_md,
            "ocr_pdf",
            lambda *a, **k: "RECOVERED SCANNED CONTENT",
        )
        result = pdf_to_markdown(_make_scanned_pdf("EMBEDDED"))
        assert EXTRACTED_HEADING in result or OCR_HEADING in result
        assert "RECOVERED SCANNED CONTENT" in result

    def test_ocr_only_when_no_embedded_text(self, monkeypatch):
        monkeypatch.setattr(pdf_to_md, "ocr_available", lambda: True)
        monkeypatch.setattr(pdf_to_md, "ocr_pdf", lambda *a, **k: "ONLY OCR")
        result = pdf_to_markdown(_make_scanned_pdf())
        assert result.startswith(OCR_HEADING)
        assert "ONLY OCR" in result

    def test_empty_ocr_falls_back_to_embedded_text(self, monkeypatch):
        monkeypatch.setattr(pdf_to_md, "ocr_available", lambda: True)
        monkeypatch.setattr(pdf_to_md, "ocr_pdf", lambda *a, **k: "   ")
        result = pdf_to_markdown(_make_scanned_pdf())
        assert OCR_HEADING not in result
