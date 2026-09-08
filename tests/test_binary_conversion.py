"""Tests for binary-source conversion handlers: PDF, image EXIF, MP3 tags."""

from __future__ import annotations

import io

import pytest

from src.ingestion.binary_io import to_stream, get_mtime
from src.ingestion.conversion import ContentType, convert, register_defaults, registry
from src.ingestion.exif_to_md import exif_to_markdown
from src.ingestion.mp3_to_md import mp3_tags_to_markdown
from src.ingestion.pdf_to_md import pdf_to_markdown

register_defaults()


# ---------------------------------------------------------------------------
# binary_io helpers
# ---------------------------------------------------------------------------

class TestToStream:
    def test_from_bytes(self):
        stream = to_stream(b"hello")
        assert stream.read() == b"hello"

    def test_from_bytearray(self):
        stream = to_stream(bytearray(b"hello"))
        assert stream.read() == b"hello"

    def test_from_path(self, tmp_path):
        f = tmp_path / "data.bin"
        f.write_bytes(b"payload")
        stream = to_stream(str(f))
        assert stream.read() == b"payload"

    def test_from_pathlike(self, tmp_path):
        f = tmp_path / "data.bin"
        f.write_bytes(b"payload")
        stream = to_stream(f)
        assert stream.read() == b"payload"

    def test_from_binary_stream(self):
        original = io.BytesIO(b"streamed")
        stream = to_stream(original)
        assert stream.read() == b"streamed"

    def test_rejects_text_stream(self):
        text_stream = io.StringIO("not binary")
        with pytest.raises(TypeError, match="binary"):
            to_stream(text_stream)

    def test_rejects_unsupported_type(self):
        with pytest.raises(TypeError, match="Unsupported input type"):
            to_stream(12345)


class TestGetMtime:
    def test_from_existing_path(self, tmp_path):
        f = tmp_path / "data.bin"
        f.write_bytes(b"x")
        assert get_mtime(str(f)) is not None

    def test_from_bytes_returns_none(self):
        assert get_mtime(b"raw bytes") is None


# ---------------------------------------------------------------------------
# Registry wiring
# ---------------------------------------------------------------------------

class TestBinaryHandlersRegistered:
    def test_pdf_to_md_registered(self):
        assert registry.has(ContentType.PDF, ContentType.MARKDOWN)

    def test_image_to_md_registered(self):
        assert registry.has(ContentType.IMAGE, ContentType.MARKDOWN)

    def test_audio_to_md_registered(self):
        assert registry.has(ContentType.AUDIO, ContentType.MARKDOWN)


# ---------------------------------------------------------------------------
# PDF conversion
# ---------------------------------------------------------------------------

class TestPdfToMarkdown:
    def _make_blank_pdf_bytes(self) -> bytes:
        import PyPDF2

        writer = PyPDF2.PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    def test_blank_pdf_returns_string(self):
        pdf_bytes = self._make_blank_pdf_bytes()
        result = pdf_to_markdown(pdf_bytes)
        assert isinstance(result, str)

    def test_blank_pdf_via_path(self, tmp_path):
        pdf_bytes = self._make_blank_pdf_bytes()
        pdf_path = tmp_path / "blank.pdf"
        pdf_path.write_bytes(pdf_bytes)
        result = pdf_to_markdown(str(pdf_path))
        assert isinstance(result, str)

    def test_via_convert_dispatch(self, tmp_path):
        pdf_bytes = self._make_blank_pdf_bytes()
        pdf_path = tmp_path / "blank.pdf"
        pdf_path.write_bytes(pdf_bytes)
        result = convert(ContentType.PDF, ContentType.MARKDOWN, str(pdf_path))
        assert isinstance(result, str)

    def test_corrupt_pdf_returns_empty(self):
        result = pdf_to_markdown(b"not a real pdf")
        assert result == ""


# ---------------------------------------------------------------------------
# Image EXIF conversion
# ---------------------------------------------------------------------------

class TestExifToMarkdown:
    def _make_test_jpeg_bytes(self, size=(64, 48)) -> bytes:
        from PIL import Image

        img = Image.new("RGB", size, color=(120, 40, 200))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return buf.getvalue()

    def test_dimensions_reported(self):
        jpeg_bytes = self._make_test_jpeg_bytes(size=(64, 48))
        result = exif_to_markdown(jpeg_bytes)
        assert "64 x 48" in result

    def test_returns_markdown_headings(self):
        jpeg_bytes = self._make_test_jpeg_bytes()
        result = exif_to_markdown(jpeg_bytes)
        assert "# Image Metadata" in result
        assert "## Camera" in result
        assert "## Location" in result

    def test_no_exif_shows_placeholder(self):
        jpeg_bytes = self._make_test_jpeg_bytes()
        result = exif_to_markdown(jpeg_bytes)
        assert "\u2014" in result  # em-dash placeholder for missing fields

    def test_via_path(self, tmp_path):
        jpeg_bytes = self._make_test_jpeg_bytes()
        img_path = tmp_path / "photo.jpg"
        img_path.write_bytes(jpeg_bytes)
        result = exif_to_markdown(str(img_path))
        assert "64 x 48" in result or "Dimensions" in result

    def test_via_convert_dispatch(self):
        jpeg_bytes = self._make_test_jpeg_bytes()
        result = convert(ContentType.IMAGE, ContentType.MARKDOWN, jpeg_bytes)
        assert "Image Metadata" in result

    def test_custom_heading(self):
        jpeg_bytes = self._make_test_jpeg_bytes()
        result = exif_to_markdown(jpeg_bytes, heading="My Vacation Photo")
        assert "# My Vacation Photo" in result


# ---------------------------------------------------------------------------
# MP3 tags conversion
# ---------------------------------------------------------------------------

class TestMp3TagsToMarkdown:
    def test_garbage_input_raises_value_error(self):
        with pytest.raises(ValueError, match="Could not parse MP3"):
            mp3_tags_to_markdown(b"not an mp3 file at all")

    def test_garbage_via_convert_dispatch_raises(self):
        with pytest.raises(ValueError):
            convert(ContentType.AUDIO, ContentType.MARKDOWN, b"garbage")

    def test_accepts_path_input_type(self, tmp_path):
        # Even invalid data should be read via path without a TypeError
        # (ValueError from mutagen is expected instead).
        bad_file = tmp_path / "fake.mp3"
        bad_file.write_bytes(b"not really mp3 data")
        with pytest.raises(ValueError):
            mp3_tags_to_markdown(str(bad_file))
