"""Tests for the shared per-file content dispatch.

One classifier + one extractor shared by local loose-folder ingest,
Google Drive and OneDrive (``src/ingestion/content_extract.py``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion import content_extract
from src.ingestion.content_extract import classify_payload, extract_content
from src.ingestion.conversion import ContentType


# ---------------------------------------------------------------------------
# classify_payload
# ---------------------------------------------------------------------------

def test_text_is_detected_by_mime_and_suffix():
    assert classify_payload("text/plain", "notes.txt") is None
    assert classify_payload("text/markdown", "README") is None
    assert classify_payload("application/json", "data.bin") is None
    assert classify_payload("", "recipe.MD") is None  # suffix, case-insensitive


def test_html_classifies_as_html():
    assert classify_payload("text/html", "page") == ContentType.HTML
    assert classify_payload("", "page.htm") == ContentType.HTML


def test_binary_families_classify_to_converters():
    assert classify_payload("application/pdf", "x") == ContentType.PDF
    assert classify_payload("", "photo.jpg") == ContentType.IMAGE
    assert classify_payload("image/png", "noext") == ContentType.IMAGE
    assert classify_payload("", "track.mp3") == ContentType.AUDIO
    assert classify_payload("audio/flac", "noext") == ContentType.AUDIO
    assert classify_payload("", "clip.mp4") == ContentType.AUDIO  # local parity
    assert classify_payload("message/rfc822", "noext") == ContentType.EMAIL
    assert classify_payload("", "mail.eml") == ContentType.EMAIL


def test_svg_is_text_not_image():
    assert classify_payload("image/svg+xml", "logo.svg") is None


def test_ooxml_office_has_converters():
    # .docx / .xlsx / .pptx now have registered converters (email attachment
    # ingestion), so they route to converters rather than being rejected.
    assert classify_payload(
        "application/vnd.openxmlformats-officedocument"
        ".wordprocessingml.document",
        "report",
    ) == ContentType.DOCUMENT
    assert classify_payload(
        "application/vnd.openxmlformats-officedocument"
        ".spreadsheetml.sheet",
        "statement",
    ) == ContentType.SPREADSHEET
    assert classify_payload(
        "application/vnd.openxmlformats-officedocument"
        ".presentationml.presentation",
        "deck",
    ) == ContentType.PRESENTATION
    # Suffix-only routing (senders mislabel the MIME type).
    assert classify_payload("application/octet-stream", "report.docx") == (
        ContentType.DOCUMENT
    )
    assert classify_payload("application/octet-stream", "bank.xlsx") == (
        ContentType.SPREADSHEET
    )
    assert classify_payload("application/octet-stream", "deck.pptx") == (
        ContentType.PRESENTATION
    )


def test_unsupported_formats_raise():
    # Legacy binary Office formats still have no converter.
    with pytest.raises(ValueError, match="no text converter"):
        classify_payload("application/msword", "report.doc")
    with pytest.raises(ValueError, match="no text converter"):
        classify_payload("application/vnd.ms-powerpoint", "old.ppt")
    with pytest.raises(ValueError, match="no text converter"):
        classify_payload("application/vnd.ms-excel", "old.xls")
    # Graph reports .one files as application/octet-stream (seen live)
    with pytest.raises(ValueError, match="no text converter"):
        classify_payload("application/octet-stream", "Recipes.one", b"\x00\x01")
    with pytest.raises(ValueError, match="video"):
        classify_payload("video/x-matroska", "movie.mkv", b"\x00\x00")
    # …and a video mime with no helpful suffix
    with pytest.raises(ValueError, match="video"):
        classify_payload("video/webm", "clip", b"\x00\x00")


def test_unknown_type_decides_from_bytes():
    with pytest.raises(ValueError, match="unrecognised type"):
        classify_payload("application/octet-stream", "blob.dat", b"\x00\x01\x02")
    assert (
        classify_payload("application/octet-stream", "blob.dat", b"plain text")
        is None
    )
    # No payload to inspect → assume text (local path: suffix is authoritative)
    assert classify_payload("", "noextension", None) is None


# ---------------------------------------------------------------------------
# extract_content
# ---------------------------------------------------------------------------

def test_extract_text_from_bytes_and_path(tmp_path: Path):
    assert extract_content(
        b"hello world", file_name="notes.txt", mime_type="text/plain"
    ) == "hello world"

    path = tmp_path / "note.md"
    path.write_text("# Heading\n\nbody", encoding="utf-8")
    assert extract_content(path, file_name="note.md") == "# Heading\n\nbody"


def test_extract_decodes_bad_bytes_instead_of_raising():
    out = extract_content(
        b"caf\xe9 latin-1 bytes", file_name="notes.txt", mime_type="text/plain"
    )
    assert out is not None and "caf" in out


def test_extract_dispatches_binary_to_converter(monkeypatch):
    calls = []

    def fake_convert(input_type, output_type, data):
        calls.append((input_type, output_type, data))
        return "# extracted"

    monkeypatch.setattr(content_extract, "convert", fake_convert)
    out = extract_content(
        b"%PDF-1.7", file_name="report.pdf", mime_type="application/pdf"
    )
    assert out == "# extracted"
    assert calls == [(ContentType.PDF, ContentType.MARKDOWN, b"%PDF-1.7")]


def test_extract_returns_none_for_unsupported(monkeypatch):
    monkeypatch.setattr(
        content_extract, "convert", lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not convert an unsupported payload")
        )
    )
    assert (
        extract_content(b"PK\x03\x04", file_name="book.docx",
                        mime_type="application/zip")
        is None
    )


def test_extract_returns_none_when_conversion_is_empty(monkeypatch):
    monkeypatch.setattr(content_extract, "convert", lambda *a, **k: "   ")
    assert (
        extract_content(b"%PDF", file_name="scanned.pdf",
                        mime_type="application/pdf")
        is None
    )


def test_extract_html_uses_registered_converter():
    out = extract_content(
        b"<h1>Aruba</h1>", file_name="trip.html", mime_type="text/html"
    )
    assert out is not None
    assert "Aruba" in out


def test_extract_audio_never_indexes_garbage(monkeypatch):
    monkeypatch.setattr(content_extract, "convert", lambda *a, **k: "")
    assert (
        extract_content(b"ID3\x00\x00binary", file_name="song.mp3",
                        mime_type="audio/mpeg")
        is None
    )
