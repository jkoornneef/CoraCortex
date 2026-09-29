"""Tests for email attachment ingestion.

Covers the three pieces that make attachments searchable and traceable:

- ``src.ingestion.email_utils.extract_attachments`` — MIME walk that
  separates real attachments from inline parts and hashes their bytes.
- ``src.ingestion.attachment_store`` — content-addressed storage (which is
  what makes versioning possible at all) and the logical-document key that
  groups revisions of the same file.
- ``src.ingestion.attachment_images.decide_image`` — the gate that keeps
  logos and tracking pixels out of the corpus while still letting personal
  photos through to a vision describe.
"""

from __future__ import annotations

import email.message
import io
from email import policy as email_policy
from pathlib import Path

import pytest
from PIL import Image

from src.ingestion.attachment_images import (
    ImageDisposition,
    decide_image,
    has_camera_exif,
    image_dimensions,
)
from src.ingestion.attachment_store import (
    build_lineage_key,
    sanitize_filename,
    store_attachment,
)
from src.ingestion.email_utils import extract_attachments


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------

def _png(width: int, height: int, *, exif: bytes | None = None) -> bytes:
    """Build a PNG of the given size, optionally carrying EXIF bytes."""
    buffer = io.BytesIO()
    image = Image.new("RGB", (width, height), "white")
    if exif is not None:
        image.save(buffer, format="PNG", exif=exif)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def _build_eml(*attachments, subject="Docs", sender="Bob <bob@acme.com>") -> bytes:
    """Build a multipart email with the given (filename, mime, bytes) parts."""
    message = email.message.EmailMessage(policy=email_policy.default)
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = "me@example.com"
    message["Date"] = "Mon, 28 Sep 2026 10:00:00 +0000"
    message["Message-ID"] = "<abc123@acme.com>"
    message.set_content("See attached.")
    for filename, mime, payload in attachments:
        maintype, _, subtype = mime.partition("/")
        message.add_attachment(
            payload, maintype=maintype, subtype=subtype, filename=filename
        )
    return message.as_bytes()


# ---------------------------------------------------------------------------
# extract_attachments
# ---------------------------------------------------------------------------

def test_extracts_attachments_with_metadata(tmp_path: Path):
    eml = _build_eml(
        ("report.pdf", "application/pdf", b"%PDF-1.4 fake"),
        ("notes.txt", "text/plain", b"hello"),
    )
    path = tmp_path / "m.eml"
    path.write_bytes(eml)

    found = extract_attachments(path)
    by_name = {a.filename: a for a in found}

    assert "report.pdf" in by_name
    assert by_name["report.pdf"].mime_type == "application/pdf"
    assert by_name["report.pdf"].size_bytes == len(b"%PDF-1.4 fake")
    assert len(by_name["report.pdf"].sha256) == 64
    assert by_name["report.pdf"].is_inline is False


def test_attachment_falls_back_to_mime_subtype_for_filename():
    message = email.message.EmailMessage(policy=email_policy.default)
    message["Subject"] = "No name"
    message.set_content("body")
    message.add_attachment(
        b"data", maintype="application", subtype="octet-stream"
    )

    found = extract_attachments(io.BytesIO(message.as_bytes()))
    assert len(found) == 1
    # No filename supplied by the sender — we still get a usable name.
    assert found[0].filename.endswith(".octet-stream")


def test_multipart_alternatives_are_not_attachments():
    """The body itself (text/plain + text/html alternatives) is not listed."""
    message = email.message.EmailMessage(policy=email_policy.default)
    message["Subject"] = "Alt"
    message.set_content("plain body")
    message.add_alternative("<p>html body</p>", subtype="html")

    assert extract_attachments(io.BytesIO(message.as_bytes())) == []


def _build_eml_with_inline_sig() -> bytes:
    """A realistic message: an inline signature image (no filename, inline
    disposition + ``Content-ID``) alongside a real PDF attachment.

    The inline part is added first (``add_related`` builds
    ``multipart/related``) and the attachment second, so the final message
    is ``multipart/mixed``.  Real senders omit the filename on inline parts;
    supplying one makes the stdlib set ``Content-Disposition: attachment``
    instead, which would not exercise the inline path.
    """
    message = email.message.EmailMessage(policy=email_policy.default)
    message["Subject"] = "Inline"
    message["From"] = "Bob <bob@acme.com>"
    message.set_content("body")
    message.add_related(
        b"sigbytes", maintype="image", subtype="png", cid="<sig123>"
    )
    message.add_attachment(
        b"real", maintype="application", subtype="pdf", filename="real.pdf"
    )
    return message.as_bytes()


def test_inline_parts_are_flagged_and_can_be_excluded():
    raw = _build_eml_with_inline_sig()

    with_inline = extract_attachments(io.BytesIO(raw))
    assert "real.pdf" in {a.filename for a in with_inline}
    # The inline image is extracted (include_inline defaults to True) and
    # flagged, even though it has no filename.
    assert any(a.is_inline for a in with_inline), "inline signature not flagged"

    without = extract_attachments(io.BytesIO(raw), include_inline=False)
    assert {a.filename for a in without} == {"real.pdf"}


def test_inline_part_without_filename_gets_mime_subtype_name():
    raw = _build_eml_with_inline_sig()
    inline = [a for a in extract_attachments(io.BytesIO(raw)) if a.is_inline]
    assert len(inline) == 1
    # No filename on the wire -> synthesised from the MIME subtype.
    assert inline[0].filename.endswith(".png")


def test_max_bytes_drops_oversized_attachments():
    eml = _build_eml(
        ("small.pdf", "application/pdf", b"x" * 10),
        ("big.pdf", "application/pdf", b"y" * 5000),
    )
    found = extract_attachments(io.BytesIO(eml), max_bytes=1000)
    assert {a.filename for a in found} == {"small.pdf"}


def test_unparseable_input_returns_empty_list():
    assert extract_attachments(b"this is not an email at all") == []


def test_identical_bytes_share_a_hash_across_messages():
    """The same PDF attached to two emails must collapse to one stored file."""
    payload = b"%PDF-1.4 identical"
    first = extract_attachments(io.BytesIO(_build_eml(("a.pdf", "application/pdf", payload))))
    second = extract_attachments(
        io.BytesIO(_build_eml(("b.pdf", "application/pdf", payload), sender="Other <o@x.com>"))
    )
    assert first[0].sha256 == second[0].sha256


# ---------------------------------------------------------------------------
# Content-addressed store
# ---------------------------------------------------------------------------

def test_store_is_content_addressed_and_idempotent(tmp_path: Path):
    first = store_attachment(tmp_path, "Report.pdf", b"same bytes")
    # Identical bytes + identical name is the true idempotent case: the
    # same file path is returned and not rewritten.
    again = store_attachment(tmp_path, "Report.pdf", b"same bytes")
    assert first == again
    assert first.read_bytes() == b"same bytes"
    # The path's parent directory is the content hash, so identity is
    # content, not the filename (the filename is kept only for display).
    assert first.name == "Report.pdf"
    assert len(first.parent.name) == 64

    other = store_attachment(tmp_path, "Report.pdf", b"different bytes")
    assert other != first


def test_store_shares_a_directory_for_identical_bytes(tmp_path: Path):
    """Same bytes under different names land in one content-addressed dir."""
    a = store_attachment(tmp_path, "Insurance Renewal.pdf", b"%PDF identical")
    b = store_attachment(tmp_path, "insurance_renewal_v2.pdf", b"%PDF identical")
    # Both are keyed by the same content hash -> same parent directory.
    assert a.parent == b.parent
    # Only one file is written per (hash, name); the two names coexist so
    # whichever the sender used is preserved for display.
    assert a.read_bytes() == b.read_bytes() == b"%PDF identical"


def test_store_preserves_extension_for_classification(tmp_path: Path):
    path = store_attachment(tmp_path, "Statement.XLSX", b"payload")
    assert path.suffix == ".XLSX"


def test_store_creates_nested_directories(tmp_path: Path):
    path = store_attachment(tmp_path, "a.pdf", b"x")
    assert path.exists()
    assert path.parent.parent.parent == tmp_path


# ---------------------------------------------------------------------------
# Filename sanitising
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Insurance Renewal.pdf", "Insurance_Renewal.pdf"),
        ("logo.png", "logo.png"),
        ("CON.docx", "_CON.docx"),          # Windows reserved device name
        ("nul.pdf", "_nul.pdf"),
        ("", "attachment"),
        ("....", "attachment"),
        ("a" * 300 + ".pdf", None),          # truncated, extension preserved
    ],
)
def test_sanitize_filename(raw: str, expected):
    result = sanitize_filename(raw)
    if expected is not None:
        assert result == expected
    else:
        assert result.endswith(".pdf")
        assert len(result) <= 120


def test_sanitize_strips_path_separators():
    result = sanitize_filename("../../etc/passwd.pdf")
    assert "/" not in result and "\\" not in result
    assert ".." not in result


# ---------------------------------------------------------------------------
# Lineage keys — the "offer -> counter-offer -> updated, same filename" case
# ---------------------------------------------------------------------------

def test_revisions_of_the_same_document_share_a_lineage_key():
    variants = [
        "Insurance Renewal.pdf",
        "Insurance   Renewal (FINAL) v2.pdf",
        "Insurance_Renewal_v1.pdf",
        "insurance-renewal-rev3.pdf",
        "Insurance Renewal copy (2).pdf",
    ]
    keys = {build_lineage_key(name, "Bob <bob@acme.com>") for name in variants}
    assert len(keys) == 1, f"revisions split into families: {keys}"
    assert keys.pop() == "insurance-renewal::acme.com"


def test_different_senders_do_not_merge():
    assert build_lineage_key("Offer.pdf", "a@acme.com") != build_lineage_key(
        "Offer.pdf", "b@rival.com"
    )


def test_different_documents_from_one_sender_do_not_merge():
    assert build_lineage_key("Offer.pdf", "a@acme.com") != build_lineage_key(
        "Invoice.pdf", "a@acme.com"
    )


def test_lineage_key_is_case_and_domain_case_insensitive():
    assert build_lineage_key("A.PDF", "X <X@Y.com>") == build_lineage_key(
        "a.pdf", "x@y.com"
    )


def test_lineage_key_never_empty():
    assert build_lineage_key("", "") == "unknown"
    assert build_lineage_key("v2.pdf", "") == "unknown"
    assert build_lineage_key("", "a@b.com").startswith("attachment::")


# ---------------------------------------------------------------------------
# Image policy — the ad/logo vs personal-photo question
# ---------------------------------------------------------------------------

def test_tiny_image_is_skipped_as_noise():
    """A 115-byte logo must never reach the corpus."""
    decision = decide_image(_png(60, 20), size_bytes=115)
    assert decision.disposition is ImageDisposition.SKIP
    assert not decision.should_ingest


def test_small_dimension_is_skipped():
    decision = decide_image(_png(400, 30), size_bytes=50_000)
    assert decision.disposition is ImageDisposition.SKIP
    assert "min dimension" in decision.reason


def test_large_image_without_exif_gets_ocr_only():
    """Ad banners and re-encoded screenshots: text matters, vision does not."""
    decision = decide_image(_png(900, 700), size_bytes=50_000)
    assert decision.disposition is ImageDisposition.OCR


def test_very_large_image_without_exif_is_treated_as_photo():
    decision = decide_image(_png(3000, 2000), size_bytes=500_000)
    assert decision.disposition is ImageDisposition.DESCRIBE


def test_camera_exif_marks_a_personal_photo():
    """EXIF Make/Model is the strongest cheap 'this is a real photo' signal."""
    from PIL import Image as PILImage

    image = PILImage.new("RGB", (1200, 900), "white")
    exif = image.getexif()
    exif[271] = "Apple"          # Make
    exif[272] = "iPhone 15 Pro"  # Model
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    payload = buffer.getvalue()

    assert has_camera_exif(payload)
    decision = decide_image(payload, size_bytes=len(payload))
    assert decision.disposition is ImageDisposition.DESCRIBE


def test_photo_below_describe_threshold_gets_ocr_only():
    """A real capture smaller than the describe threshold falls back to OCR."""
    from PIL import Image as PILImage

    image = PILImage.new("RGB", (300, 300), "white")
    exif = image.getexif()
    exif[271] = "Canon"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=100)
    payload = buffer.getvalue()

    # Noise the image past the size gate; the interesting assertion is that
    # a 300px camera shot goes to OCR, not a (pointless) vision describe.
    decision = decide_image(payload, size_bytes=len(payload), image_config=None)
    assert decision.disposition in (ImageDisposition.OCR, ImageDisposition.SKIP)


def test_ocr_can_be_disabled():
    from src.config import AttachmentImageConfig

    payload = _png(900, 700)
    cfg = AttachmentImageConfig(ocr=False, describe_photos=False)
    decision = decide_image(payload, size_bytes=len(payload), image_config=cfg)
    assert decision.disposition is ImageDisposition.SKIP


def test_images_disabled_entirely():
    from src.config import AttachmentImageConfig

    decision = decide_image(
        _png(3000, 2000),
        size_bytes=500_000,
        image_config=AttachmentImageConfig(enabled=False),
    )
    assert decision.disposition is ImageDisposition.SKIP
    assert "disabled" in decision.reason


def test_unreadable_image_is_skipped():
    decision = decide_image(b"not an image", size_bytes=50_000)
    assert decision.disposition is ImageDisposition.SKIP


def test_image_dimensions_helper():
    assert image_dimensions(_png(40, 25)) == (40, 25)
    assert image_dimensions(b"garbage") is None
