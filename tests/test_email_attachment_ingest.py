"""Integration tests for email attachment ingestion end-to-end.

These exercise the whole path: an ``.eml`` is loaded by a plugin, stored as
an email document, and its attachments are extracted, persisted to the
content-addressed store, converted, and indexed as **their own documents**
carrying parent-email provenance and revision lineage.

Uses the same fake vector store / plugin doubles as ``test_email_age_gate``
so no embedding model or network is required.
"""

from __future__ import annotations

import email.message
import io
import sqlite3
from email import policy as email_policy
from pathlib import Path

import pytest

from src.config import AppConfig, AttachmentIngestConfig
from src.database.schema import DocumentDB
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.plugins.base import PluginDocument

DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

class FakeVectorStore:
    def __init__(self):
        self.items = {}

    def add_documents(self, ids, documents, metadatas):
        self.items[ids[0]] = (documents[0], metadatas[0])

    add = add_documents

    def delete(self, where):
        doc_id = where["doc_id"]["$eq"]
        self.items = {
            key: value
            for key, value in self.items.items()
            if value[1].get("doc_id") != doc_id
        }


class FakeEmailPlugin:
    """Loads an .eml from disk via the real email→markdown converter."""

    def __init__(self, path: Path):
        self._path = path

    def discover_documents(self):
        yield self._path

    def load_document(self, file_path: Path) -> PluginDocument:
        from src.ingestion.email_to_md import email_to_markdown

        raw = Path(file_path).read_bytes()
        msg = email.message_from_bytes(raw, policy=email_policy.default)
        return PluginDocument(
            file_path=file_path,
            content=email_to_markdown(raw),
            source_type="email",
            plugin_metadata={
                "subject": str(msg.get("Subject", "")),
                "sender": str(msg.get("From", "")),
                "date": str(msg.get("Date", "")),
                "message_id": str(msg.get("Message-ID", "")),
            },
            file_name=file_path.name,
            file_size_bytes=len(raw),
        )

    def validate_config(self):
        return True


class FakeRegistry:
    def __init__(self, plugin):
        self._plugin = plugin

    def get_plugin(self, plugin_id):
        return self._plugin


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _real_docx(text: str = "") -> bytes:
    import docx

    document = docx.Document()
    document.add_heading("Service Contract", 1)
    document.add_paragraph(
        text
        or "This agreement covers consulting services for a term of twelve months."
    )
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _real_xlsx() -> bytes:
    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Statement"
    sheet.append(["Date", "Description", "Amount"])
    sheet.append(["2026-01-15", "Opening balance", 1200])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _real_pdf(width: float = 200) -> bytes:
    from PyPDF2 import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=width, height=width)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _write_eml(path: Path, attachments, *, sender="Bob <bob@acme.com>") -> Path:
    message = email.message.EmailMessage(policy=email_policy.default)
    message["Subject"] = "Your renewal documents"
    message["From"] = sender
    message["To"] = "me@example.com"
    message["Date"] = "Mon, 28 Sep 2026 10:00:00 +0000"
    message["Message-ID"] = f"<{path.stem}@acme.com>"
    message.set_content("Please find the documents attached.")
    for filename, mime, payload in attachments:
        maintype, _, subtype = mime.partition("/")
        message.add_attachment(
            payload, maintype=maintype, subtype=subtype, filename=filename
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(message.as_bytes())
    return path


def _make_processor(tmp_path: Path, plugin, attachments_cfg=None):
    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
        email_attachments=(
            attachments_cfg
            if attachments_cfg is not None
            else AttachmentIngestConfig(root=str(tmp_path / "attachments"))
        ),
    )
    processor = GenericDocumentProcessor(
        config, plugin_registry=FakeRegistry(plugin)
    )
    processor.vector_db = FakeVectorStore()
    return processor


def _documents(db: DocumentDB) -> list[dict]:
    """All document rows as dicts (DocumentDB has no public list-all).

    Only real ``documents`` columns are selected; ``file_type`` and friends
    live in Chroma/plugin metadata, not this table.
    """
    path = db.conn.execute("PRAGMA database_list").fetchone()[2]
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT id, file_path, file_name, source_type FROM documents"
        ).fetchall()
    finally:
        conn.close()
    return [
        {
            "id": r[0], "file_path": r[1], "file_name": r[2],
            "source_type": r[3],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_docx_attachment_becomes_its_own_document(tmp_path: Path):
    eml = _write_eml(
        tmp_path / "cache" / "m1.eml",
        [("Service Contract.docx", DOCX_MIME, _real_docx())],
    )
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml))

    processor.process_plugin("email")

    docs = _documents(processor.doc_db)
    # One email document + one attachment document.
    assert len(docs) == 2, [d["file_name"] for d in docs]

    attachment = next(d for d in docs if d["file_name"] == "Service Contract.docx")
    meta = processor.doc_db.get_plugin_metadata(attachment["id"])
    assert meta["attachment_filename"] == "Service Contract.docx"
    assert meta["parent_email_subject"] == "Your renewal documents"
    assert "bob@acme.com" in meta["parent_email_sender"]
    # Provenance keys are scalars so they survive the Chroma metadata filter.
    for key in ("parent_email_message_id", "content_sha256", "logical_doc_key"):
        assert isinstance(meta[key], str)


def test_xlsx_attachment_is_converted_to_a_table(tmp_path: Path):
    eml = _write_eml(
        tmp_path / "cache" / "m1.eml",
        [("Statement.xlsx", XLSX_MIME, _real_xlsx())],
    )
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml))
    processor.process_plugin("email")

    docs = _documents(processor.doc_db)
    attachment = next(d for d in docs if d["file_name"] == "Statement.xlsx")
    assert attachment["source_type"] == "email"

    # The stored text made it into the vector store as a markdown table.
    joined = "\n".join(text for text, _ in processor.vector_db.items.values())
    assert "## Statement" in joined
    assert "Opening balance" in joined


def test_multiple_attachments_each_get_their_own_document(tmp_path: Path):
    eml = _write_eml(
        tmp_path / "cache" / "m1.eml",
        [
            ("Contract.docx", DOCX_MIME, _real_docx("A contract for consulting work.")),
            ("Bank.xlsx", XLSX_MIME, _real_xlsx()),
            ("Policy.pdf", "application/pdf", _real_pdf()),
        ],
    )
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml))
    processor.process_plugin("email")

    docs = _documents(processor.doc_db)
    names = {d["file_name"] for d in docs}
    assert "m1.eml" in names
    # The blank PDF yields no text and is skipped; the two Office files land.
    assert "Contract.docx" in names
    assert "Bank.xlsx" in names
    # Every attachment traces back to the same parent message.
    for doc in docs:
        if doc["file_name"].endswith(".eml"):
            continue
        meta = processor.doc_db.get_plugin_metadata(doc["id"])
        assert meta["parent_email_message_id"].startswith("<m1@acme.com>")


def test_attachments_respect_the_enabled_flag(tmp_path: Path):
    eml = _write_eml(
        tmp_path / "cache" / "m1.eml",
        [("Contract.docx", DOCX_MIME, _real_docx("A contract for consulting work."))],
    )
    processor = _make_processor(
        tmp_path,
        FakeEmailPlugin(eml),
        attachments_cfg=AttachmentIngestConfig(
            enabled=False, root=str(tmp_path / "attachments")
        ),
    )
    processor.process_plugin("email")

    names = {d["file_name"] for d in _documents(processor.doc_db)}
    assert names == {"m1.eml"}


def test_reprocessing_the_same_email_is_idempotent(tmp_path: Path):
    eml = _write_eml(
        tmp_path / "cache" / "m1.eml",
        [("Contract.docx", DOCX_MIME, _real_docx("A contract for consulting work."))],
    )
    cfg = AttachmentIngestConfig(root=str(tmp_path / "attachments"))
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml), cfg)

    processor.process_plugin("email")
    first = _documents(processor.doc_db)
    processor.process_plugin("email")
    second = _documents(processor.doc_db)

    # A second pass must not duplicate the email or the attachment.
    assert len(first) == len(second) == 2
    assert {d["file_name"] for d in second} == {"m1.eml", "Contract.docx"}


def test_revision_chain_marks_the_newest_current(tmp_path: Path):
    """Offer -> counter-offer -> updated file with the same name.

    Both revisions arrive as ``.docx`` (a format that yields real text, so
    both are actually stored) but with different filenames that normalize to
    the same lineage key.
    """
    cfg = AttachmentIngestConfig(
        root=str(tmp_path / "attachments"), versioning=True
    )

    eml1 = _write_eml(
        tmp_path / "cache" / "first.eml",
        [("Offer.docx", DOCX_MIME, _real_docx("Initial offer at ten thousand dollars."))],
    )
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml1), cfg)
    processor.process_plugin("email")

    eml2 = _write_eml(
        tmp_path / "cache" / "second.eml",
        [("Offer (FINAL) v2.docx", DOCX_MIME, _real_docx("Counter offer at eight thousand dollars."))],
    )
    processor = _make_processor(tmp_path, FakeEmailPlugin(eml2), cfg)
    processor.process_plugin("email")

    docs = _documents(processor.doc_db)
    attachment_docs = [d for d in docs if d["file_name"].endswith(".docx")]
    assert len(attachment_docs) == 2, [d["file_name"] for d in attachment_docs]

    # Both revisions share the lineage key, and the newest is current.
    current = [
        d for d in attachment_docs
        if processor.doc_db.get_plugin_metadata(d["id"]).get("is_current") == "1"
    ]
    assert len(current) == 1, "exactly one revision should be current"
    assert current[0]["file_name"] == "Offer (FINAL) v2.docx"

    # History is retained, not overwritten.
    family = processor.doc_db.find_lineage("offer::acme.com")
    assert len(family) == 2

    # The new revision records what it replaced.
    supersedes = processor.doc_db.get_plugin_metadata(current[0]["id"])
    assert supersedes.get("supersedes")


def test_lineage_helpers_round_trip(tmp_path: Path):
    db = DocumentDB(str(tmp_path / "meta.db"))
    doc_id = db.insert_document(
        {
            "file_path": str(tmp_path / "a.pdf"),
            "file_name": "a.pdf",
            "file_size_bytes": 1,
            "source_type": "email",
            "detected_language": "en",
            "file_hash": "h1",
            "processed_at": "2026-09-29T00:00:00",
        }
    )
    db.set_metadata(doc_id, DocumentDB.LINEAGE_KEY, "offer::acme.com")
    db.set_metadata(doc_id, DocumentDB.CONTENT_HASH_KEY, "abc")

    assert db.find_lineage("offer::acme.com")[0]["id"] == doc_id
    assert db.find_lineage("nothing::here") == []
    assert db.find_by_metadata(DocumentDB.LINEAGE_KEY, "offer::acme.com")

    db.mark_lineage_current("offer::acme.com", doc_id)
    assert db.get_plugin_metadata(doc_id)[DocumentDB.IS_CURRENT_KEY] == "1"
    db.close()
