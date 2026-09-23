"""Tests for the unified mail path: materialize → shared EmailPlugin parse.

Covers:
- materialize_eml (tree layout, sanitization, idempotence)
- Gmail load_document: format=raw → cache .eml → EmailPlugin formatter
- Outlook load_document: /$value MIME → cache .eml → EmailPlugin formatter
- legacy virtual-path purge (gmail:/outlook: rows)
"""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import MagicMock

from src.google.gmail_plugin import GmailIngestionPlugin
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.ingestion.mail_cache import materialize_eml, sanitize_id
from src.microsoft.outlook_plugin import OutlookIngestionPlugin

from test_gmail_history_sync import FakeGmail

RAW_EML = (
    b"From: Alice <alice@example.com>\r\n"
    b"To: bob@example.com\r\n"
    b"Cc: carol@example.com\r\n"
    b"Subject: Unified mail test\r\n"
    b"Message-ID: <abc123@example.com>\r\n"
    b"Date: Tue, 22 Sep 2026 12:00:00 +0000\r\n"
    b"MIME-Version: 1.0\r\n"
    b"Content-Type: text/plain; charset=utf-8\r\n"
    b"\r\n"
    b"Hello from the unified ingest path.\r\n"
)


class TestMaterializeEml:
    def test_writes_provider_tree_and_sanitizes(self, tmp_path) -> None:
        mid = "AAMkAG/=+id"
        path = materialize_eml(tmp_path, "outlook", "inbox", mid, b"RAW")
        assert path == tmp_path / "outlook" / "inbox" / f"{sanitize_id(mid)}.eml"
        assert path.read_bytes() == b"RAW"
        assert "/" not in path.name and "=" not in path.name and "+" not in path.name

    def test_idempotent_for_identical_bytes(self, tmp_path) -> None:
        first = materialize_eml(tmp_path, "gmail", "INBOX", "m1", b"X")
        mtime = first.stat().st_mtime_ns
        second = materialize_eml(tmp_path, "gmail", "INBOX", "m1", b"X")
        assert first == second
        assert second.stat().st_mtime_ns == mtime  # not rewritten

    def test_overwrites_when_bytes_change(self, tmp_path) -> None:
        materialize_eml(tmp_path, "gmail", "INBOX", "m1", b"OLD")
        path = materialize_eml(tmp_path, "gmail", "INBOX", "m1", b"NEW")
        assert path.read_bytes() == b"NEW"

    def test_unsafe_id_falls_back(self, tmp_path) -> None:
        path = materialize_eml(tmp_path, "gmail", "INBOX", "///", b"X")
        assert path.name == "message.eml"


class _FakeOutlookClient:
    def __init__(self, mime: bytes, full_message: dict | None = None):
        self._mime = mime
        self._full = full_message or {}
        self.byte_paths: list[str] = []
        self.get_paths: list[str] = []

    def get_bytes(self, path: str, **kwargs) -> bytes:
        self.byte_paths.append(path)
        return self._mime

    def get(self, path: str, **kwargs) -> dict | None:
        self.get_paths.append(path)
        return self._full


class TestGmailMaterialize:
    def test_load_document_writes_cache_and_uses_email_plugin_parser(self, tmp_path) -> None:
        raw_b64 = base64.urlsafe_b64encode(RAW_EML).decode()
        gmail = FakeGmail(raw_message={"id": "m1", "raw": raw_b64})
        cache = tmp_path / "email_cache"
        plugin = GmailIngestionPlugin({
            "gmail_service": gmail,
            "labels": ["INBOX"],
            "max_results": 25,
            "history_id_path": str(tmp_path / "history.json"),
            "cache_path": str(cache),
        })

        doc = plugin.load_document(Path("gmail://m1"))

        expected = cache / "gmail" / "INBOX" / "m1.eml"
        assert doc.file_path == expected
        assert expected.read_bytes() == RAW_EML
        assert doc.source_type == "gmail"
        # Parsed by the shared EmailPlugin formatter (starts with "# subject")
        assert doc.content.startswith("# Unified mail test")
        assert "Hello from the unified ingest path." in doc.content
        assert "alice@example.com" in doc.content
        # Raw fetch used, not format=full
        assert gmail.get_calls[0]["format"] == "raw"
        assert gmail.get_calls[0]["id"] == "m1"

    def test_materialize_is_idempotent(self, tmp_path) -> None:
        raw_b64 = base64.urlsafe_b64encode(RAW_EML).decode()
        gmail = FakeGmail(raw_message={"id": "m1", "raw": raw_b64})
        plugin = GmailIngestionPlugin({
            "gmail_service": gmail,
            "history_id_path": str(tmp_path / "history.json"),
            "cache_path": str(tmp_path / "email_cache"),
        })
        p1 = plugin.materialize("m1")
        mtime = p1.stat().st_mtime_ns
        p2 = plugin.materialize("m1")
        assert p1 == p2 and p2.stat().st_mtime_ns == mtime


class TestOutlookMaterialize:
    def test_load_document_writes_mime_and_uses_email_plugin_parser(self, tmp_path) -> None:
        client = _FakeOutlookClient(RAW_EML)
        cache = tmp_path / "email_cache"
        plugin = OutlookIngestionPlugin({
            "graph_client": client,
            "folder": "inbox",
            "max_results": 25,
            "cache_path": str(cache),
        })

        doc = plugin.load_document(Path("outlook://g1"))

        expected = cache / "outlook" / "inbox" / "g1.eml"
        assert doc.file_path == expected
        assert expected.read_bytes() == RAW_EML
        assert doc.source_type == "outlook_mail"
        assert client.byte_paths == ["/me/messages/g1/$value"]
        assert doc.content.startswith("# Unified mail test")

    def test_fetch_message_helper_for_chat_routing(self, tmp_path) -> None:
        full = {
            "id": "g1",
            "subject": "Hi there",
            "from": {"emailAddress": {"address": "alice@example.com", "name": "Alice"}},
            "body": {"content": "yo", "contentType": "text"},
        }
        client = _FakeOutlookClient(RAW_EML, full_message=full)
        plugin = OutlookIngestionPlugin({
            "graph_client": client,
            "folder": "inbox",
            "cache_path": str(tmp_path / "email_cache"),
        })

        msg = plugin.fetch_message("g1")
        assert msg["subject"] == "Hi there"
        assert client.get_paths == ["/me/messages/g1"]


class _FakeDocDB:
    """Minimal DocumentDB stand-in for purge tests."""

    def __init__(self, rows: list[tuple[int, str]]):
        self.rows = rows
        self.deleted: list[int] = []

    def list_documents_with_prefix(self, prefix: str) -> list[dict]:
        return [
            {"id": doc_id, "file_path": path}
            for doc_id, path in self.rows
            if path.startswith(prefix)
        ]

    def delete_document(self, doc_id: int) -> None:
        self.deleted.append(doc_id)
        self.rows = [r for r in self.rows if r[0] != doc_id]


class TestPurgeVirtualMailDocs:
    def test_purges_only_prefixed_rows_and_their_vectors(self) -> None:
        proc = object.__new__(GenericDocumentProcessor)
        proc.vector_db = MagicMock()
        proc.doc_db = _FakeDocDB([
            (1, "gmail:\\1a0cb0dc"),
            (2, "outlook://msg9"),
            (3, "data\\email_cache\\gmail\\INBOX\\1a0cb0dc.eml"),
            (4, "kb\\notes.md"),
        ])

        removed = proc.purge_documents_with_prefix("gmail:", "outlook:")

        assert removed == 2
        assert sorted(proc.doc_db.deleted) == [1, 2]
        # Vectors removed only for purged doc ids
        assert proc.vector_db.delete.call_count == 2
        proc.vector_db.delete.assert_any_call(where={"doc_id": {"$eq": 1}})
        proc.vector_db.delete.assert_any_call(where={"doc_id": {"$eq": 2}})
        # Survivors untouched
        assert {row[0] for row in proc.doc_db.rows} == {3, 4}

    def test_purge_requires_vector_db(self) -> None:
        proc = object.__new__(GenericDocumentProcessor)
        proc.vector_db = None
        proc.doc_db = _FakeDocDB([])
        try:
            proc.purge_documents_with_prefix("gmail:")
            raised = False
        except RuntimeError:
            raised = True
        assert raised
