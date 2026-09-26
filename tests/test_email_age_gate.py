"""Tests for the email age gate (app.yaml: ``email.maximum_age_days``).

Covers:
- config parsing (top-level ``email:`` block and ``smtp_imap.email:`` fallback)
- date helpers (``parse_email_date`` / ``is_email_too_old`` / ``peek_email_date``)
- per-message skip at ingest time (before hashing/chunking/embedding)
- directory-synced .eml files
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from email.utils import formatdate
from pathlib import Path

from src.config import AppConfig
from src.ingestion.email_utils import (
    is_email_too_old,
    parse_email_date,
    peek_email_date,
)
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.plugins.base import PluginDocument


NOW = datetime(2026, 9, 25, 12, 0, 0)

# Way older than any sane maximum_age_days
OLD_DATE = formatdate(time.time() - 200 * 86400, localtime=True)
RECENT_DATE = formatdate(time.time() - 3 * 86400, localtime=True)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

def _load_config(tmp_path: Path, body: str) -> AppConfig:
    config_file = tmp_path / "app.yaml"
    config_file.write_text(body, encoding="utf-8")
    return AppConfig.from_file(str(config_file))


def test_maximum_age_days_parsed_from_top_level_email_block(tmp_path):
    config = _load_config(tmp_path, "email:\n  maximum_age_days: 45\n")
    assert config.email_max_age_days == 45


def test_maximum_age_days_falls_back_to_smtp_imap_block(tmp_path):
    config = _load_config(
        tmp_path, "smtp_imap:\n  email:\n    maximum_age_days: 30\n"
    )
    assert config.email_max_age_days == 30


def test_maximum_age_days_defaults_to_zero(tmp_path):
    config = _load_config(tmp_path, "app:\n  name: test\n")
    assert config.email_max_age_days == 0
    assert AppConfig().email_max_age_days == 0


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def test_parse_email_date_normalises_to_naive_utc():
    parsed = parse_email_date("Tue, 15 Sep 2026 10:00:00 -0400")
    assert parsed == datetime(2026, 9, 15, 14, 0, 0)
    assert parsed.tzinfo is None


def test_parse_email_date_rejects_missing_or_garbage():
    assert parse_email_date("") is None
    assert parse_email_date(None) is None
    assert parse_email_date("not a date at all") is None


def test_is_email_too_old_threshold_and_disable():
    assert is_email_too_old("Tue, 01 Jun 2020 10:00:00 +0000", 90, now=NOW)
    assert not is_email_too_old("Wed, 24 Sep 2026 10:00:00 +0000", 90, now=NOW)
    # 0 disables the gate
    assert not is_email_too_old("Tue, 01 Jun 2020 10:00:00 +0000", 0, now=NOW)
    # Unparseable/missing dates fail open — ingest rather than drop
    assert not is_email_too_old("", 90, now=NOW)
    assert not is_email_too_old("garbage", 90, now=NOW)


def test_is_email_too_old_boundary_uses_one_day_slack():
    # Cutoff is now - (max_age_days + 1 day): exactly 91 days old is fine,
    # anything older than that is dropped (±1 day timezone tolerance).
    just_inside = (NOW - timedelta(days=91)).strftime("%a, %d %b %Y %H:%M:%S +0000")
    just_outside = (NOW - timedelta(days=91, seconds=1)).strftime(
        "%a, %d %b %Y %H:%M:%S +0000"
    )
    assert not is_email_too_old(just_inside, 90, now=NOW)
    assert is_email_too_old(just_outside, 90, now=NOW)


def test_peek_email_date_reads_header_only(tmp_path):
    eml = tmp_path / "message.eml"
    eml.write_bytes(
        b"From: a@example.com\r\n"
        b"Date: Tue, 15 Sep 2026 10:00:00 -0400\r\n"
        b"Subject: hi\r\n"
        b"\r\n"
        b"body text\r\n"
    )
    assert peek_email_date(eml) == "Tue, 15 Sep 2026 10:00:00 -0400"
    assert peek_email_date(tmp_path / "missing.eml") == ""


# ---------------------------------------------------------------------------
# Ingest gate (individual message level)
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
    def __init__(self, path: Path, content: str, date: str = ""):
        self._path = path
        self._content = content
        self._date = date

    def discover_documents(self):
        yield self._path

    def load_document(self, file_path: Path) -> PluginDocument:
        metadata = {"date": self._date} if self._date else {}
        return PluginDocument(
            file_path=file_path,
            content=self._content,
            source_type="email",
            plugin_metadata=metadata,
            file_name=file_path.name,
            file_size_bytes=len(self._content),
        )


class FakeRegistry:
    def __init__(self, plugin):
        self._plugin = plugin

    def get_plugin(self, plugin_id):
        return self._plugin


def _make_processor(tmp_path: Path, plugin, max_age_days: int = 0):
    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
        email_max_age_days=max_age_days,
    )
    processor = GenericDocumentProcessor(config, plugin_registry=FakeRegistry(plugin))
    processor.vector_db = FakeVectorStore()
    return processor


def test_old_email_is_skipped_at_ingest(tmp_path):
    eml = tmp_path / "old.eml"
    eml.write_bytes(b"raw eml")
    plugin = FakeEmailPlugin(eml, "Subject: ancient\n\n" + "body " * 50, date=OLD_DATE)

    processor = _make_processor(tmp_path, plugin, max_age_days=90)
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 0, "changed": 0, "unchanged": 0, "skipped": 1}
        assert processor.doc_db.count_documents() == 0
        assert processor.vector_db.items == {}
    finally:
        processor.close()


def test_recent_email_is_ingested(tmp_path):
    eml = tmp_path / "recent.eml"
    eml.write_bytes(b"raw eml")
    plugin = FakeEmailPlugin(eml, "Subject: fresh\n\n" + "body " * 50, date=RECENT_DATE)

    processor = _make_processor(tmp_path, plugin, max_age_days=90)
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 1, "changed": 0, "unchanged": 0, "skipped": 0}
        assert processor.doc_db.count_documents() == 1
    finally:
        processor.close()


def test_email_without_date_header_is_ingested(tmp_path):
    eml = tmp_path / "undated.eml"
    eml.write_bytes(b"raw eml")
    plugin = FakeEmailPlugin(eml, "Subject: no date\n\n" + "body " * 50, date="")

    processor = _make_processor(tmp_path, plugin, max_age_days=90)
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 1, "changed": 0, "unchanged": 0, "skipped": 0}
        assert processor.doc_db.count_documents() == 1
    finally:
        processor.close()


def test_old_email_ingested_when_gate_disabled(tmp_path):
    eml = tmp_path / "old.eml"
    eml.write_bytes(b"raw eml")
    plugin = FakeEmailPlugin(eml, "Subject: ancient\n\n" + "body " * 50, date=OLD_DATE)

    processor = _make_processor(tmp_path, plugin, max_age_days=0)
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 1, "changed": 0, "unchanged": 0, "skipped": 0}
    finally:
        processor.close()


def test_directory_sync_skips_old_eml_files(tmp_path):
    source_dir = tmp_path / "mail"
    source_dir.mkdir()
    old_eml = source_dir / "old.eml"
    old_eml.write_bytes(
        b"From: a@example.com\r\n"
        b"Date: Tue, 01 Jun 2020 10:00:00 +0000\r\n"
        b"Subject: ancient\r\n"
        b"\r\n"
        + b"body " * 30
        + b"\r\n"
    )

    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
        email_max_age_days=90,
    )
    processor = GenericDocumentProcessor(config)
    processor.vector_db = FakeVectorStore()
    try:
        result = processor.sync_directory(source_dir, "email")
        assert str(old_eml) in result["skipped"]
        assert result["new"] == []
        assert result["changed"] == []
        assert processor.doc_db.count_documents() == 0
    finally:
        processor.close()


# ---------------------------------------------------------------------------
# Daily retention purge (email-retention task)
# ---------------------------------------------------------------------------

def _index_email(processor: GenericDocumentProcessor, eml_path: Path, date: str) -> None:
    """Index one .eml through the fake plugin sweep (age-gate disabled)."""
    eml_path.parent.mkdir(parents=True, exist_ok=True)
    eml_path.write_bytes(b"raw eml bytes")
    processor.plugin_registry = FakeRegistry(
        FakeEmailPlugin(eml_path, "Subject: hello\n\n" + "body " * 50, date=date)
    )
    processor.process_plugin("email")


def _make_purge_processor(tmp_path: Path) -> GenericDocumentProcessor:
    # Ingest gate off: these tests index old mail on purpose and drive the
    # threshold explicitly through purge_old_email_documents().
    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
        email_max_age_days=0,
    )
    processor = GenericDocumentProcessor(config)
    processor.vector_db = FakeVectorStore()
    return processor


def test_purge_removes_expired_document_and_cache_file(tmp_path):
    cache_root = tmp_path / "email_cache"
    old_eml = cache_root / "old.eml"
    recent_eml = cache_root / "recent.eml"

    processor = _make_purge_processor(tmp_path)
    try:
        _index_email(processor, old_eml, OLD_DATE)
        _index_email(processor, recent_eml, RECENT_DATE)
        assert processor.doc_db.count_documents() == 2

        counts = processor.purge_old_email_documents(90, cache_roots=[cache_root])

        assert counts == {"documents": 1, "files": 1}
        assert processor.doc_db.count_documents() == 1
        assert not old_eml.exists()
        assert recent_eml.exists()
    finally:
        processor.close()


def test_purge_unindexes_but_keeps_files_outside_cache(tmp_path):
    user_eml = tmp_path / "kb_mail" / "user_mail.eml"

    processor = _make_purge_processor(tmp_path)
    try:
        _index_email(processor, user_eml, OLD_DATE)
        assert processor.doc_db.count_documents() == 1

        # Cache root doesn't even exist — user-managed file must survive
        counts = processor.purge_old_email_documents(
            90, cache_roots=[tmp_path / "email_cache"]
        )

        assert counts == {"documents": 1, "files": 0}
        assert processor.doc_db.count_documents() == 0
        assert user_eml.exists()
    finally:
        processor.close()


def test_purge_sweeps_stale_cache_files_never_indexed(tmp_path):
    """Cache files skipped by the ingest age gate still get cleaned up."""
    cache_root = tmp_path / "email_cache"
    cache_root.mkdir(parents=True)
    stale = cache_root / "stale.eml"
    fresh = cache_root / "fresh.eml"
    stale.write_bytes(
        b"From: a@example.com\r\n"
        b"Date: Tue, 01 Jun 2020 10:00:00 +0000\r\n"
        b"\r\nbody\r\n"
    )
    fresh.write_bytes(
        b"From: b@example.com\r\n"
        b"Date: " + formatdate(time.time() - 3 * 86400, localtime=True).encode()
        + b"\r\n\r\nbody\r\n"
    )

    processor = _make_purge_processor(tmp_path)
    try:
        counts = processor.purge_old_email_documents(90, cache_roots=[cache_root])
        assert counts == {"documents": 0, "files": 1}
        assert not stale.exists()
        assert fresh.exists()
    finally:
        processor.close()


def test_purge_uses_mtime_when_document_has_no_date_metadata(tmp_path):
    """Directory-synced .eml docs have no plugin metadata — fall back to mtime."""
    user_eml = tmp_path / "maildir" / "undated.eml"

    processor = _make_purge_processor(tmp_path)
    try:
        _index_email(processor, user_eml, date="")
        aged = time.time() - 200 * 86400
        os.utime(user_eml, (aged, aged))

        counts = processor.purge_old_email_documents(90, cache_roots=[])

        assert counts == {"documents": 1, "files": 0}
        assert processor.doc_db.count_documents() == 0
        assert user_eml.exists()
    finally:
        processor.close()


def test_purge_disabled_when_max_age_zero(tmp_path):
    cache_root = tmp_path / "email_cache"
    old_eml = cache_root / "old.eml"

    processor = _make_purge_processor(tmp_path)
    try:
        _index_email(processor, old_eml, OLD_DATE)

        counts = processor.purge_old_email_documents(0, cache_roots=[cache_root])

        assert counts == {"documents": 0, "files": 0}
        assert processor.doc_db.count_documents() == 1
        assert old_eml.exists()
    finally:
        processor.close()


def test_purge_is_idempotent(tmp_path):
    cache_root = tmp_path / "email_cache"
    old_eml = cache_root / "old.eml"

    processor = _make_purge_processor(tmp_path)
    try:
        _index_email(processor, old_eml, OLD_DATE)
        first = processor.purge_old_email_documents(90, cache_roots=[cache_root])
        second = processor.purge_old_email_documents(90, cache_roots=[cache_root])

        assert first == {"documents": 1, "files": 1}
        assert second == {"documents": 0, "files": 0}
        assert processor.doc_db.count_documents() == 0
    finally:
        processor.close()
