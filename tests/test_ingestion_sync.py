from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from src.config import AppConfig
from src.core.shutdown import request_shutdown, reset_shutdown
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.plugins.base import PluginDocument, PluginSkip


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


def make_processor(tmp_path: Path):
    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
    )
    processor = GenericDocumentProcessor(config)
    processor.vector_db = FakeVectorStore()
    return processor


def test_sync_directory_tracks_new_unchanged_changed_and_deleted(tmp_path):
    source_dir = tmp_path / "notes"
    source_dir.mkdir()
    note = source_dir / "note.md"
    note.write_text("Aruba travel notes with enough content to index reliably.", encoding="utf-8")

    processor = make_processor(tmp_path)
    try:
        first = processor.sync_directory(source_dir, "local")
        assert len(first["new"]) == 1
        assert processor.doc_db.count_documents() == 1

        second = processor.sync_directory(source_dir, "local")
        assert len(second["unchanged"]) == 1
        assert processor.doc_db.count_documents() == 1

        note.write_text("Updated Aruba travel notes with a changed destination detail.", encoding="utf-8")
        third = processor.sync_directory(source_dir, "local")
        assert len(third["changed"]) == 1
        assert processor.doc_db.count_documents() == 1

        note.unlink()
        fourth = processor.sync_directory(source_dir, "local")
        assert len(fourth["deleted"]) == 1
        assert processor.doc_db.count_documents() == 0
        assert processor.vector_db.items == {}
    finally:
        processor.close()


def test_sync_directory_can_run_from_worker_thread(tmp_path):
    source_dir = tmp_path / "notes"
    source_dir.mkdir()
    (source_dir / "note.md").write_text(
        "Worker-thread ingestion content with enough text to index reliably.",
        encoding="utf-8",
    )

    processor = make_processor(tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(processor.sync_directory, source_dir, "local").result()
        assert len(result["new"]) == 1
    finally:
        processor.close()


def test_sync_directory_repairs_document_without_vector_chunks(tmp_path):
    source_dir = tmp_path / "notes"
    source_dir.mkdir()
    note = source_dir / "note.md"
    note.write_text(
        "A document recorded in SQLite but missing its vector chunk should be repaired.",
        encoding="utf-8",
    )

    processor = make_processor(tmp_path)
    try:
        first = processor.sync_directory(source_dir, "local")
        assert len(first["new"]) == 1
        processor.vector_db.items = {}

        repaired = processor.sync_directory(source_dir, "local")
        assert len(repaired["changed"]) == 1
        assert len(processor.vector_db.items) == 1
    finally:
        processor.close()


class _FakePlugin:
    def __init__(self, path: Path, content: str):
        self._path = path
        self._content = content

    def discover_documents(self):
        yield self._path

    def load_document(self, file_path: Path) -> PluginDocument:
        return PluginDocument(
            file_path=file_path,
            content=self._content,
            source_type="email",
            plugin_metadata={},
            file_name=file_path.name,
            file_size_bytes=len(self._content),
        )


class _FakeRegistry:
    def __init__(self, plugin):
        self._plugin = plugin

    def get_plugin(self, plugin_id: str):
        return self._plugin


def test_process_plugin_counts_new_changed_unchanged(tmp_path):
    eml = tmp_path / "message.eml"
    eml.write_bytes(b"raw eml on disk - content comes from the plugin")
    plugin = _FakePlugin(eml, "Subject: hello\n\n" + "body " * 50)

    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
    )
    processor = GenericDocumentProcessor(
        config, plugin_registry=_FakeRegistry(plugin)
    )
    processor.vector_db = FakeVectorStore()
    try:
        first = processor.process_plugin("email")
        assert first == {"new": 1, "changed": 0, "unchanged": 0, "skipped": 0}
        assert processor.doc_db.count_documents() == 1

        # Same content again → cheap no-op, no duplicate rows or vectors
        second = processor.process_plugin("email")
        assert second == {"new": 0, "changed": 0, "unchanged": 1, "skipped": 0}
        assert processor.doc_db.count_documents() == 1
        assert len(processor.vector_db.items) == 1

        # Content edit → re-indexed in place
        plugin._content = "Subject: hello\n\n" + "updated " * 50
        third = processor.process_plugin("email")
        assert third == {"new": 0, "changed": 1, "unchanged": 0, "skipped": 0}
        assert processor.doc_db.count_documents() == 1
        assert len(processor.vector_db.items) == 1
    finally:
        processor.close()


def test_process_plugin_counts_plugin_skip(tmp_path):
    """A PluginSkip from load_document counts as skipped — nothing indexed."""
    eml = tmp_path / "message.eml"
    eml.write_bytes(b"binary blob the plugin refuses to decode")

    class _SkippingPlugin(_FakePlugin):
        def load_document(self, file_path):
            return PluginSkip("unsupported binary payload")

    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
    )
    processor = GenericDocumentProcessor(
        config, plugin_registry=_FakeRegistry(_SkippingPlugin(eml, ""))
    )
    processor.vector_db = FakeVectorStore()
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 0, "changed": 0, "unchanged": 0, "skipped": 1}
        assert processor.doc_db.count_documents() == 0
        assert processor.vector_db.items == {}
    finally:
        processor.close()


def test_reprocess_returns_status_and_dedupes_without_force(tmp_path):
    """Sweeps pass force_refresh=False: status drives chat routing."""
    eml = tmp_path / "message.eml"
    eml.write_bytes(b"raw eml on disk - content comes from the plugin")
    plugin = _FakePlugin(eml, "Subject: hello\n\n" + "body " * 50)

    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
    )
    processor = GenericDocumentProcessor(
        config, plugin_registry=_FakeRegistry(plugin)
    )
    processor.vector_db = FakeVectorStore()
    try:
        assert processor.reprocess_plugin_document("email", eml) == "new"
        # Sweep semantics: unchanged content → no re-embed, status reported
        assert (
            processor.reprocess_plugin_document(
                "email", eml, force_refresh=False
            )
            == "unchanged"
        )
        assert processor.doc_db.count_documents() == 1
        assert len(processor.vector_db.items) == 1
        # Explicit reprocess (default) still rewrites
        assert processor.reprocess_plugin_document("email", eml) == "changed"
        assert len(processor.vector_db.items) == 1
    finally:
        processor.close()


def test_sync_directory_stops_when_shutdown_requested(tmp_path):
    source_dir = tmp_path / "notes"
    source_dir.mkdir()
    (source_dir / "note.md").write_text(
        "Nothing should be indexed while a shutdown is pending.",
        encoding="utf-8",
    )

    processor = make_processor(tmp_path)
    reset_shutdown()
    request_shutdown("test")
    try:
        result = processor.sync_directory(source_dir, "local")
        assert result["new"] == []
        assert processor.doc_db.count_documents() == 0
    finally:
        reset_shutdown()
        processor.close()


def test_process_plugin_stops_after_current_file_on_shutdown(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"message{i}.eml"
        path.write_bytes(b"raw eml on disk - content comes from the plugin")
        paths.append(path)

    class _MultiFilePlugin(_FakePlugin):
        def discover_documents(self):
            yield from paths

        def load_document(self, file_path):
            doc = super().load_document(file_path)
            # Simulate SIGINT landing while the first file is in flight:
            # that file must still be indexed, then the sweep must stop.
            request_shutdown("test")
            return doc

    config = AppConfig(
        kb_root=tmp_path,
        metadata_db_path=tmp_path / "metadata.db",
    )
    processor = GenericDocumentProcessor(
        config,
        plugin_registry=_FakeRegistry(
            _MultiFilePlugin(paths[0], "Subject: hello\n\n" + "body " * 50)
        ),
    )
    processor.vector_db = FakeVectorStore()
    reset_shutdown()
    try:
        counts = processor.process_plugin("email")
        assert counts == {"new": 1, "changed": 0, "unchanged": 0, "skipped": 0}
        assert processor.doc_db.count_documents() == 1
    finally:
        reset_shutdown()
        processor.close()