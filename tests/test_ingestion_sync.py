from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from src.config import AppConfig
from src.ingestion.generic_processor import GenericDocumentProcessor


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