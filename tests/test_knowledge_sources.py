from pathlib import Path

from src.knowledge_sources import KnowledgeSourceStore
from tests.test_ingestion_sync import make_processor


def test_knowledge_source_store_persists_and_replaces_by_directory(tmp_path: Path):
    store = KnowledgeSourceStore(tmp_path / "knowledge_sources.json")
    directory = tmp_path / "pdf"
    directory.mkdir()

    store.add(directory, "pdf")
    store.add(directory, "mixed")

    reloaded = KnowledgeSourceStore(tmp_path / "knowledge_sources.json")
    assert reloaded.list_sources() == [
        type(reloaded.list_sources()[0])(str(directory.resolve()), "mixed")
    ]
    assert reloaded.remove(directory) is True
    assert reloaded.list_sources() == []


def test_force_refresh_reindexes_and_updates_source_type(tmp_path: Path):
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    document = source_dir / "note.md"
    document.write_text(
        "A document with enough content to verify force refresh behavior.",
        encoding="utf-8",
    )

    processor = make_processor(tmp_path)
    try:
        first = processor.sync_directory(source_dir, "onenote")
        assert len(first["new"]) == 1

        refreshed = processor.sync_directory(source_dir, "pdf", force_refresh=True)
        assert len(refreshed["changed"]) == 1
        assert processor.doc_db.get_document(str(document))["source_type"] == "pdf"

        removed = processor.remove_directory(source_dir)
        assert len(removed["deleted"]) == 1
        assert processor.doc_db.count_documents() == 0
    finally:
        processor.close()
