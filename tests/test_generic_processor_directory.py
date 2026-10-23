from pathlib import Path
from types import SimpleNamespace

from src.ingestion.generic_processor import GenericDocumentProcessor


def test_sync_directory_skips_obsidian_tree(tmp_path: Path) -> None:
    regular_file = tmp_path / "notes.md"
    regular_file.write_text("notes", encoding="utf-8")

    obsidian_file = tmp_path / ".obsidian" / "plugins" / "settings.json"
    obsidian_file.parent.mkdir(parents=True)
    obsidian_file.write_text("{}", encoding="utf-8")

    processor = GenericDocumentProcessor.__new__(GenericDocumentProcessor)
    processor.doc_db = SimpleNamespace(list_documents_under=lambda _path: [])
    processor._should_process = lambda _path: True
    processed: list[Path] = []
    processor.process_file = lambda path, *_args, **_kwargs: (
        processed.append(path) or "new"
    )

    result = processor.sync_directory(tmp_path, "mixed")

    assert processed == [regular_file]
    assert result["new"] == [str(regular_file)]