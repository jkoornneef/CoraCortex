from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.helper.atomic_write import atomic_write_text


@dataclass(frozen=True)
class KnowledgeSource:
    directory: str
    source_type: str


class KnowledgeSourceStore:
    """Persist the directories managed by the Knowledge Base UI."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def list_sources(self) -> list[KnowledgeSource]:
        if not self.path.exists():
            return []

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid knowledge source registry '{self.path}': {exc}") from exc

        return [KnowledgeSource(**item) for item in payload]

    def add(self, directory: str | Path, source_type: str) -> KnowledgeSource:
        source = KnowledgeSource(str(Path(directory).resolve()), source_type)
        sources = [item for item in self.list_sources() if item.directory != source.directory]
        sources.append(source)
        self._write(sources)
        return source

    def remove(self, directory: str | Path) -> bool:
        directory = str(Path(directory).resolve())
        sources = self.list_sources()
        remaining = [item for item in sources if item.directory != directory]
        if len(remaining) == len(sources):
            return False
        self._write(remaining)
        return True

    def _write(self, sources: list[KnowledgeSource]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(source) for source in sources], indent=2, ensure_ascii=True)
        atomic_write_text(self.path, payload)
