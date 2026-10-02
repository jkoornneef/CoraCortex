"""
Music folder tree plugin for ingestion.

Discovers audio files (MP3, FLAC, AAC/M4A, Ogg, WMA) in a directory tree,
extracts tags via mutagen, and produces structured Markdown with both tag
metadata and path-derived metadata (genre/artist/album from folder hierarchy).

Designed for real-world music collections with varying folder structures:
    <root>/ABBA/Arrival/*.mp3           ← artist/album
    <root>/Folk/Roger Whittaker/*.mp3   ← genre/artist
    <root>/Various/Compilation/*.flac   ← various/album
    <root>/*.mp3                        ← flat

Path metadata is always extracted and compared against tags.  When the
directory hierarchy contradicts the embedded tags (e.g. an Ozzy Osbourne
track inside a "Bee Gees" folder), the Markdown output flags the mismatch
so the LLM can reason about provenance correctly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator

from src.ingestion.audio_tags import (
    extract_audio_tags,
    extract_path_metadata,
    audio_tags_to_markdown,
    get_audio_extension,
)
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)

# Audio extensions the plugin discovers
_AUDIO_SUFFIXES = {".mp3", ".flac", ".m4a", ".aac", ".mp4", ".ogg", ".opus", ".wma"}


class MusicPlugin(DocumentPlugin):
    """Plugin for ingesting a music folder tree as searchable documents.

    Expected directory structure::

        <root_path>/
            Artist Name/
                Album Name/
                    01 - Song.mp3
                    02 - Song.flac
                Another Album/
                    track.m4a
            Genre/
                Artist/
                    song.ogg

    Each audio file becomes a ``PluginDocument`` whose ``content`` is a
    Markdown report of tags + path metadata, and whose ``plugin_metadata``
    carries the structured fields for ChromaDB vector filtering.
    """

    name = "music"
    version = "1.0.0"
    description = "Music folder tree ingestion — MP3, FLAC, AAC, Ogg via mutagen tags"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        # root_path is set dynamically by main.py when the user registers
        # a directory via the KB tab — not from ingestion_plugins.json.
        root = config.get("root_path") or config.get("music_path")
        self.root_path = Path(root) if root else Path("__unset__")
        self.source_type = config.get("source_type", "music")

    def validate_config(self) -> bool:
        if not self.root_path.exists():
            # Expected during startup — set when user registers a directory
            logger.debug("Music root path not yet set: %s", self.root_path)
            return False
        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Recursively yield audio files from the root directory.

        Uses a generator for memory efficiency with large collections
        (1000s of songs).

        Yields
        ------
        Path
            Path to each audio file found.
        """
        if not self.root_path.exists():
            logger.warning("Music root path does not exist: %s", self.root_path)
            return

        for audio_file in self.root_path.rglob("*"):
            if audio_file.is_file() and audio_file.suffix.lower() in _AUDIO_SUFFIXES:
                yield audio_file

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load and parse a single audio file.

        Extracts:
        1. Audio tags (artist, title, album, genre, year, track, etc.)
        2. Path metadata (genre/artist/album from directory hierarchy)
        3. Mismatch detection between tags and path

        Returns a ``PluginDocument`` with Markdown content and structured
        metadata for ChromaDB indexing.
        """
        # ── Extract tags ──
        try:
            tags = extract_audio_tags(file_path)
        except (ValueError, Exception) as e:
            logger.error("Failed to read audio tags from %s: %s", file_path.name, e)
            return PluginDocument(
                file_path=file_path,
                content=f"[Failed to read audio tags: {file_path.name}]",
                source_type=self.source_type,
                plugin_metadata={"error": str(e)},
                file_name=file_path.name,
                file_size_bytes=file_path.stat().st_size if file_path.exists() else 0,
            )

        # ── Extract path metadata ──
        path_meta = extract_path_metadata(file_path, self.root_path)

        # ── Build Markdown content ──
        heading = self._build_heading(tags, path_meta)
        content = audio_tags_to_markdown(
            file_path,
            heading=heading,
            path_metadata=path_meta,
        )

        # ── Build plugin metadata for ChromaDB ──
        metadata = self._build_metadata(tags, path_meta, file_path)

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata=metadata,
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            detected_language="en",
        )

    def process_file(self, file_path: Path) -> PluginDocument | None:
        """Handle audio files and defer all other paths to generic ingestion."""
        if file_path.suffix.lower() not in _AUDIO_SUFFIXES:
            return None
        return self.load_document(file_path)

    def _build_heading(self, tags: dict, path_meta: dict) -> str:
        """Create a descriptive heading for the Markdown document."""
        artist = tags.get("artist") or path_meta.get("path_artist") or ""
        title = tags.get("title") or path_meta.get("path_album") or ""
        if artist and title:
            return f"{artist} — {title}"
        return artist or title or "Audio Metadata"

    def _build_metadata(
        self, tags: dict, path_meta: dict, file_path: Path
    ) -> dict:
        """Build the metadata dict for SQLite plugin_metadata and ChromaDB.

        Values are restricted to scalar types (str, int, float, bool, None)
        for ChromaDB compatibility.  Lists are joined with "; ".
        """
        # Start with tag-derived metadata
        metadata: dict = {
            "source_type": self.source_type,
            "title": tags.get("title", ""),
            "artist": tags.get("artist", ""),
            "album": tags.get("album", ""),
            "albumartist": tags.get("albumartist", ""),
            "genre": tags.get("genre", ""),
            "date": tags.get("date", ""),
            "tracknumber": tags.get("tracknumber", ""),
            "discnumber": tags.get("discnumber", ""),
            "composer": tags.get("composer", ""),
            "format": tags.get("format_name", ""),
            "duration_sec": tags.get("duration_sec", 0),
            "bitrate": tags.get("bitrate", 0),
            "sample_rate": tags.get("sample_rate", 0),
        }

        # Add path-derived metadata
        for key in (
            "path_relative",
            "path_artist",
            "path_album",
            "path_genre",
            "path_year",
        ):
            if key in path_meta:
                metadata[key] = path_meta[key]

        # Store directory hierarchy as a joined string
        dirs = path_meta.get("path_directories", [])
        if dirs:
            metadata["path_hierarchy"] = " / ".join(dirs)

        return metadata
