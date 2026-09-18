"""
Photo EXIF + optional LLM description → Markdown.

Wraps the existing ``exif_to_markdown`` converter and adds:
- Directory-level context files (``context.md`` / ``context.txt``)
- Optional LLM-generated image description
- Path-derived metadata (date from folder names, location hints)
- Companion ``.txt`` file detection (pre-generated descriptions)

Requires Pillow (already a dependency).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.ingestion.exif_to_md import exif_to_markdown
from src.ingestion.binary_io import FileInput

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif",
    ".bmp", ".tif", ".tiff", ".heic", ".heif",
}


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def read_context_file(directory: Path) -> str | None:
    """Read a ``context.md`` or ``context.txt`` file from a directory.

    These files provide LLM-friendly context about the directory contents
    (e.g. "This is our 2024 vacation in Aruba — beaches, snorkelling,
    flamingos").  The photo plugin injects this into the LLM prompt.
    """
    for name in ("context.md", "context.txt"):
        path = directory / name
        if path.exists():
            try:
                return path.read_text(encoding="utf-8").strip()
            except Exception as e:
                logger.warning("Failed to read context file %s: %s", path, e)
    return None


def find_companion_description(image_path: Path) -> str | None:
    """Check for a pre-existing ``.txt`` description next to the image.

    The standalone ``describe_images.py`` tool writes these.  If present,
    we use them instead of calling the LLM.
    """
    txt_path = image_path.with_suffix(".txt")
    if txt_path.exists():
        try:
            content = txt_path.read_text(encoding="utf-8").strip()
            if content:
                return content
        except Exception:
            pass
    return None


def extract_path_metadata(file_path: Path, root_path: Path) -> dict[str, Any]:
    """Extract metadata from the directory hierarchy.

    Common photo album structures::

        <root>/2024/07 - Aruba Vacation/beach.jpg
        <root>/Family/2023 Christmas/tree.jpg
        <root>/2024-07-15 - Birthday Party/cake.jpg

    Detects:
- Year patterns in directory names
- Date patterns (YYYY-MM-DD)
- Descriptive folder names (trip names, events)

    Also produces ``path_tags`` — a list of folder names between the root
    and the image file, used as searchable tags in the RAG.
    E.g. ``/photos/travel/2028/June/photo1.jpg`` → ``["travel", "2028", "June"]``
    """
    try:
        rel = file_path.relative_to(root_path)
    except ValueError:
        rel = file_path

    parts = list(rel.parent.parts)

    # path_tags: every directory between root and file, used as keywords
    path_tags = [p for p in parts if p and p != "."]

    metadata: dict[str, Any] = {
        "path_relative": str(rel),
        "path_directories": parts,
        "path_tags": path_tags,
    }

    for part in parts:
        stripped = part.strip()

        # Detect YYYY-MM-DD date pattern
        if len(stripped) >= 10 and stripped[4] == "-" and stripped[7] == "-":
            try:
                year = int(stripped[:4])
                if 1900 <= year <= 2099:
                    metadata.setdefault("path_date", stripped[:10])
                    metadata.setdefault("path_year", str(year))
                    continue
            except ValueError:
                pass

        # Detect "MM - Description" or "YYYY - Description"
        if " - " in stripped:
            prefix = stripped.split(" - ", 1)[0].strip()
            if prefix.isdigit():
                num = int(prefix)
                if 1 <= num <= 12:
                    metadata.setdefault("path_month_description", stripped)
                elif 1900 <= num <= 2099:
                    metadata.setdefault("path_year_description", stripped)
                    metadata.setdefault("path_year", str(num))
                continue

        # Detect bare year
        if len(stripped) >= 4 and stripped[:4].isdigit():
            try:
                year = int(stripped[:4])
                if 1900 <= year <= 2099:
                    metadata.setdefault("path_year", str(year))
            except ValueError:
                pass

    return metadata


def photo_to_markdown(
    file_input: FileInput,
    *,
    heading: str | None = None,
    path_metadata: dict[str, Any] | None = None,
    llm_description: str | None = None,
    context_text: str | None = None,
) -> str:
    """Render photo metadata as Markdown.

    Parameters
    ----------
    file_input:
        Image file path, bytes, or stream.
    heading:
        Custom top-level heading.
    path_metadata:
        Directory-derived metadata from :func:`extract_path_metadata`.
    llm_description:
        Optional LLM-generated image description.
    context_text:
        Content of a ``context.md`` / ``context.txt`` file.
    """
    # Base EXIF report
    exif_md = exif_to_markdown(file_input, heading=heading)

    sections = [exif_md.rstrip()]

    # Path metadata
    if path_metadata:
        sections.append("\n## Path Metadata")
        rel = path_metadata.get("path_relative", "")
        sections.append(f"- **Relative Path:** `{rel}`")

        for key, label in [
            ("path_year", "Year (from path)"),
            ("path_date", "Date (from path)"),
            ("path_month_description", "Folder"),
            ("path_year_description", "Folder"),
        ]:
            if key in path_metadata:
                sections.append(f"- **{label}:** {path_metadata[key]}")

        dirs = path_metadata.get("path_directories", [])
        if dirs:
            sections.append(f"- **Directory hierarchy:** {' / '.join(dirs)}")

        # Path-based tags (folder names as searchable keywords)
        path_tags = path_metadata.get("path_tags", [])
        if path_tags:
            sections.append(f"- **Path Tags:** {', '.join(path_tags)}")

    # Directory context
    if context_text:
        sections.append("\n## Directory Context")
        sections.append(context_text.strip())

    # LLM description
    if llm_description:
        sections.append("\n## Image Description")
        sections.append(llm_description.strip())

    return "\n".join(sections) + "\n"
