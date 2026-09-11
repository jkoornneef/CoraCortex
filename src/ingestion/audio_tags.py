"""
Universal audio tag extractor.

Reads audio tags from MP3, FLAC, AAC (M4A/MP4), and Ogg Vorbis files,
then renders a structured Markdown report.  Also extracts path-derived
metadata from the directory hierarchy (genre/artist/album) so the LLM
can compare tags vs. folder structure.

Requires mutagen: pip install mutagen
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.ingestion.binary_io import FileInput, to_stream

logger = logging.getLogger(__name__)

# Supported audio extensions and their mutagen handler types
_AUDIO_EXTENSIONS = {
    ".mp3": "mp3",
    ".flac": "flac",
    ".m4a": "mp4",
    ".aac": "mp4",
    ".mp4": "mp4",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".wma": "wma",
}


def get_audio_extension(path: str | Path) -> str | None:
    """Return the lower-cased extension if it's a supported audio type."""
    ext = Path(path).suffix.lower()
    return ext if ext in _AUDIO_EXTENSIONS else None


def _format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def extract_audio_tags(file_input: FileInput) -> dict[str, Any]:
    """Extract tags and audio properties from any supported audio file.

    Returns a flat dict with keys:
      title, artist, album, albumartist, composer, genre, date,
      tracknumber, discnumber, duration_str, duration_sec, bitrate,
      sample_rate, channels, format_name
    """
    from mutagen import File as MutagenFile

    stream = to_stream(file_input)
    stream.seek(0)

    try:
        audio = MutagenFile(stream)
    except Exception as exc:
        raise ValueError(f"Could not parse audio data: {exc}") from exc

    if audio is None:
        raise ValueError("Unrecognised audio format")

    # ── Extract tags (format-agnostic via mutagen's easy interface) ──
    tags: dict[str, str] = {}
    try:
        # Try EasyID3 first (works for MP3)
        stream.seek(0)
        from mutagen.easyid3 import EasyID3
        easy = EasyID3(stream)
        tags = {k: (v[0] if isinstance(v, list) and v else str(v)) for k, v in easy.items()}
    except Exception:
        # Fallback: read tags dict directly from the audio object
        if audio.tags:
            for key, value in audio.tags.items():
                # VorbisComment keys are uppercase; ID3 keys are slash-separated
                clean_key = key.split("/")[-1].lower().replace(" ", "")
                if isinstance(value, list) and value:
                    tags[clean_key] = str(value[0])
                elif isinstance(value, bytes):
                    tags[clean_key] = value.decode("utf-8", errors="replace")
                else:
                    tags[clean_key] = str(value)

    def get(key: str, default: str = "") -> str:
        return tags.get(key, default)

    # ── Audio properties ──
    info = audio.info
    length = getattr(info, "length", 0.0)
    bitrate = getattr(info, "bitrate", 0)
    sample_rate = getattr(info, "sample_rate", 0)
    channels = getattr(info, "channels", None)
    mode = getattr(info, "mode", None)

    # Detect format name
    format_name = type(audio).__name__.lower()
    if "mp3" in format_name:
        format_name = "MP3"
    elif "flac" in format_name:
        format_name = "FLAC"
    elif "mp4" in format_name or "aac" in format_name:
        format_name = "AAC/MP4"
    elif "ogg" in format_name or "vorbis" in format_name:
        format_name = "Ogg Vorbis"
    elif "wma" in format_name:
        format_name = "WMA"
    else:
        format_name = format_name.upper()

    return {
        "title": get("title"),
        "artist": get("artist"),
        "album": get("album"),
        "albumartist": get("albumartist") or get("album artist"),
        "composer": get("composer"),
        "genre": get("genre"),
        "date": get("date") or get("year"),
        "tracknumber": get("tracknumber") or get("track"),
        "discnumber": get("discnumber") or get("disc"),
        "duration_str": _format_duration(length),
        "duration_sec": round(length, 2),
        "bitrate": bitrate,
        "sample_rate": sample_rate,
        "channels": channels,
        "mode": mode,
        "format_name": format_name,
    }


def extract_path_metadata(file_path: Path, root_path: Path) -> dict[str, Any]:
    """Derive metadata from the directory hierarchy relative to root.

    Common collection structures:
        <root>/<artist>/<album>/file.mp3
        <root>/<genre>/<artist>/<album>/file.mp3
        <root>/<genre>/<artist>/file.mp3
        <root>/<artist>/file.mp3
        <root>/file.mp3

    The function is intentionally conservative — it labels each directory
    level based on position from root, but the plugin layer can further
    refine using common folder-name heuristics (year, "Various Artists",
    disc indicators, etc.).
    """
    try:
        rel = file_path.relative_to(root_path)
    except ValueError:
        rel = file_path

    parts = list(rel.parent.parts)  # directory components (exclude filename)
    metadata: dict[str, Any] = {
        "path_relative": str(rel),
        "path_directories": parts,
    }

    # Heuristic labelling based on depth
    if len(parts) >= 3:
        # root/genre/artist/album/file
        metadata["path_genre"] = parts[0]
        metadata["path_artist"] = parts[1]
        metadata["path_album"] = parts[2]
    elif len(parts) == 2:
        # root/artist/album/file
        metadata["path_artist"] = parts[0]
        metadata["path_album"] = parts[1]
    elif len(parts) == 1:
        # root/artist/file
        metadata["path_artist"] = parts[0]

    # Detect year patterns in any directory name (e.g. "1999 - ABBA Gold")
    for part in parts:
        stripped = part.strip()
        if len(stripped) >= 4 and stripped[:4].isdigit():
            year = stripped[:4]
            if 1900 <= int(year) <= 2099:
                metadata.setdefault("path_year", year)
                break

    return metadata


def audio_tags_to_markdown(
    file_input: FileInput,
    *,
    heading: str | None = None,
    path_metadata: dict[str, Any] | None = None,
) -> str:
    """Render audio tags (and optional path metadata) as Markdown.

    Parameters
    ----------
    file_input:
        A file path, raw audio bytes, or an open binary stream.
    heading:
        Custom top-level heading.  Defaults to track title or "Audio Metadata".
    path_metadata:
        Optional directory-derived metadata from :func:`extract_path_metadata`.
        When provided, the output includes a "Path Metadata" section and
        highlights mismatches between tags and directory structure.
    """
    tags = extract_audio_tags(file_input)

    title = tags["title"] or "Unknown Title"
    artist = tags["artist"] or "Unknown Artist"
    top_heading = heading or (title if title != "Unknown Title" else "Audio Metadata")

    def _val(key: str) -> str:
        return tags.get(key) or "\u2014"

    lines = [
        f"# {top_heading}",
        "",
        "## Tags",
        f"- **Title:** {_val('title')}",
        f"- **Artist:** {_val('artist')}",
        f"- **Album:** {_val('album')}",
        f"- **Album Artist:** {_val('albumartist')}",
        f"- **Composer:** {_val('composer')}",
        f"- **Genre:** {_val('genre')}",
        f"- **Date/Year:** {_val('date')}",
        f"- **Track Number:** {_val('tracknumber')}",
        f"- **Disc Number:** {_val('discnumber')}",
        "",
        "## Audio Properties",
        f"- **Format:** {tags['format_name']}",
        f"- **Duration:** {tags['duration_str']} ({tags['duration_sec']:.2f} sec)",
        f"- **Bitrate:** {tags['bitrate'] // 1000} kbps" if tags["bitrate"] else "- **Bitrate:** \u2014",
        f"- **Sample Rate:** {tags['sample_rate']} Hz" if tags["sample_rate"] else "- **Sample Rate:** \u2014",
    ]
    if tags["channels"] is not None:
        lines.append(f"- **Channels:** {tags['channels']}")
    if tags["mode"] is not None:
        lines.append(f"- **Mode:** {tags['mode']}")

    # ── Path metadata section ──
    if path_metadata:
        lines.extend(["", "## Path Metadata"])

        rel = path_metadata.get("path_relative", "")
        lines.append(f"- **Relative Path:** `{rel}`")

        for key in ("path_genre", "path_artist", "path_album", "path_year"):
            if key in path_metadata:
                label = key.replace("path_", "").capitalize()
                lines.append(f"- **{label} (from path):** {path_metadata[key]}")

        dirs = path_metadata.get("path_directories", [])
        if dirs:
            lines.append(f"- **Directory hierarchy:** {' / '.join(dirs)}")

        # ── Mismatch detection ──
        mismatches = _detect_mismatches(tags, path_metadata)
        if mismatches:
            lines.extend(["", "### Tag vs. Path Mismatches"])
            for msg in mismatches:
                lines.append(f"- ⚠️ {msg}")

    return "\n".join(lines) + "\n"


def _detect_mismatches(
    tags: dict[str, Any], path_meta: dict[str, Any]
) -> list[str]:
    """Compare tag values to path-derived values and report discrepancies."""
    mismatches: list[str] = []

    tag_artist = (tags.get("artist") or "").strip()
    path_artist = (path_meta.get("path_artist") or "").strip()
    if tag_artist and path_artist and tag_artist.lower() != path_artist.lower():
        mismatches.append(
            f"Tag artist \"{tag_artist}\" differs from path artist \"{path_artist}\""
        )

    tag_album = (tags.get("album") or "").strip()
    path_album = (path_meta.get("path_album") or "").strip()
    if tag_album and path_album and tag_album.lower() != path_album.lower():
        mismatches.append(
            f"Tag album \"{tag_album}\" differs from path album \"{path_album}\""
        )

    tag_genre = (tags.get("genre") or "").strip()
    path_genre = (path_meta.get("path_genre") or "").strip()
    if tag_genre and path_genre and tag_genre.lower() != path_genre.lower():
        mismatches.append(
            f"Tag genre \"{tag_genre}\" differs from path genre \"{path_genre}\""
        )

    tag_date = (tags.get("date") or "").strip()
    path_year = (path_meta.get("path_year") or "").strip()
    if tag_date and path_year and path_year not in tag_date:
        mismatches.append(
            f"Tag date \"{tag_date}\" differs from path year \"{path_year}\""
        )

    return mismatches
