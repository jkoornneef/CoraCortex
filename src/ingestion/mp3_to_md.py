"""
MP3 tags → Markdown converter.

Reads an MP3 file from a path, raw bytes, or an open binary stream, and
renders a Markdown metadata report (artist, title, album, duration, bitrate).

Requires mutagen: pip install mutagen
"""

from __future__ import annotations

from mutagen.mp3 import MP3
from mutagen.easyid3 import EasyID3
from mutagen.id3 import ID3NoHeaderError

from src.ingestion.binary_io import FileInput, to_stream


def _format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def mp3_tags_to_markdown(file_input: FileInput, heading: str | None = None) -> str:
    """Read an MP3 file's tags/audio properties and return a Markdown report.

    Parameters
    ----------
    file_input:
        A file path, raw MP3 bytes, or an open binary file-like object.
    heading:
        Custom top-level heading. Defaults to the track title if available.

    Returns
    -------
    str
        Markdown text describing the file's tags and audio properties.

    Raises
    ------
    ValueError
        If the input cannot be parsed as an MP3 file.
    """
    stream = to_stream(file_input)

    try:
        stream.seek(0)
        audio = MP3(stream)
    except Exception as exc:
        raise ValueError(f"Could not parse MP3 data: {exc}") from exc

    stream.seek(0)
    tags: dict[str, str] = {}
    try:
        easy = EasyID3(stream)
        tags = {k: (v[0] if isinstance(v, list) and v else str(v)) for k, v in easy.items()}
    except ID3NoHeaderError:
        pass
    except Exception:
        pass

    def get(key: str, default: str = "\u2014") -> str:
        return tags.get(key) or default

    title = get("title")
    artist = get("artist")
    album = get("album")
    albumartist = get("albumartist")
    composer = get("composer")
    genre = get("genre")
    date = get("date")
    tracknumber = get("tracknumber")
    discnumber = get("discnumber")

    length = getattr(audio.info, "length", 0.0)
    bitrate = getattr(audio.info, "bitrate", 0)
    sample_rate = getattr(audio.info, "sample_rate", 0)
    channels = getattr(audio.info, "channels", None)
    mode = getattr(audio.info, "mode", None)

    top_heading = heading or (title if title != "\u2014" else "MP3 Metadata")

    lines = [
        f"# {top_heading}",
        "",
        "## Tags",
        f"- **Title:** {title}",
        f"- **Artist:** {artist}",
        f"- **Album:** {album}",
        f"- **Album Artist:** {albumartist}",
        f"- **Composer:** {composer}",
        f"- **Genre:** {genre}",
        f"- **Date/Year:** {date}",
        f"- **Track Number:** {tracknumber}",
        f"- **Disc Number:** {discnumber}",
        "",
        "## Audio Properties",
        f"- **Duration:** {_format_duration(length)} ({length:.2f} sec)",
        f"- **Bitrate:** {bitrate // 1000} kbps",
        f"- **Sample Rate:** {sample_rate} Hz",
    ]
    if channels is not None:
        lines.append(f"- **Channels:** {channels}")
    if mode is not None:
        lines.append(f"- **Mode:** {mode}")

    return "\n".join(lines) + "\n"
