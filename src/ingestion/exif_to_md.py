"""
Image EXIF → Markdown converter.

Reads a JPEG (or any Pillow-supported image with EXIF data) from a path,
raw bytes, or an open binary stream, and renders a Markdown metadata report
(dimensions, date taken, camera, lens, flash, GPS, keywords).

Requires Pillow: pip install Pillow
"""

from __future__ import annotations

from datetime import datetime

from PIL import Image, IptcImagePlugin
from PIL.ExifTags import TAGS, GPSTAGS

from src.ingestion.binary_io import FileInput, get_mtime, to_stream


def _dms_to_decimal(dms, ref: str) -> float:
    degrees, minutes, seconds = dms
    decimal = float(degrees) + float(minutes) / 60 + float(seconds) / 3600
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def _get_gps_coords(gps_info: dict) -> str:
    try:
        lat = _dms_to_decimal(gps_info["GPSLatitude"], gps_info["GPSLatitudeRef"])
        lon = _dms_to_decimal(gps_info["GPSLongitude"], gps_info["GPSLongitudeRef"])
        return f"{lat:.6f}, {lon:.6f}"
    except (KeyError, TypeError, ZeroDivisionError):
        return "\u2014"


def _get_iptc_keywords(img: Image.Image) -> list[str]:
    """Repeatable IPTC-IIM keywords (record 2, dataset 25), if present."""
    try:
        info = IptcImagePlugin.getiptcinfo(img) or {}
    except Exception:
        return []
    keywords = info.get((2, 25))
    if keywords is None:
        return []
    if isinstance(keywords, bytes):
        keywords = [keywords]
    return [k.decode("utf-8", errors="replace") for k in keywords]


def _get_xmp_keywords(img: Image.Image) -> list[str]:
    """XMP dc:subject tags (used by Lightroom, Photos apps, stock sites, etc.)."""
    try:
        xmp = img.getxmp()
    except Exception:
        return []
    try:
        subject = xmp["xmpmeta"]["RDF"]["Description"]["subject"]
    except (KeyError, TypeError):
        return []

    bag = subject.get("Bag") if isinstance(subject, dict) else None
    if bag is None:
        return [str(subject)] if subject else []
    items = bag.get("li")
    if items is None:
        return []
    return [str(i) for i in items] if isinstance(items, list) else [str(items)]


def _merge_tags(*tag_lists: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for tags in tag_lists:
        for tag in tags:
            if tag and tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return merged


def _format_exif_date(value: str) -> str:
    # EXIF dates look like "2024:06:15 14:32:10"
    try:
        dt = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return value or "\u2014"


def exif_to_markdown(file_input: FileInput, heading: str | None = None) -> str:
    """Read an image's EXIF/IPTC/XMP metadata and return a Markdown report.

    Parameters
    ----------
    file_input:
        A file path, raw image bytes, or an open binary file-like object.
    heading:
        Custom top-level heading. Defaults to "Image Metadata".

    Returns
    -------
    str
        Markdown text describing the image's dimensions and metadata.
    """
    stream = to_stream(file_input)
    mtime = get_mtime(file_input)

    stream.seek(0)
    img = Image.open(stream)
    width, height = img.size

    raw_exif = img.getexif()
    exif = {TAGS.get(tag_id, tag_id): value for tag_id, value in raw_exif.items()}

    gps_info = {}
    gps_ifd = raw_exif.get_ifd(0x8825) if raw_exif else {}
    for tag_id, value in gps_ifd.items():
        gps_info[GPSTAGS.get(tag_id, tag_id)] = value

    date_taken = _format_exif_date(exif.get("DateTimeOriginal"))
    date_modified = (
        datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S") if mtime else "\u2014"
    )
    make = exif.get("Make", "\u2014")
    model = exif.get("Model", "\u2014")
    lens_model = exif.get("LensModel", "\u2014")

    flash_raw = exif.get("Flash")
    flash = "Fired" if isinstance(flash_raw, int) and flash_raw & 1 else (
        "Did not fire" if flash_raw is not None else "\u2014"
    )

    gps_coords = _get_gps_coords(gps_info) if gps_info else "\u2014"

    tags = _merge_tags(_get_iptc_keywords(img), _get_xmp_keywords(img))

    top_heading = heading or "Image Metadata"

    lines = [
        f"# {top_heading}",
        "",
        "## Image Properties",
        f"- **Dimensions:** {width} x {height}",
        f"- **Date Taken:** {date_taken}",
        f"- **Date Modified:** {date_modified}",
        "",
        "## Camera",
        f"- **Camera Make:** {make}",
        f"- **Camera Model:** {model}",
        f"- **Lens:** {lens_model}",
        f"- **Flash:** {flash}",
        "",
        "## Location",
        f"- **GPS Coordinates:** {gps_coords}",
        "",
        "## Tags",
    ]
    if tags:
        lines.extend(f"- {tag}" for tag in tags)
    else:
        lines.append("- \u2014 (none found)")

    return "\n".join(lines) + "\n"
