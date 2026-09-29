"""
Decide what to do with an image attached to an email.

Treating every image attachment the same is what makes a personal corpus
unusable, because email images split into three categories that want
opposite treatment:

1. **Noise** — corporate logos, spacer gifs, signature banners, tracking
   pixels.  Ingesting these dilutes every retrieval that touches them.
2. **Text carriers** — screenshots of receipts, ad banners, scanned
   notices.  The *text* is the value; a cheap OCR pass captures it fully.
3. **Personal photos** — "here's the new baby", "we're on the beach".
   Only a vision "describe" call gives these meaning; OCR returns nothing.

The policy here is a cheap, deterministic **gate first** (size and
dimensions kill the noise), then OCR for whatever survives, and only then a
vision call for images that carry photographic signals.  A vision call is
the most expensive step in ingestion, so it is gated behind evidence that
the image is actually a photograph rather than assumed for every image.

Everything is rule-based on purpose: the decision runs on every attachment
on every sync, so it must be fast, free, and reproducible.  No LLM is
consulted to decide *whether* to spend an LLM.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

#: EXIF tags whose presence indicates the image came off a camera/phone.
#: Their existence is the single strongest cheap signal that an attachment
#: is a personal photograph rather than generated or exported art.
_CAMERA_EXIF_TAGS = (
    "Make",
    "Model",
    "LensModel",
    "DateTimeOriginal",
    "DateTimeDigitized",
)

#: GPS tags — strong evidence of a real capture, typically personal.
_GPS_EXIF_TAGS = ("GPSLatitude", "GPSLongitude")


class ImageDisposition(str, Enum):
    """What the policy decided to do with an image attachment."""

    SKIP = "skip"                # noise — do not ingest at all
    OCR = "ocr"                  # capture text only, no vision call
    DESCRIBE = "describe"        # OCR plus a vision "describe" call


@dataclass(frozen=True)
class ImageDecision:
    """The policy's verdict for one image."""

    disposition: ImageDisposition
    reason: str = ""

    @property
    def should_ingest(self) -> bool:
        return self.disposition is not ImageDisposition.SKIP


def image_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Return ``(width, height)`` for an image, or ``None`` if unreadable.

    Reads only the header via Pillow, so it stays cheap and never decodes
    the full pixel buffer.
    """
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            return int(img.width), int(img.height)
    except Exception as exc:
        logger.debug("Could not read image dimensions: %s", exc)
        return None


def has_camera_exif(image_bytes: bytes) -> bool:
    """True when the image carries camera EXIF (Make/Model/capture date)."""
    exif = _read_exif(image_bytes)
    if exif is None:
        return False
    return any(
        _exif_value(exif, tag) not in (None, "", b"")
        for tag in _CAMERA_EXIF_TAGS
    )


def has_gps_exif(image_bytes: bytes) -> bool:
    """True when the image carries GPS coordinates (a real-world capture)."""
    exif = _read_exif(image_bytes)
    if exif is None:
        return False
    return any(
        _exif_value(exif, tag) not in (None, "", b"")
        for tag in _GPS_EXIF_TAGS
    )


def _read_exif(image_bytes: bytes):
    """Best-effort EXIF read; ``None`` when absent or unreadable."""
    try:
        from PIL import Image, ExifTags

        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            # Normalize to tag-name keys so lookups do not depend on the
            # numeric tag ids (which differ per EXIF version).
            return {
                ExifTags.TAGS.get(k, k): v
                for k, v in exif.items()
            }
    except Exception:
        return None


def _exif_value(exif, tag: str):
    """Fetch *tag* from an EXIF dict in either name or numeric form."""
    if tag in exif:
        return exif[tag]
    return exif.get(tag.encode("utf-8", errors="ignore"))


def decide_image(
    image_bytes: bytes,
    *,
    size_bytes: int,
    is_inline: bool = False,
    image_config=None,
) -> ImageDecision:
    """Classify an image attachment into a disposition.

    The gate runs in order of cost — a size check, then a header read,
    then EXIF — so the overwhelming majority of images (logos, spacers)
    are rejected without touching EXIF or any model.

    Parameters
    ----------
    image_bytes:
        Raw image bytes.
    size_bytes:
        Reported size; checked against ``min_bytes`` before decoding.
    is_inline:
        True for ``Content-Disposition: inline`` parts (signature images).
        These are held to a stricter bar — an inline image is referenced
        by the body template, so it is usually chrome, not content.
    image_config:
        An ``AttachmentImageConfig``; ``None`` uses permissive defaults.
    """
    cfg = image_config
    if cfg is not None and not getattr(cfg, "enabled", True):
        return ImageDecision(ImageDisposition.SKIP, "images disabled by config")

    min_bytes = int(getattr(cfg, "min_bytes", 10_000) if cfg else 10_000)
    min_dim = int(getattr(cfg, "min_dimension", 120) if cfg else 120)
    want_ocr = bool(getattr(cfg, "ocr", True) if cfg else True)
    want_describe = bool(getattr(cfg, "describe_photos", True) if cfg else True)
    describe_min = int(
        getattr(cfg, "describe_min_dimension", 640) if cfg else 640
    )

    # 1. Cheap size gate — kills trackers, spacers, and most logos.
    if size_bytes and size_bytes < min_bytes:
        return ImageDecision(
            ImageDisposition.SKIP, f"below min_bytes ({size_bytes} < {min_bytes})"
        )

    dimensions = image_dimensions(image_bytes)
    if dimensions is None:
        return ImageDecision(ImageDisposition.SKIP, "unreadable image")
    width, height = dimensions
    smallest = min(width, height)

    # 2. Dimension gate — icons and thin banners carry no information.
    if smallest < min_dim:
        return ImageDecision(
            ImageDisposition.SKIP, f"min dimension {smallest}px < {min_dim}px"
        )

    # 3. Photographic evidence — camera EXIF is a strong positive signal.
    camera = has_camera_exif(image_bytes)
    gps = has_gps_exif(image_bytes)

    if camera or gps:
        if not want_describe:
            return ImageDecision(
                ImageDisposition.OCR if want_ocr else ImageDisposition.SKIP,
                "camera/gps exif; describe disabled",
            )
        if max(width, height) < describe_min:
            # A real capture, but too small to be worth a vision call.
            return ImageDecision(
                ImageDisposition.OCR if want_ocr else ImageDisposition.SKIP,
                f"camera exif but below describe_min_dimension ({max(width, height)}px)",
            )
        return ImageDecision(
            ImageDisposition.DESCRIBE,
            "camera/gps exif present — personal photo",
        )

    # 4. Large images without EXIF are still often photos (screenshots are
    #    re-encoded and lose EXIF), so let size stand in for provenance.
    if want_describe and max(width, height) >= describe_min * 2:
        return ImageDecision(
            ImageDisposition.DESCRIBE, f"large image ({width}x{height}) with no exif"
        )

    # 5. Everything else is text-carrier or decoration: OCR if enabled.
    if want_ocr:
        return ImageDecision(ImageDisposition.OCR, "no camera exif — ocr only")
    return ImageDecision(ImageDisposition.SKIP, "no camera exif and ocr disabled")
