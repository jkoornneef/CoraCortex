"""
Content-addressed storage and lineage for email attachments.

Every attachment is written to disk once, under a path derived from the
SHA-256 of its bytes::

    data/email_attachments/<sha256[:2]>/<sha256>/<sanitized-filename>

Design notes
------------
**Why content-addressed paths.**  ``documents.file_path`` is UNIQUE and the
store replaces a path's chunks wholesale, so a document that changes
content at the *same* path silently overwrites its history.  Keying the
path by content hash makes every revision its own row — that is what makes
versioning possible at all — while identical bytes from different emails
collapse onto the same file (one copy on disk).

**Lineage key.**  A "logical document" (e.g. "the insurance renewal" that
arrives, is revised, and is revised again) is identified by a stable
*logical key* derived from a normalized filename stem plus the sender
domain.  The key groups the individual content-addressed revisions so we
can mark the newest ``is_current`` and link the rest via ``supersedes``.

Retention note:  this root (``data/email_attachments``) is deliberately
separate from the email cache roots so the existing email-retention purge,
which deletes ``.eml`` files under cache roots, never removes attachment
documents as a side effect.  Attachment lifecycle is handled explicitly by
the email-retention task.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from src.ingestion.email_utils import ParsedAttachment

logger = logging.getLogger(__name__)

#: Default on-disk root for retained attachment binaries.
DEFAULT_ATTACHMENT_ROOT = Path("data") / "email_attachments"

# Characters that are unsafe in filenames on Windows/POSIX, plus the
# Windows-reserved set.  We keep letters, digits, dot, dash and underscore.
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

#: Windows reserved device names; a file may not be named exactly one of
#: these (any extension).  Prefixed with an underscore when encountered.
_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

#: Cap on the sanitized filename so very long attachment names do not
#: exceed filesystem path limits.  The hash directory preserves identity.
_MAX_FILENAME_LEN = 100

#: Fallback when an attachment has no usable extension.
_DEFAULT_STEM = "attachment"


def attachment_root(config=None) -> Path:
    """Resolve the attachment root from config, falling back to the default.

    ``config`` may expose ``email_attachment_root`` (a ``str``/``Path``);
    when absent the module default ``data/email_attachments`` is used.
    """
    override = getattr(config, "email_attachment_root", None)
    return Path(override) if override else DEFAULT_ATTACHMENT_ROOT


def sanitize_filename(name: str) -> str:
    """Return a filesystem-safe version of *name*.

    Replaces unsafe character runs with a single underscore, guards against
    Windows reserved device names, and truncates overly long names while
    preserving the extension when there is one.
    """
    cleaned = _UNSAFE_CHARS.sub("_", str(name or "").strip()).strip("._")
    if not cleaned:
        return _DEFAULT_STEM

    stem, dot, ext = cleaned.rpartition(".")
    if not dot:  # no extension
        stem, ext = cleaned, ""
    else:
        stem = stem or _DEFAULT_STEM

    # Guard reserved device names (case-insensitive), which may only be
    # compared against the stem, not the full name-with-extension.
    if stem.lower() in _RESERVED_NAMES:
        stem = f"_{stem}"

    if len(stem) > _MAX_FILENAME_LEN:
        stem = stem[:_MAX_FILENAME_LEN].rstrip("._")
    if ext and len(ext) > 16:
        ext = ext[:16]

    return f"{stem}.{ext}" if ext else stem


def store_attachment(
    root: str | Path,
    filename: str,
    payload: bytes,
    sha256: str | None = None,
) -> Path:
    """Write *payload* to the content-addressed store; return its path.

    Idempotent: if the target already exists its bytes are assumed correct
    (it is keyed by content hash) and the file is left untouched, which
    preserves mtime so downstream change detection stays stable.
    """
    digest = sha256 or hashlib.sha256(payload).hexdigest()
    safe_name = sanitize_filename(filename)
    target_dir = Path(root) / digest[:2] / digest
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / safe_name

    if target.exists():
        return target

    # Use a temp file + atomic replace so a crash mid-write never leaves a
    # truncated file that a later run would trust (the path implies its hash).
    tmp = target.with_name(f".{target.name}.part")
    try:
        tmp.write_bytes(payload)
        tmp.replace(target)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def store_parsed_attachment(
    root: str | Path,
    attachment: ParsedAttachment,
) -> Path:
    """Store a :class:`ParsedAttachment`, returning its on-disk path."""
    return store_attachment(
        root, attachment.filename, attachment.payload, sha256=attachment.sha256
    )


# ---------------------------------------------------------------------------
# Logical document key (version lineage)
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")

#: Tokens that mark a *version* or *copy* rather than the document's
#: identity.  Dropped whole so "Offer_v2" and "Offer" produce the same
#: key — stripping only the digits would leave a dangling "v" behind.
_VERSION_TOKENS = {
    "v", "ver", "vers", "version", "rev", "revision",
    "final", "draft", "copy", "updated", "update", "new", "old",
    "latest", "current", "signed", "unsigned", "amended", "addendum",
}


def _sender_domain(sender: str) -> str:
    """Extract the domain from an RFC 5322 address (``Name <a@b.com>``)."""
    text = str(sender or "").strip()
    if "<" in text and ">" in text:
        text = text[text.rindex("<") + 1: text.rindex(">")]
    if "@" in text:
        return text.rsplit("@", 1)[1].strip().lower()
    return text.strip().lower()


def build_lineage_key(filename: str, sender: str) -> str:
    """Build a stable logical key for a document revision family.

    The key combines a *normalized* filename stem with the sender domain::

        "Insurance   Renewal (FINAL) v2.pdf" from "bob@acme.com"
            -> "insurance-renewal::acme.com"

    which matches the plain ``"Insurance Renewal.pdf"`` from the same
    sender, so a re-sent revision joins the same family.

    Normalization lowercases, splits on any non-alphanumeric run, drops
    version/copy marker tokens (``v2``, ``FINAL``, ``rev``, …) entirely,
    then strips any remaining digit runs.  Tokens are dropped rather than
    edited so no residue is left behind.

    The sender domain scopes the key so two unrelated senders'
    identically-named files do not merge.  An empty result (no filename and
    no sender) yields a stable placeholder so the caller always has a
    non-empty key to work with.
    """
    name = str(filename or "").strip()
    stem, dot, _ext = name.rpartition(".")
    if not dot:
        stem = name

    # Split on any run of separators (space, dash, underscore, dot, paren).
    raw_tokens = re.split(r"[^A-Za-z0-9]+", stem)
    kept: list[str] = []
    for token in raw_tokens:
        if not token:
            continue
        lowered = token.lower()
        # A token that is *only* a version marker (v, v2, rev, final) or
        # that becomes empty once digits are removed is noise.
        if lowered in _VERSION_TOKENS:
            continue
        stripped = _DIGITS.sub("", token)
        if not stripped or stripped.lower() in _VERSION_TOKENS:
            continue
        kept.append(stripped.lower())

    normalized = "-".join(kept)
    domain = _sender_domain(sender)
    if not normalized and not domain:
        return "unknown"
    return f"{normalized or 'attachment'}::{domain or 'unknown'}"
