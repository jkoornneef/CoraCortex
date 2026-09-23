"""Shared email materialization — one cache for every mail provider.

Provider fetchers (IMAP IDLE already writes ``.eml`` directly; Gmail and
Outlook fetchers call :func:`materialize_eml`) all land real RFC822 files
under one cache root::

    data/email_cache/
        <message-id>.eml            # IMAP (flat, per-account cache dir)
        gmail/<label>/<id>.eml      # Gmail API (format=raw)
        outlook/<folder>/<id>.eml   # Microsoft Graph (/$value MIME)

A single ingest path then covers everything: :class:`EmailPlugin`
discovers ``*.eml`` recursively and parses with the shared
``email_utils`` parser, feeding :class:`GenericDocumentProcessor`.

Document identity is the cache file path (``documents.file_path`` is
UNIQUE), so re-ingest from any source is idempotent via content hash.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

#: Characters safe in filenames across Windows/POSIX.
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_id(value: str) -> str:
    """Make a provider message/folder id filename-safe (Windows included)."""
    cleaned = _UNSAFE.sub("_", str(value).strip()).strip("._")
    return cleaned or "message"


def materialize_eml(
    cache_root: str | Path,
    provider: str,
    folder: str,
    message_id: str,
    raw: bytes,
) -> Path:
    """Write raw RFC822 bytes into the shared cache; return the .eml path.

    Idempotent: identical bytes are not rewritten (preserves mtime, so
    directory-scan change detection stays stable).
    """
    path = (
        Path(cache_root)
        / sanitize_id(provider)
        / sanitize_id(folder)
        / f"{sanitize_id(message_id)}.eml"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            if path.read_bytes() == raw:
                return path
        except OSError:
            pass  # unreadable → rewrite

    path.write_bytes(raw)
    logger.debug("Materialized email: %s (%d bytes)", path, len(raw))
    return path
