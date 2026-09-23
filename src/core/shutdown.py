"""Process-wide cooperative shutdown flag.

Long-running background work — ingestion sweeps, plugin discovery,
provider sync jobs, orchestrator steps — polls
:func:`is_shutdown_requested` between units of work (files, pages,
messages) so a SIGINT/SIGTERM stops the app at the next safe boundary
(finish the current file, then stop) instead of draining the whole
corpus while the rest of the process is trying to exit.

The flag is a module-level :class:`threading.Event`, so **any** module
can import and check it without plumbing a parameter through every
call chain (``GenericDocumentProcessor`` → plugins → schedulers all see
the same flag).  It is safe to read from signal handlers and from any
worker thread.

Typical wiring::

    def _shutdown_handler(signum, frame):
        request_shutdown(...)          # 1. flag goes up first
        assistant.close()              # 2. services stop; loops see the flag
        sys.exit(0)
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

_shutdown = threading.Event()


def request_shutdown(reason: str = "") -> None:
    """Raise the shutdown flag.  Idempotent and signal-handler safe.

    The first caller logs the reason; subsequent calls are no-ops.
    """
    if not _shutdown.is_set():
        _shutdown.set()
        if reason:
            logger.info("Shutdown requested: %s", reason)


def is_shutdown_requested() -> bool:
    """True once shutdown has been requested; long loops should stop
    at their next safe boundary (after the current unit of work)."""
    return _shutdown.is_set()


def shutdown_event() -> threading.Event:
    """Escape hatch: the underlying Event (e.g. ``event.wait(...)``)."""
    return _shutdown


def reset_shutdown() -> None:
    """Clear the flag.  For tests only — never call this in production."""
    _shutdown.clear()
