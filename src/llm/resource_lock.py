"""
Generic resource lock for serialised access to scarce resources.

The primary use case is the **LLM** — a single Ollama process can only
serve one request at a time.  The lock ensures:

1. **Mutual exclusion** — at most one LLM call runs at any moment.
2. **User-chat priority** — when a user message arrives, background tasks
   pause (after the current LLM call finishes) and wait until the user
   goes idle.
3. **Configurable idle timeout** — after the last user message, the lock
   waits a configurable period (default 120 s) before letting background
   tasks resume.  This gives the user time to read the response and type
   a follow-up.

The same lock pattern can protect **OCR engines**, **TTS/speech
recognition**, or any other single-instance resource.  Use
``resource_name`` to label each lock instance for logging and metrics.

Thread-safety
-------------
All public methods are safe to call from any thread.  Background
ingestion threads call ``acquire()`` / ``release()``; the web-chat
or email-chat path calls ``claim_user_priority()``.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ResourceLockConfig:
    """Configuration for a resource lock instance.

    Parameters
    ----------
    enabled:
        Master switch.  When False, ``acquire()`` returns immediately
        (no locking).
    idle_timeout:
        Seconds to wait after the user stops chatting before background
        tasks resume.  Default 120 (2 minutes).
    resource_name:
        Human-readable label for logging (e.g. "llm", "ocr", "tts").
    """
    enabled: bool = True
    idle_timeout: float = 120.0
    resource_name: str = "llm"


class ResourceLock:
    """Serialise access to a scarce resource with user-chat priority.

    Lifecycle
    ---------
    1. **Normal mode** — ``acquire(task_id)`` blocks until the resource
       is free, then returns a context-manager-like token.  The caller
       does its work and calls ``release(task_id)``.
    2. **User priority claimed** — ``claim_user_priority(task_id)`` sets
       a flag that tells waiting ``acquire()`` calls to back off.  The
       current holder is *not* interrupted.
    3. **Idle timeout fires** — after ``idle_timeout`` seconds with no
       new ``claim_user_priority()`` call, the flag clears and
       background tasks resume.

    Example::

        lock = ResourceLock(ResourceLockConfig(idle_timeout=120))

        # Background ingestion thread
        def ingest_one_file(path):
            with lock.guard("ingest"):
                # LLM call here
                ...

        # Web-chat handler (called on every user message)
        def handle_user_message(msg):
            lock.claim_user_priority("chat")
            ...  # LLM call runs immediately (user has priority)
    """

    def __init__(self, config: ResourceLockConfig | None = None):
        self.config = config or ResourceLockConfig()
        self._lock = threading.Lock()
        self._resource_free = threading.Event()
        self._resource_free.set()  # initially free
        self._user_active = threading.Event()
        self._idle_timer: threading.Timer | None = None
        self._held_by: str | None = None
        self._stats = {
            "total_acquisitions": 0,
            "user_priority_claims": 0,
            "background_waits": 0,
        }

    # -- Public API --------------------------------------------------------

    def acquire(self, task_id: str = "", timeout: float | None = None) -> bool:
        """Block until the resource is free and no user priority is active.

        Parameters
        ----------
        task_id:
            Label for the caller (for logging).
        timeout:
            Maximum seconds to wait.  ``None`` = wait forever.

        Returns
        -------
        bool
            True if acquired, False if timed out.
        """
        if not self.config.enabled:
            return True

        deadline = time.monotonic() + timeout if timeout else None

        while True:
            # If user is active, wait
            if self._user_active.is_set():
                self._stats["background_waits"] += 1
                logger.debug(
                    "[%s] %s waiting — user is active",
                    self.config.resource_name,
                    task_id or "task",
                )
                self._user_active.wait(timeout=1.0)
                if deadline and time.monotonic() >= deadline:
                    return False
                continue

            # Try to acquire the resource
            if self._resource_free.wait(timeout=0.1):
                with self._lock:
                    if not self._user_active.is_set():
                        self._resource_free.clear()
                        self._held_by = task_id or "task"
                        self._stats["total_acquisitions"] += 1
                        logger.debug(
                            "[%s] %s acquired resource",
                            self.config.resource_name,
                            self._held_by,
                        )
                        return True
            if deadline and time.monotonic() >= deadline:
                return False

    def release(self, task_id: str = "") -> None:
        """Release the resource so the next waiter can proceed."""
        if not self.config.enabled:
            return

        with self._lock:
            logger.debug(
                "[%s] %s released resource",
                self.config.resource_name,
                task_id or self._held_by or "task",
            )
            self._held_by = None
            self._resource_free.set()

    def claim_user_priority(self, task_id: str = "chat") -> None:
        """Signal that a user is chatting — background tasks should pause.

        This does *not* interrupt a running LLM call; it only prevents
        new background acquisitions.  The idle timer is reset on each call.
        """
        if not self.config.enabled:
            return

        self._stats["user_priority_claims"] += 1
        self._user_active.set()
        logger.debug(
            "[%s] User priority claimed by %s",
            self.config.resource_name,
            task_id,
        )
        self._reset_idle_timer()

    def release_user_priority(self) -> None:
        """Immediately release user priority (e.g. after explicit idle)."""
        self._user_active.clear()
        self._cancel_idle_timer()
        logger.debug(
            "[%s] User priority released",
            self.config.resource_name,
        )

    @property
    def is_user_active(self) -> bool:
        return self._user_active.is_set()

    @property
    def is_free(self) -> bool:
        return self._resource_free.is_set()

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    # -- Context manager for RAII-style usage ------------------------------

    def guard(self, task_id: str = "") -> _ResourceGuard:
        """Return a context-manager that acquires on enter and releases on exit."""
        return _ResourceGuard(self, task_id)

    # -- Idle timer --------------------------------------------------------

    def _reset_idle_timer(self) -> None:
        self._cancel_idle_timer()
        self._idle_timer = threading.Timer(
            self.config.idle_timeout, self._on_idle_timeout
        )
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _on_idle_timeout(self) -> None:
        """Called when the user has been idle long enough."""
        self._user_active.clear()
        logger.info(
            "[%s] User idle timeout (%.0fs) — resuming background tasks",
            self.config.resource_name,
            self.config.idle_timeout,
        )

    def shutdown(self) -> None:
        """Clean up timers and release all locks."""
        self._cancel_idle_timer()
        self._user_active.clear()
        self._resource_free.set()
        self._held_by = None


class _ResourceGuard:
    """RAII context manager for :class:`ResourceLock`."""

    def __init__(self, lock: ResourceLock, task_id: str):
        self._lock = lock
        self._task_id = task_id

    def __enter__(self):
        if not self._lock.acquire(self._task_id):
            raise TimeoutError(
                f"Timed out waiting for {self._lock.config.resource_name} resource"
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._lock.release(self._task_id)
        return False
