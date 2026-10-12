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

Priority is scoped to the *caller*, not just the clock.  The thread that
calls ``claim_user_priority()`` is marked as a user thread and is exempt
from the user-active gate; every other thread is treated as background and
defers.  Without that distinction a user turn blocks on the very flag it
raised, and stalls for the full idle timeout before its first LLM call.

The same lock pattern can protect **OCR engines**, **TTS/speech
recognition**, or any other single-instance resource.  Use
``resource_name`` to label each lock instance for logging and metrics.

Thread-safety
-------------
All public methods are safe to call from any thread.  Background
ingestion threads call ``acquire()`` / ``release()``; the user-chat
path (web or email) calls ``claim_user_priority()`` on the thread that
will run the turn.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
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
    2. **User priority claimed** — ``claim_user_priority(task_id)`` marks
       the calling thread as a user thread and sets a flag that tells
       *other* (background) ``acquire()`` calls to back off.  The current
       holder is *not* interrupted, and the claiming thread is *not* made
       to wait on its own flag.
    3. **Idle timeout fires** — after ``idle_timeout`` seconds with no
       new ``claim_user_priority()`` call, the flag clears and
       background tasks resume.

    Example::

        lock = ResourceLock(ResourceLockConfig(idle_timeout=120))

        # Background ingestion thread
        def ingest_one_file(path):
            with lock.guard("ingest"):
                # LLM call here — defers while a user turn is active
                ...

        # Web-chat handler (called on every user message)
        def handle_user_message(msg):
            lock.claim_user_priority("chat")
            try:
                ...  # LLM call runs immediately (this thread is exempt)
            finally:
                lock.clear_user_priority()
    """

    def __init__(self, config: ResourceLockConfig | None = None):
        self.config = config or ResourceLockConfig()
        self._lock = threading.Lock()
        self._resource_free = threading.Event()
        self._resource_free.set()  # initially free
        self._user_active = threading.Event()
        self._idle_timer: threading.Timer | None = None
        self._held_by: str | None = None
        self._active_user_tokens: set[str] = set()
        #: Marks the *calling thread* as serving a user turn.  Set by
        #: ``claim_user_priority``; consulted by ``acquire`` so a user turn
        #: does not wait on the very flag it raised.  Thread-local because
        #: a user turn runs entirely on one request thread (the Gradio
        #: worker, the ``ThreadingHTTPServer`` handler, the email poller)
        #: and its subagents run inline on that same thread, whereas
        #: background work runs on unrelated threads that must still defer.
        self._local = threading.local()
        self._stats = {
            "total_acquisitions": 0,
            "user_priority_claims": 0,
            "background_waits": 0,
        }

    # -- Public API --------------------------------------------------------

    def acquire(self, task_id: str = "", timeout: float | None = None) -> bool:
        """Block until the resource is free and no user priority is active.

        A thread that has claimed user priority is exempt from the
        user-active gate: it *is* the priority, so making it wait on
        ``_user_active`` would have it block on its own signal until the
        idle timer fired — a self-inflicted stall of ``idle_timeout``
        seconds on every user turn.  Such a thread still takes the
        ``_resource_free`` mutex, so it queues normally against other LLM
        calls; it simply is not asked to defer to background pausing.

        Background threads — those that never claimed user priority — are
        unaffected and still wait while a user is active.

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

        is_user = getattr(self._local, "is_user", False)
        deadline = time.monotonic() + timeout if timeout else None

        while True:
            # If user is active, wait -- unless this thread IS the user.
            if self._user_active.is_set() and not is_user:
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
                    # A user thread may take the resource even while the
                    # user-active flag is set; a background thread may not.
                    if is_user or not self._user_active.is_set():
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

    def try_acquire(
        self, task_id: str = "maintenance", *, allow_user_token: str | None = None
    ) -> bool:
        """Acquire immediately if free and no other user turn is active."""
        if not self.config.enabled:
            return True
        with self._lock:
            if (not self._resource_free.is_set()
                    or self._active_user_tokens - {allow_user_token}):
                return False
            self._resource_free.clear()
            self._held_by = task_id or "maintenance"
            self._stats["total_acquisitions"] += 1
            logger.debug(
                "[%s] %s acquired resource without waiting",
                self.config.resource_name,
                self._held_by,
            )
            return True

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

        The calling thread is marked as a user thread so ``acquire`` can
        tell it apart from background work.  Without that marker the user
        turn would be indistinguishable from a background task and would
        block on the flag it had just raised.
        """
        if not self.config.enabled:
            return

        self._local.is_user = True
        token = getattr(self._local, "user_token", None)
        if token is None:
            token = uuid.uuid4().hex
            self._local.user_token = token
            with self._lock:
                self._active_user_tokens.add(token)
        self._stats["user_priority_claims"] += 1
        self._user_active.set()
        logger.debug(
            "[%s] User priority claimed by %s",
            self.config.resource_name,
            task_id,
        )
        self._reset_idle_timer()

    def clear_user_priority(self) -> None:
        """Un-mark the calling thread as a user thread.

        Call this at the end of a user turn.  Not strictly required — a
        pooled request thread is re-marked by the next
        ``claim_user_priority`` — but it keeps a thread that has finished
        serving a user from bypassing the gate while it goes on to do
        background work, which is exactly the deferral the lock exists to
        provide.
        """
        self._local.is_user = False
        token = getattr(self._local, "user_token", None)
        if token is not None:
            with self._lock:
                self._active_user_tokens.discard(token)
            self._local.user_token = None

    def release_user_priority(self) -> None:
        """Immediately release user priority (e.g. after explicit idle).

        Clears the *global* user-active flag so waiting background tasks
        resume at once instead of after ``idle_timeout``.

        This is NOT the end-of-turn operation, and must not be used as one.
        The 120 s window exists so the user can read the answer and type a
        follow-up; clearing the flag when a turn merely finishes would
        resume background work immediately and delete that grace period —
        which is the very deferral the lock exists to provide.  Use
        :meth:`clear_user_priority` at end of turn, and this only for an
        explicit "I am done for now" signal.
        """
        self._user_active.clear()
        self._cancel_idle_timer()
        logger.debug(
            "[%s] User priority released",
            self.config.resource_name,
        )

    def note_user_idle(self) -> None:
        """Handle an explicit "the user is done" signal.

        The one place where releasing user priority early is correct: the
        user (or the app) has said background work may proceed now, so
        there is no reason to keep waiting out the idle timeout.

        Clears the global flag *and* un-marks the calling thread, so a
        pooled thread that served the turn does not stay privileged
        afterwards.  Safe to call when no user turn is in flight.
        """
        logger.info(
            "[%s] Explicit user-idle signalled — resuming background tasks now",
            self.config.resource_name,
        )
        self.release_user_priority()
        self.clear_user_priority()

    @property
    def is_user_active(self) -> bool:
        return self._user_active.is_set()

    @property
    def current_user_token(self) -> str | None:
        return getattr(self._local, "user_token", None)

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
        self._local.is_user = False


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
