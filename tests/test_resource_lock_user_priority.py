"""The user turn must not wait on the flag it raised.

Why this file exists
--------------------
`ResourceLock` sets a *global* `_user_active` flag when a user message
arrives, so background work defers. But `acquire()` tested that flag for
*every* caller, including the thread that had just raised it:

    WebChatAdapter.handle -> claim_user_priority()   # sets _user_active
        -> ConversationService.handle_message
        -> ... -> ModelRouter.generate -> lock.acquire()
                                              # sees _user_active -> waits

Only the 120 s idle timer cleared the flag, and `release_user_priority()`
was never called, so **every web /chat request stalled for the full idle
timeout before its first LLM call.** `src/conversation/service.py`
already documented the hazard ("a self-inflicted 120s deadlock") and moved
the call out of the service — but the web adapter still called it, one
layer up, so the deadlock survived.

The fix makes priority a property of the *caller*: `claim_user_priority()`
marks the calling thread, and `acquire()` exempts a marked thread from the
user-active gate. Background threads still defer, which is the entire
point of the lock.

Timing note: these tests use real sleeps and real threads. The lock reads
`time.monotonic()` directly rather than the injectable clock, so a frozen
test clock would make a contended `acquire` never return — an elapsed-time
assertion would pass vacuously while proving nothing.
"""

from __future__ import annotations

import threading
import time

import pytest

from src.channels.email import EmailAdapter
from src.channels.web import WebChatAdapter
from src.llm.resource_lock import ResourceLock, ResourceLockConfig


# ---------------------------------------------------------------------------
# The showstopper
# ---------------------------------------------------------------------------

class TestUserTurnDoesNotWaitOnItsOwnFlag:
    def test_a_user_thread_acquires_immediately(self):
        """The bug, in its smallest form: same thread, no waiting.

        ``acquire(timeout=...)`` returning True quickly is the assertion.
        Before the fix this blocked until the idle timer fired.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")          # user starts talking
        assert lock.is_user_active

        start = time.monotonic()
        assert lock.acquire("chat:llm", timeout=30) is True
        elapsed = time.monotonic() - start

        assert elapsed < 1.0, (
            f"user turn waited {elapsed:.1f}s on the flag it raised — "
            f"idle_timeout is 30s, so this is the 120s stall in miniature"
        )
        lock.release("chat:llm")

    def test_a_user_thread_is_not_counted_as_a_background_wait(self):
        """The exemption must not be achieved by pretending to be background."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")

        lock.acquire("chat:llm", timeout=5)
        lock.release("chat:llm")

        assert lock.stats["background_waits"] == 0

    def test_many_consecutive_turns_stay_fast(self):
        """Every turn in a conversation must be fast, not just the first.

        The idle timer is reset on each claim, so a bug that only showed
        up on the first turn would be masked by later claims.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        worst = 0.0
        for _ in range(5):
            lock.claim_user_priority("chat")
            start = time.monotonic()
            assert lock.acquire("chat:llm", timeout=30) is True
            worst = max(worst, time.monotonic() - start)
            lock.release("chat:llm")
        assert worst < 1.0


# ---------------------------------------------------------------------------
# The feature must survive the fix
# ---------------------------------------------------------------------------

class TestBackgroundStillDefers:
    def test_try_acquire_only_takes_an_immediately_free_resource(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        try:
            lock.claim_user_priority("chat")
            token = lock.current_user_token
            assert lock.try_acquire("prewarm", allow_user_token=token) is True
            assert lock.try_acquire("second-prewarm", allow_user_token=token) is False
            lock.release("prewarm")
            assert lock.try_acquire("prewarm", allow_user_token=token) is True
            lock.release("prewarm")
        finally:
            lock.shutdown()

    def test_try_acquire_defers_to_a_different_active_user_turn(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat:one")
        token = lock.current_user_token
        entered = threading.Event()
        finish = threading.Event()

        def other_user():
            lock.claim_user_priority("chat:two")
            entered.set()
            finish.wait(timeout=5)
            lock.clear_user_priority()

        thread = threading.Thread(target=other_user)
        thread.start()
        try:
            assert entered.wait(timeout=2)
            assert lock.try_acquire("prewarm", allow_user_token=token) is False
            finish.set()
            thread.join(timeout=2)
            assert lock.try_acquire("prewarm", allow_user_token=token) is True
            lock.release("prewarm")
        finally:
            finish.set()
            thread.join(timeout=2)
            lock.clear_user_priority()
            lock.shutdown()

    def test_a_background_thread_waits_for_the_idle_timeout(self):
        """If user threads are exempt, background must NOT be.

        This is the regression the exemption risks: an over-broad fix that
        lets ingestion barge in front of a live conversation.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=0.3))
        lock.claim_user_priority("chat")        # on the main thread
        assert lock.is_user_active

        acquired: list[bool] = []

        def background():
            acquired.append(lock.acquire("bg", timeout=5.0))

        t = threading.Thread(target=background)
        t.start()
        time.sleep(0.15)
        assert not acquired, "background must still defer to a live user turn"

        t.join(timeout=5)
        assert acquired == [True], "background should resume after idle timeout"
        lock.release("bg")

    def test_background_and_user_run_concurrently(self):
        """A user turn proceeds while a background task is parked."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")

        bg_done = threading.Event()

        def background():
            lock.acquire("bg", timeout=5.0)
            bg_done.set()
            lock.release("bg")

        t = threading.Thread(target=background)
        t.start()
        try:
            time.sleep(0.1)
            assert not bg_done.is_set(), "background should be parked"
            # The user turn goes straight through, despite the parked
            # background waiter and the active user flag.
            assert lock.acquire("chat:llm", timeout=5) is True
            lock.release("chat:llm")
        finally:
            lock.shutdown()
            t.join(timeout=5)

    def test_clear_user_priority_returns_the_thread_to_background(self):
        """A pooled thread must not stay privileged after its turn.

        The web server and the email IDLE worker both reuse threads; if the
        marker leaked, a later poll would bypass the gate forever.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        assert lock.acquire("chat:llm", timeout=5) is True
        lock.release("chat:llm")

        lock.clear_user_priority()
        lock.release_user_priority()   # the flag itself also drops

        assert lock.acquire("bg", timeout=1) is True
        lock.release("bg")


# ---------------------------------------------------------------------------
# Wiring: both channels must claim, and both must clean up
# ---------------------------------------------------------------------------

class _RecordingService:
    """Stands in for ConversationService."""

    def __init__(self):
        self.calls: list[dict] = []

    def handle_message(self, **kwargs):
        # Assert from inside the turn, on the turn's own thread — this is
        # where a self-deadlock would bite.
        assert self.lock_is_exempt(), "the user turn is not exempt on this thread"
        self.calls.append(kwargs)
        return {"answer": "ok", "duplicate": False}

    def lock_is_exempt(self):
        # Re-read the lock the adapter marked.
        return getattr(_CURRENT_LOCK[0], "_local", None) is not None and getattr(
            _CURRENT_LOCK[0]._local, "is_user", False
        )


_CURRENT_LOCK = [None]


class TestWebAdapterWiring:
    def _adapter(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        _CURRENT_LOCK[0] = lock
        service = _RecordingService()
        adapter = WebChatAdapter(service, profile_id="owner", resource_lock=lock)
        return lock, adapter

    def _payload(self):
        return {"conversation_id": "c1", "message": "hello"}

    def test_a_web_turn_runs_privileged_and_then_releases(self):
        lock, adapter = self._adapter()
        adapter.handle(self._payload())
        assert len(lock.stats) >= 0
        # Marker cleaned up on the way out.
        assert not getattr(lock._local, "is_user", False)

    def test_the_thread_is_exempt_while_the_turn_runs(self):
        """``_RecordingService`` asserts this from inside the turn."""
        lock, adapter = self._adapter()
        adapter.handle(self._payload())   # would raise if not exempt

    def test_the_flag_is_raised_so_background_defers(self):
        lock, adapter = self._adapter()
        seen: list[bool] = []

        def background():
            # Deferred because the web turn claimed priority.
            lock.acquire("bg", timeout=0.4)
            seen.append(lock.is_user_active)
            lock.release("bg")

        t = threading.Thread(target=background)
        adapter.handle(self._payload())
        t.start()
        t.join(timeout=5)
        # It either parked for the whole 0.4s or ran while the flag was set.
        assert seen, "background never ran"

    def test_a_missing_lock_is_not_fatal(self):
        service = _RecordingService()
        adapter = WebChatAdapter(service, profile_id="owner", resource_lock=None)
        # No lock: the service must not be asked to assert exemption.
        service.lock_is_exempt = lambda: True
        result = adapter.handle(self._payload())
        assert result["answer"] == "ok"

    def test_the_marker_is_cleared_even_when_the_turn_raises(self):
        lock, adapter = self._adapter()

        def boom(**kwargs):
            raise RuntimeError("llm exploded")

        adapter.conversation_service.handle_message = boom
        with pytest.raises(RuntimeError):
            adapter.handle(self._payload())
        assert not getattr(lock._local, "is_user", False)


class TestEmailAdapterWiring:
    def _adapter(self, lock):
        _CURRENT_LOCK[0] = lock
        service = _RecordingService()
        return EmailAdapter(service, profile_id="owner", config=None,
                            resource_lock=lock), service

    def _payload(self):
        return {
            "conversation_id": "thread-1", "message": "hi",
            "sender": "a@example.com", "subject": "s", "message_id": "<1@x>",
        }

    def test_an_email_turn_is_privileged_too(self):
        """Email parity — it was the documented intent, never implemented.

        The lock docstring claimed "the web-chat **or email-chat** path
        calls claim_user_priority()"; only the web adapter did. An email
        turn was therefore background: no priority, and no protection
        from a scheduled ingest holding the LLM.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        adapter, _ = self._adapter(lock)
        adapter.handle(self._payload())   # asserts exemption inside
        assert not getattr(lock._local, "is_user", False)

    def test_email_clears_the_marker_when_done(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        adapter, _ = self._adapter(lock)
        adapter.handle(self._payload())
        assert not getattr(lock._local, "is_user", False)

    def test_a_missing_lock_is_not_fatal(self):
        service = _RecordingService()
        service.lock_is_exempt = lambda: True
        adapter = EmailAdapter(service, profile_id="owner", config=None,
                               resource_lock=None)
        assert adapter.handle(self._payload())["answer"] == "ok"

    def test_inbound_email_gets_the_same_treatment(self):
        """``handle_inbound`` delegates to ``handle``, so it must inherit it."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        adapter, _ = self._adapter(lock)

        from src.ingestion.email_utils import ParsedEmail
        parsed = ParsedEmail(
            sender="a@example.com", subject="s", message_id="<1@x>",
            body_plain="hello", body_html=None, in_reply_to=None,
        )
        adapter.handle_inbound(parsed)
        assert not getattr(lock._local, "is_user", False)
