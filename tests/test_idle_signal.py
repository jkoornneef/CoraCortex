"""Explicit user-idle releases the LLM lock's user-priority window early.

Why this file exists
--------------------
`ResourceLock` holds user priority for ``idle_timeout`` (120 s) after the
last message so the user can read the answer and type a follow-up.  That
timer is a fixed guess: someone who has genuinely finished still blocks
ingestion, syncs and system-event ticks for the rest of the window.

`ResourceLock.note_user_idle()` ends that wait early — but only for an
*explicit* signal.  The trap this file guards is the obvious wiring:
calling it at the end of every turn.  That would resume background work
the instant a response was sent and delete the grace period, re-breaking
the deferral that commit 823d36d deliberately preserved.  So these tests
pin BOTH directions:

* an explicit signal releases the window, and
* ordinary turn completion does NOT.

Timing note: real sleeps and real threads throughout.  The lock reads
`time.monotonic()` directly rather than the injectable clock, so a frozen
test clock would make a contended `acquire` never return and every
elapsed-time assertion would pass vacuously.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from src.llm.idle_signal import IDLE_PHRASES, is_explicit_idle
from src.llm.resource_lock import ResourceLock, ResourceLockConfig


@contextmanager
def _expect_pipeline_entry():
    """Absorb the inevitable failure from an unstubbed pipeline.

    The bare assistant built for these tests has ``registry = None``, so a
    message that is *not* short-circuited by the idle guard walks into
    real pipeline code and raises.  Swallowing that here lets a test assert
    only what it cares about — that execution passed the guard — instead
    of having to stand up the whole assistant.
    """
    try:
        yield
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Recognising the signal
# ---------------------------------------------------------------------------

class TestIdleSignalRecognition:
    def test_the_canonical_phrases_match(self):
        for phrase in IDLE_PHRASES:
            assert is_explicit_idle(phrase), f"{phrase!r} should be recognised"

    def test_case_and_trailing_punctuation_do_not_matter(self):
        for text in ("Go ahead!", "GO AHEAD", "  go ahead.  ", "Go Ahead Now"):
            assert is_explicit_idle(text), f"{text!r} should be recognised"

    def test_collapsed_whitespace_still_matches(self):
        assert is_explicit_idle("i'm     done")

    def test_a_real_request_is_not_mistaken_for_the_signal(self):
        """The dangerous case: a false positive cancels a live conversation.

        "go ahead and delete my backups" is a genuine instruction. If this
        matched, the lock would stop protecting the user while they are
        still typing.
        """
        assert not is_explicit_idle("go ahead and delete my backups")
        assert not is_explicit_idle("go ahead with the Aruba trip planner")
        assert not is_explicit_idle("run pending tasks on the shared folder")

    def test_a_substring_of_a_real_request_does_not_match(self):
        assert not is_explicit_idle("please go ahead")
        assert not is_explicit_idle("I think I'm done with that, but also add milk")

    def test_empty_and_none_never_match(self):
        for value in ("", "   ", None, "\n\t"):
            assert not is_explicit_idle(value)

    def test_ordinary_questions_do_not_match(self):
        for text in (
            "what did we do in Aruba?",
            "how much was the drill at Costco?",
            "I'm done asking about invoices — what's next?",
        ):
            assert not is_explicit_idle(text), f"{text!r} should not release"


# ---------------------------------------------------------------------------
# note_user_idle — the explicit release
# ---------------------------------------------------------------------------

class TestNoteUserIdle:
    def test_it_clears_the_global_flag(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        assert lock.is_user_active

        lock.note_user_idle()

        assert not lock.is_user_active

    def test_it_cancels_the_idle_timer_so_it_cannot_reassert(self):
        """Otherwise the timer would fire later against a released lock."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        lock.note_user_idle()
        assert lock._idle_timer is None

    def test_it_also_unmarks_the_calling_thread(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        lock.note_user_idle()
        assert not getattr(lock._local, "is_user", False)

    def test_background_resumes_immediately_rather_than_after_the_timeout(self):
        """The whole point: a 30 s wait becomes a sub-second one."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")

        started = time.monotonic()
        lock.note_user_idle()
        acquired = lock.acquire("bg", timeout=30)
        elapsed = time.monotonic() - started

        assert acquired is True
        assert elapsed < 1.0, (
            f"background waited {elapsed:.1f}s after an explicit idle signal"
        )
        lock.release("bg")

    def test_it_is_safe_when_no_user_turn_is_in_flight(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.note_user_idle()          # must not raise
        assert not lock.is_user_active

    def test_a_second_idle_signal_is_harmless(self):
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        lock.note_user_idle()
        lock.note_user_idle()
        assert not lock.is_user_active

    def test_a_disabled_lock_is_a_no_op(self):
        lock = ResourceLock(ResourceLockConfig(enabled=False))
        lock.claim_user_priority("chat")
        lock.note_user_idle()
        assert lock.acquire("t", timeout=0) is True


# ---------------------------------------------------------------------------
# The trap: turn completion must NOT release
# ---------------------------------------------------------------------------

class TestEndOfTurnDoesNotRelease:
    def test_clear_user_priority_leaves_the_global_flag_set(self):
        """End of turn un-marks the THREAD, not the window.

        This is the distinction the whole design rests on. If
        `clear_user_priority` also cleared `_user_active`, the 120 s grace
        period would vanish on every turn.
        """
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        lock.clear_user_priority()

        assert lock.is_user_active, (
            "end-of-turn must not release the user-priority window"
        )

    def test_background_is_still_deferred_after_a_turn_ends(self):
        """End to end: a finished turn must not let background work in."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        lock.claim_user_priority("chat")
        lock.clear_user_priority()          # the turn is over

        acquired: list[bool] = []

        def background():
            acquired.append(lock.acquire("bg", timeout=1.0))

        t = threading.Thread(target=background)
        t.start()
        t.join(timeout=5)

        assert acquired == [False], (
            "background ran during the read-and-follow-up window"
        )

    def test_the_window_survives_across_several_turns(self):
        """A conversation of five turns still protects the follow-up."""
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        for _ in range(5):
            lock.claim_user_priority("chat")
            assert lock.acquire("chat:llm", timeout=5) is True
            lock.release("chat:llm")
            lock.clear_user_priority()

        assert lock.is_user_active, "the grace window must outlive the turns"


# ---------------------------------------------------------------------------
# Wiring: the assistant honours the signal
# ---------------------------------------------------------------------------

class TestAssistantHonoursTheSignal:
    """``_answer_impl`` releases the window before spending a model call."""

    def _assistant(self):
        from src.main import PersonalAssistant

        assistant = object.__new__(PersonalAssistant)
        lock = ResourceLock(ResourceLockConfig(enabled=True, idle_timeout=30))
        assistant.llm_lock = lock
        # Anything the guard fails to short-circuit will explode here,
        # which is how we know no LLM work was attempted.
        assistant.registry = None
        assistant.model_router = None
        return assistant, lock

    def test_the_signal_releases_the_window(self):
        assistant, lock = self._assistant()
        lock.claim_user_priority("chat")
        assert lock.is_user_active

        reply = assistant._answer_impl("go ahead")

        assert not lock.is_user_active, "the window should be released"
        assert "background" in reply.lower()

    def test_an_ordinary_message_does_not_release_it(self):
        """A normal question must fall through to the real pipeline.

        ``registry=None`` would blow up if execution continued, so simply
        not raising proves the guard did not claim the message.
        """
        assistant, lock = self._assistant()
        lock.claim_user_priority("chat")

        with _expect_pipeline_entry():
            assistant._answer_impl("what did we do in Aruba?")

        assert lock.is_user_active, (
            "an ordinary question must not end the user-priority window"
        )

    def test_the_signal_costs_no_model_call(self):
        """It is answered locally, so it works with the LLM unreachable."""
        assistant, _ = self._assistant()
        # No model_router, no registry, no memory store — nothing a model
        # call would need. Reaching a reply proves none was made.
        assert assistant._answer_impl("I'm done")

