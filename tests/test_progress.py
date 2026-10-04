"""Tests for :mod:`src.core.progress`.

No network, no LLM, no Gradio import — this exercises the tracker, the
stage vocabulary, the ambient contextvar, and the pure badge renderer.

What these tests are really guarding
------------------------------------
Progress reporting sits on the *success* path of every request, so a bug
here is invisible until the app is mid-turn and the badge throws.  Three
properties matter most:

1. **It never raises into the pipeline.**  ``current_set`` must be a no-op
   outside a turn so skills and background jobs keep working unchanged.
2. **It is thread-safe.**  The store is shared by the Gradio worker, the
   threaded JSON API, and the email channel.
3. **Terminal states don't stick.**  A "Done" badge must fade, and a
   "waiting for your answer" badge must survive the turn that set it —
   otherwise a multi-turn flow reads as finished when it is actually
   blocked on the user.
"""

from __future__ import annotations

import threading
import time

import pytest

from src.core.progress import (
    STAGE_SPECS,
    TERMINAL_LINGER_S,
    ProgressScope,
    ProgressStage,
    ProgressTracker,
    ProgressUpdate,
    awaiting_user,
    current,
    current_set,
    render_badge,
)


# ---------------------------------------------------------------- stages


def test_every_stage_has_presentation():
    """A stage with no label/colour/icon would render an empty pill."""
    for stage in ProgressStage:
        assert stage in STAGE_SPECS, f"{stage} missing from STAGE_SPECS"
        spec = STAGE_SPECS[stage]
        assert spec.label, f"{stage} has no label"
        assert spec.icon, f"{stage} has no icon"
        assert spec.colour, f"{stage} has no colour"


def test_the_states_the_user_asked_for_are_representable():
    """The vocabulary named in the feature request must exist."""
    expected = {
        "UNDERSTANDING",   # Understand your message (llm lite)
        "RECALLING",       # Trying to remember
        "SEARCHING",       # Searching the web
        "WRITING",         # Writing a response
        "DONE",            # clear, done
        "WORKING",         # road trip: planning stops etc.
        "ROUTING",         # road trip: gets a route, finds exits
        "FETCHING",        # road trip: fetching exit POI
        "ASKING",          # road trip: asking user a question
        "ADJUSTING",       # road trip: adjusting for user response
        "IDLE",            # clear
        "FAILED",
    }
    assert expected <= {s.name for s in ProgressStage}


def test_stage_values_are_stable_strings():
    """Values are used in the JSON API, so they must not be renamed casually."""
    assert ProgressStage.IDLE.value == "idle"
    assert ProgressStage.DONE.value == "done"
    assert ProgressStage.ASKING.value == "asking"


# ---------------------------------------------------------------- tracker


def test_begin_seeds_a_visible_stage():
    tracker = ProgressTracker()
    scope = tracker.begin("conv-1")
    try:
        update = tracker.current("conv-1")
        assert update is not None
        # Seeding makes the badge appear immediately, before the first
        # real stage is set — otherwise there is a blank gap at turn start.
        assert update.stage is ProgressStage.UNDERSTANDING
        assert update.visible() is True
    finally:
        scope.close()


def test_set_updates_stage_and_detail():
    tracker = ProgressTracker()
    with tracker.begin("conv-2"):
        scope = current()
        scope.set(ProgressStage.SEARCHING, detail="looking for exits")
        update = tracker.current("conv-2")
        assert update.stage is ProgressStage.SEARCHING
        assert update.detail == "looking for exits"


def test_conversations_are_isolated():
    """Concurrent turns must not overwrite each other's badge.

    Asserted *during* the turns: a completed turn legitimately parks at
    DONE, so checking afterwards would only prove the teardown ran.
    """
    tracker = ProgressTracker()
    with tracker.begin("a"):
        current().set(ProgressStage.SEARCHING, "a-search")
        with tracker.begin("b"):
            current().set(ProgressStage.RECALLING, "b-recall")
            # The inner turn must not have clobbered the outer one.
            assert tracker.current("a").stage is ProgressStage.SEARCHING
            assert tracker.current("a").detail == "a-search"
            assert tracker.current("b").stage is ProgressStage.RECALLING
            assert tracker.current("b").detail == "b-recall"


def test_current_without_id_returns_most_recent():
    tracker = ProgressTracker()
    with tracker.begin("old"):
        current().set(ProgressStage.WORKING)
        # While "old" is live it is the most recent.
        assert tracker.current().conversation_id == "old"
    with tracker.begin("new"):
        current().set(ProgressStage.WRITING)
        # Starting a second turn makes it the most recent.
        assert tracker.current().conversation_id == "new"


def test_current_returns_none_when_nothing_tracked():
    assert ProgressTracker().current() is None


def test_current_returns_none_for_unknown_id():
    assert ProgressTracker().current("never-seen") is None


def test_started_at_survives_stage_changes():
    """Elapsed time spans the whole turn, not just the last stage.

    Deliberately avoids asserting a wall-clock duration: on Windows
    ``time.monotonic()`` has ~15 ms granularity, so a sleep-based
    assertion would be flaky here and only here.  What matters is that the
    start is carried forward untouched as stages advance.
    """
    tracker = ProgressTracker()
    with tracker.begin("conv-t"):
        seeded = tracker.current("conv-t").started_at
        current().set(ProgressStage.RECALLING)
        assert tracker.current("conv-t").started_at == seeded
        current().set(ProgressStage.WRITING)
        assert tracker.current("conv-t").started_at == seeded


def test_elapsed_keeps_growing_while_a_stage_is_unchanged():
    """``elapsed_s`` must track the turn, not the last stage change.

    Regression: elapsed was computed as ``updated_at - started_at``, so a
    request sitting in one long LLM call reported a frozen number for the
    whole call — hiding the very stall the badge exists to reveal.  Pinned
    here because it only shows up during a *long* stage, which unit tests
    with instant stages will never hit.
    """
    tracker = ProgressTracker()
    with tracker.begin("conv-stall"):
        current().set(ProgressStage.WRITING)
        first = tracker.current("conv-stall").elapsed
        # No further writes — exactly what a slow provider looks like.
        time.sleep(0.05)
        second = tracker.current("conv-stall").elapsed
    assert second > first, "elapsed froze while the turn was still running"


def test_seq_increases_with_every_write():
    """The badge orders conversations by write counter, not by clock — two
    writes inside the same clock tick must still be distinguishable."""
    tracker = ProgressTracker()
    seen = []
    with tracker.begin("conv-seq"):
        for _ in range(5):
            seen.append(tracker.current("conv-seq").seq)
            current().set(ProgressStage.WORKING)
    assert seen == sorted(seen)
    assert len(set(seen)) == len(seen)


def test_seq_orders_rapid_turns_deterministically():
    """Two turns written inside one clock tick must still order correctly."""
    tracker = ProgressTracker()
    tracker._write("first", ProgressStage.WORKING, "")
    tracker._write("second", ProgressStage.SEARCHING, "")
    assert tracker.current().conversation_id == "second"


# ---------------------------------------------------------------- terminal


def test_close_parks_at_done():
    tracker = ProgressTracker()
    with tracker.begin("conv-3"):
        current().set(ProgressStage.WRITING)
    assert tracker.current("conv-3").stage is ProgressStage.DONE


def test_done_lingers_then_hides():
    """A finished badge must not stick around forever."""
    tracker = ProgressTracker()
    with tracker.begin("conv-4"):
        pass
    update = tracker.current("conv-4")
    assert update.stage is ProgressStage.DONE
    assert update.visible() is True
    # Simulate the clock moving past the linger window.
    assert update.visible(now=update.updated_at + TERMINAL_LINGER_S + 1) is False


def test_close_does_not_overwrite_asking():
    """The multi-turn case: waiting on the user must survive the turn.

    If ``close()`` stamped DONE over ASKING, the badge would claim the
    work finished while the app is actually blocked on a question.
    """
    tracker = ProgressTracker()
    with tracker.begin("conv-5"):
        current().set(ProgressStage.ASKING, "how many nights?")
    update = tracker.current("conv-5")
    assert update.stage is ProgressStage.ASKING
    assert update.detail == "how many nights?"
    assert update.visible() is True


def test_close_does_not_overwrite_failed():
    tracker = ProgressTracker()
    with tracker.begin("conv-6"):
        current().set(ProgressStage.FAILED, "provider outage")
    assert tracker.current("conv-6").stage is ProgressStage.FAILED


def test_new_turn_clears_a_stale_asking():
    """After the user answers, the next turn must not claim it is still
    waiting on them."""
    tracker = ProgressTracker()
    with tracker.begin("conv-7"):
        current().set(ProgressStage.ASKING)
    with tracker.begin("conv-7"):
        # Inside the new turn the badge must already have moved off ASKING.
        assert tracker.current("conv-7").stage is ProgressStage.UNDERSTANDING
        assert awaiting_user() is False
        current().set(ProgressStage.WRITING)
        assert tracker.current("conv-7").stage is ProgressStage.WRITING


def test_awaiting_user_detects_a_reply_turn():
    """The second turn of a multi-turn flow should read as an adjustment."""
    tracker = ProgressTracker()
    with tracker.begin("conv-8"):
        current().set(ProgressStage.ASKING)
        assert awaiting_user() is True


def test_awaiting_user_false_on_a_fresh_turn():
    tracker = ProgressTracker()
    with tracker.begin("conv-9"):
        assert awaiting_user() is False


def test_awaiting_user_false_outside_a_turn():
    assert awaiting_user() is False


# ---------------------------------------------------------------- contextvar


def test_current_is_none_outside_a_turn():
    assert current() is None


def test_current_set_is_a_noop_outside_a_turn():
    """Instrumented skills call this unconditionally; it must never raise
    and must never invent a turn."""
    current_set(ProgressStage.SEARCHING)  # must not raise
    assert current() is None


def test_scope_is_restored_after_exit():
    tracker = ProgressTracker()
    with tracker.begin("outer"):
        assert current() is not None
        inner = ProgressScope(tracker, "inner")
        with inner:
            assert current() is inner
        assert current().conversation_id == "outer"


def test_scope_close_is_idempotent():
    tracker = ProgressTracker()
    scope = tracker.begin("conv-10")
    scope.set(ProgressStage.WRITING)
    scope.close()
    scope.close()  # must not raise or overwrite DONE with DONE


def test_set_after_close_is_ignored():
    """Late writes from a detached thread must not resurrect a badge."""
    tracker = ProgressTracker()
    scope = tracker.begin("conv-11")
    scope.close()
    scope.set(ProgressStage.SEARCHING)
    assert tracker.current("conv-11").stage is ProgressStage.DONE


def test_nested_turns_do_not_clobber_the_outer_scope():
    tracker = ProgressTracker()
    with tracker.begin("outer-conv"):
        current().set(ProgressStage.WORKING, "outer work")
        with tracker.begin("inner-conv"):
            current().set(ProgressStage.SEARCHING, "inner work")
            assert tracker.current("inner-conv").stage is ProgressStage.SEARCHING
        # Back in the outer turn, its state must be intact.
        assert tracker.current("outer-conv").stage is ProgressStage.WORKING
        assert current().conversation_id == "outer-conv"


# ---------------------------------------------------------------- threads


def test_concurrent_writes_do_not_corrupt_the_store():
    """The tracker is shared by the Gradio worker, the threaded web API and
    the email channel, so it must survive concurrent turns."""
    tracker = ProgressTracker()
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            with tracker.begin(f"conv-thread-{n}"):
                for _ in range(50):
                    current_set(ProgressStage.WORKING, f"t{n}")
                    tracker.current(f"conv-thread-{n}")
                    tracker.current()
        except BaseException as exc:  # noqa: BLE001 — surface in the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
    for n in range(8):
        assert tracker.current(f"conv-thread-{n}") is not None


# ---------------------------------------------------------------- visibility


def test_idle_is_never_visible():
    assert ProgressUpdate(stage=ProgressStage.IDLE).visible() is False


def test_working_stages_are_always_visible():
    for stage in (
        ProgressStage.UNDERSTANDING, ProgressStage.RECALLING,
        ProgressStage.SEARCHING, ProgressStage.WORKING,
        ProgressStage.ROUTING, ProgressStage.FETCHING,
        ProgressStage.WRITING,
    ):
        assert ProgressUpdate(stage=stage).visible() is True, stage


# ---------------------------------------------------------------- rendering


def test_render_badge_empty_when_idle():
    assert render_badge(None) == ""
    assert render_badge(ProgressUpdate(stage=ProgressStage.IDLE)) == ""


def test_render_badge_contains_icon_and_label():
    out = render_badge(ProgressUpdate(stage=ProgressStage.SEARCHING))
    spec = STAGE_SPECS[ProgressStage.SEARCHING]
    assert spec.icon in out
    assert spec.label in out
    assert spec.badge_colour in out


def test_render_badge_shows_detail():
    out = render_badge(
        ProgressUpdate(stage=ProgressStage.ROUTING, detail="Baltimore → DC")
    )
    assert "Baltimore &rarr; DC" in out or "Baltimore → DC" in out


def test_render_badge_escapes_untrusted_detail():
    """Detail is free text from stage code; it must not inject markup."""
    nasty = '<script>alert(1)</script>'
    out = render_badge(
        ProgressUpdate(stage=ProgressStage.WORKING, detail=nasty)
    )
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_render_badge_hides_after_linger():
    update = ProgressUpdate(stage=ProgressStage.DONE)
    assert render_badge(update) != ""
    assert render_badge(update, now=update.updated_at + TERMINAL_LINGER_S + 1) == ""


def test_render_badge_asks_for_reply():
    """The user-facing copy for a blocked-on-user turn."""
    out = render_badge(ProgressUpdate(stage=ProgressStage.ASKING))
    assert STAGE_SPECS[ProgressStage.ASKING].label in out
    # A waiting badge must not pulse — it is not working, it is waiting.
    assert "animation" not in out


def test_working_badge_pulses():
    out = render_badge(ProgressUpdate(stage=ProgressStage.WORKING))
    assert "animation" in out


# ---------------------------------------------------------------- serialising


def test_to_dict_is_json_safe():
    import json
    payload = ProgressUpdate(
        stage=ProgressStage.SEARCHING, detail="q", conversation_id="c"
    ).to_dict()
    # Must not raise, and must carry the fields the API documents.
    assert json.loads(json.dumps(payload))["stage"] == "searching"
    assert payload["label"] == STAGE_SPECS[ProgressStage.SEARCHING].label
    assert payload["terminal"] is False
    assert payload["visible"] is True


def test_reset_clears_everything():
    tracker = ProgressTracker()
    with tracker.begin("conv-reset"):
        pass
    tracker.reset()
    assert tracker.current("conv-reset") is None
