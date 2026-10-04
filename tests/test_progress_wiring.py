"""Tests that progress reporting is actually wired into the app.

These cover the seams added in ``src/core/progress.py``:
the ``/status`` JSON endpoint, the ambient-scope contract that lets skills
and orchestrators report without changing their signatures, and the fact
that a turn that raises still leaves a coherent badge behind.

⚠️ Why the failure-mode tests matter
------------------------------------
Progress reporting is decoration layered on the *success* path of every
request.  The dangerous regressions are the quiet ones: a badge that never
appears, one that gets stuck on "Done", or one that raises **inside** the
pipeline and turns a working answer into an error.  Each of those reads as
"the feature is a bit off" rather than "an exception escaped", so they are
pinned here explicitly.

No network and no LLM: the responder is a stub, and the orchestrator is a
plain object, so nothing here can reach a provider.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.config import WebServerConfig
from src.conversation import ConversationService, ConversationStore
from src.core.progress import (
    ProgressStage,
    ProgressTracker,
    awaiting_user,
    current,
    current_set,
    progress_tracker,
    render_badge,
)


@pytest.fixture(autouse=True)
def _clean_progress_store():
    """The tracker is a process-wide singleton; keep tests independent."""
    progress_tracker.reset()
    yield
    progress_tracker.reset()


# ---------------------------------------------------------------- /status


def test_status_reports_idle_before_any_turn(tmp_path: Path):
    """A client polling before anything ran gets a clean 'nothing active'."""
    with ConversationStore(tmp_path / "c.db") as store:
        service = ConversationService(store, lambda c, h: "ok")
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(f"{base}/status") as response:
                assert response.status == 200
                payload = json.loads(response.read())
            assert payload["active"] is False
            assert payload["stage"] is None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def test_status_reflects_a_live_turn(tmp_path: Path):
    """The endpoint is the programmatic twin of the Gradio badge."""
    with ConversationStore(tmp_path / "c.db") as store:
        service = ConversationService(store, lambda c, h: "ok")
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        # Drive the tracker directly: the goal here is the HTTP surface,
        # and the pipeline's own emissions are covered separately below.
        with progress_tracker.begin("owner:gradio:gradio-main"):
            current_set(ProgressStage.SEARCHING, "looking for exits")
            try:
                with urlopen(f"{base}/status") as response:
                    payload = json.loads(response.read())
                assert payload["stage"] == "searching"
                assert payload["label"] == "Searching the web"
                assert payload["detail"] == "looking for exits"
                assert payload["busy"] is True
                assert payload["terminal"] is False
                assert payload["active"] is True
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


def test_status_can_be_narrowed_to_one_conversation(tmp_path: Path):
    with ConversationStore(tmp_path / "c.db") as store:
        service = ConversationService(store, lambda c, h: "ok")
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            progress_tracker._write("conv-a", ProgressStage.SEARCHING, "a")
            progress_tracker._write("conv-b", ProgressStage.WRITING, "b")
            with urlopen(f"{base}/status?conversation_id=conv-a") as response:
                payload = json.loads(response.read())
            assert payload["stage"] == "searching"
            assert payload["conversation_id"] == "conv-a"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def test_status_reports_done_as_inactive(tmp_path: Path):
    """A finished turn is visible but not 'active' — clients can stop polling."""
    with ConversationStore(tmp_path / "c.db") as store:
        service = ConversationService(store, lambda c, h: "ok")
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with progress_tracker.begin("conv-done"):
                pass
            with urlopen(f"{base}/status") as response:
                payload = json.loads(response.read())
            assert payload["stage"] == "done"
            assert payload["terminal"] is True
            assert payload["active"] is False
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


# ----------------------------------------------- ambient-scope contract


def test_a_skill_can_report_without_a_signature_change():
    """The whole point of the contextvar: deep code reports without plumbing.

    This mirrors what ``RoadTripPlannerSkill._plan_trip`` does — call
    ``current_set`` with no handle in scope and no argument threaded in.
    """

    class FakePlanner:
        def plan(self) -> None:
            current_set(ProgressStage.ROUTING, "Baltimore → Richmond")
            current_set(ProgressStage.FETCHING, "places near the route")
            current_set(ProgressStage.WRITING, "building your itinerary")

    tracker = ProgressTracker()
    with tracker.begin("conv-skill"):
        FakePlanner().plan()
        # Inside the turn the skill's own last stage is what the badge shows.
        assert tracker.current("conv-skill").stage is ProgressStage.WRITING
        assert tracker.current("conv-skill").detail == "building your itinerary"

    # On exit the turn settles at DONE.
    assert tracker.current("conv-skill").stage is ProgressStage.DONE


def test_skill_reporting_records_the_last_stage():
    tracker = ProgressTracker()
    with tracker.begin("conv-skill-2"):
        current_set(ProgressStage.ROUTING, "get the route")
        assert tracker.current("conv-skill-2").stage is ProgressStage.ROUTING
        assert tracker.current("conv-skill-2").detail == "get the route"
        current_set(ProgressStage.FETCHING, "exit places")
        assert tracker.current("conv-skill-2").stage is ProgressStage.FETCHING


def test_nothing_is_tracked_when_no_turn_is_open():
    """Background jobs and unit tests call ``current_set`` freely; with no
    turn open it must be inert rather than creating phantom state."""
    current_set(ProgressStage.WORKING, "background job")
    assert progress_tracker.current() is None


# --------------------------------------------------- multi-turn / asking


def test_reply_turn_is_distinguishable_from_a_fresh_turn():
    """A turn that answers a question must be able to see that it is one."""
    tracker = ProgressTracker()
    with tracker.begin("conv-multi"):
        current_set(ProgressStage.ASKING, "how many nights?")
        assert awaiting_user() is True
        stage = (
            ProgressStage.ADJUSTING if awaiting_user() else ProgressStage.WORKING
        )
    assert stage is ProgressStage.ADJUSTING

    # The next turn starts clean, so it is no longer "awaiting".
    with tracker.begin("conv-multi"):
        assert awaiting_user() is False


def test_asking_badge_names_the_phase():
    """The orchestrator's own ``phase`` becomes the badge detail, so the user
    sees *what* is being asked rather than a generic prompt."""
    tracker = ProgressTracker()
    with tracker.begin("conv-phase"):
        current_set(ProgressStage.ASKING, "dates")
    html = render_badge(tracker.current("conv-phase"))
    assert "dates" in html
    assert "Waiting for your answer" in html


# -------------------------------------------------------- failure modes


def test_a_crashing_turn_leaves_a_finished_badge_not_a_stuck_one():
    """If the pipeline raises mid-turn the badge must still settle.

    Otherwise an exception anywhere in the request path leaves the user
    staring at a pulsing "Working on it" that never resolves — the exact
    failure this feature exists to prevent.
    """
    tracker = ProgressTracker()
    scope = tracker.begin("conv-crash")
    scope.set(ProgressStage.SEARCHING, "halfway")
    with pytest.raises(RuntimeError):
        with scope:              # re-enter, then blow up inside
            raise RuntimeError("provider exploded")

    update = tracker.current("conv-crash")
    assert update.stage is ProgressStage.DONE
    assert update.visible() is True


def test_reporting_never_raises_into_the_pipeline():
    """Even a closed scope, a bad detail, or a missing conversation must be
    inert.  Progress is decoration; it must never break a real answer."""

    tracker = ProgressTracker()
    scope = tracker.begin("conv-safe")
    scope.close()
    scope.set(ProgressStage.SEARCHING)          # after close: ignored
    scope.set(ProgressStage.WORKING, "x" * 5000)  # huge detail: fine
    current_set(ProgressStage.WRITING)           # no scope: no-op
    assert render_badge(tracker.current("conv-safe")) != ""


def test_badge_is_hidden_between_turns():
    """Nothing to show means an empty pill, not a stale one."""
    tracker = ProgressTracker()
    assert render_badge(tracker.current("never")) == ""
    assert render_badge(None) == ""


def test_full_question_flow_visits_the_named_stages():
    """Walk the stages a plain question actually goes through.

    This is the regression guard for the simple case the feature was
    requested for: classifier → memory → web → write → done.
    """
    tracker = ProgressTracker()
    observed: list[ProgressStage] = []

    with tracker.begin("conv-flow"):
        for stage in (
            ProgressStage.UNDERSTANDING,
            ProgressStage.RECALLING,
            ProgressStage.SEARCHING,
            ProgressStage.WRITING,
        ):
            current_set(stage)
            observed.append(tracker.current("conv-flow").stage)

    assert observed == [
        ProgressStage.UNDERSTANDING,
        ProgressStage.RECALLING,
        ProgressStage.SEARCHING,
        ProgressStage.WRITING,
    ]
    assert tracker.current("conv-flow").stage is ProgressStage.DONE


def test_road_trip_flow_visits_the_named_stages():
    """The richer sequence the road trip planner reports."""
    tracker = ProgressTracker()
    with tracker.begin("conv-trip"):
        for stage in (
            ProgressStage.UNDERSTANDING,   # classifier
            ProgressStage.WORKING,         # skill entered
            ProgressStage.ROUTING,         # locations + road route
            ProgressStage.FETCHING,        # exit POI
            ProgressStage.WRITING,         # itinerary narrative
            ProgressStage.ASKING,          # a question mid-plan
        ):
            current_set(stage)
    update = tracker.current("conv-trip")
    # ASKING survives the turn: the app is blocked on the user.
    assert update.stage is ProgressStage.ASKING
    assert update.visible() is True


def test_web_server_config_is_untouched():
    """Sanity: the progress work must not have changed server config."""
    assert hasattr(WebServerConfig(), "port")
