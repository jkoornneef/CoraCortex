"""Tests for the CLI chat surface — choice attachment and /chat/choice.

The CLI (``src/cli_chat.py``) is a thin client of the web API; what it
cannot do for itself is *see* the pending picker question and *answer* it.
That plumbing lives in ``create_web_server`` (``choice_provider`` /
``choice_handler``), and these tests pin it down at the HTTP level plus
the pure rendering helpers the CLI uses to draw stacked buttons.
"""

from __future__ import annotations

import json
from http.client import HTTPConnection
from threading import Thread

import pytest
import httpx

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.cli_chat import CoraApiClient, CoraApiError, choice_buttons, resolve_pick
from src.ui.choice_picker import build_picker


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _FakeConversationService:
    """Minimal stub for ConversationService used by WebChatAdapter."""

    def handle_message(self, **kwargs):
        return {"answer": "ok", "conversation_id": "test"}


@pytest.fixture
def picker_request() -> dict:
    return build_picker(
        kind="overnight",
        question="Which hotel works for the night of day 2?",
        options=[
            {"id": "marriott", "label": "Marriott Downtown"},
            {"id": "holiday_inn", "label": "Holiday Inn Express"},
        ],
        allow_free_text=True,
    )


@pytest.fixture
def state(picker_request):
    return {"pending": picker_request, "chosen": []}


@pytest.fixture
def server(state):
    adapter = WebChatAdapter(_FakeConversationService(), profile_id="owner")

    def provider():
        return state["pending"]

    def handler(ref):
        state["chosen"].append(ref)
        state["pending"] = None
        return f"recorded {ref}"

    srv = create_web_server(
        adapter,
        host="127.0.0.1",
        port=0,  # let OS pick a free port
        choice_provider=provider,
        choice_handler=handler,
    )
    port = srv.server_address[1]
    thread = Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, port, state
    srv.shutdown()


def _post(port: int, path: str, payload: dict) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode()
    conn.request("POST", path, body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    return resp.status, data


# ===========================================================================
# /chat — the pending choice rides along
# ===========================================================================

class TestChatCarriesChoice:
    def test_chat_includes_pending_choice(self, server):
        _, port, _ = server
        status, data = _post(port, "/chat", {
            "conversation_id": "cli",
            "message": "where should we stop?",
        })
        assert status == 200
        assert data["answer"] == "ok"
        choice = data["choice"]
        assert choice["kind"] == "overnight"
        assert choice["question"].startswith("Which hotel")
        assert [o["id"] for o in choice["options"]] == ["marriott", "holiday_inn"]

    def test_chat_omits_choice_when_nothing_pending(self, server):
        _, port, state = server
        state["pending"] = None
        status, data = _post(port, "/chat", {"conversation_id": "cli", "message": "hi"})
        assert status == 200
        assert data["answer"] == "ok"
        assert "choice" not in data

    def test_junk_provider_result_does_not_break_chat(self, server):
        _, port, state = server
        # A misbehaving provider that returns a non-dict is forwarded as-is;
        # the CLI treats anything odd as "no buttons" rather than crashing,
        # and the chat answer must survive either way.
        state["pending"] = "not a dict"
        status, data = _post(port, "/chat", {"conversation_id": "cli", "message": "hi"})
        assert status == 200
        assert data["answer"] == "ok"
        assert data.get("choice") == "not a dict"


# ===========================================================================
# /chat/choice — answering the picker
# ===========================================================================

class TestChatChoiceEndpoint:
    def test_choice_routes_ref_to_handler(self, server):
        _, port, state = server
        status, data = _post(port, "/chat/choice", {
            "conversation_id": "cli",
            "ref": "marriott",
        })
        assert status == 200
        assert data["answer"] == "recorded marriott"
        assert state["chosen"] == ["marriott"]
        # Handler cleared the pending question, so nothing is refreshed.
        assert data["choice"] is None

    def test_choice_returns_followup_question(self, state, picker_request):
        # A flow can ask a second question straight after an answer; the
        # response should carry it so the client's next render is free.
        followup = build_picker(
            kind="calendar_add",
            question="Add this to your calendar?",
            options=[{"id": "yes", "label": "Yes"}, {"id": "no", "label": "No"}],
        )
        adapter = WebChatAdapter(_FakeConversationService(), profile_id="owner")

        def provider():
            return state["pending"]

        def handler(ref):
            state["pending"] = followup  # answer one question, ask the next
            return "next question"

        srv = create_web_server(
            adapter, host="127.0.0.1", port=0,
            choice_provider=provider, choice_handler=handler,
        )
        port = srv.server_address[1]
        Thread(target=srv.serve_forever, daemon=True).start()
        try:
            status, data = _post(port, "/chat/choice", {"ref": "marriott"})
            assert status == 200
            assert data["answer"] == "next question"
            assert data["choice"] == followup
        finally:
            srv.shutdown()

    def test_choice_requires_ref(self, server):
        _, port, _ = server
        status, data = _post(port, "/chat/choice", {"conversation_id": "cli"})
        assert status == 400
        assert "ref" in data["error"]

    def test_choice_without_handler_is_503(self, server):
        srv, port, _ = server
        adapter = WebChatAdapter(_FakeConversationService(), profile_id="owner")
        bare = create_web_server(adapter, host="127.0.0.1", port=0)
        bare_port = bare.server_address[1]
        Thread(target=bare.serve_forever, daemon=True).start()
        try:
            status, data = _post(bare_port, "/chat/choice", {"ref": "x"})
            assert status == 503
            assert "choice" in data["error"]
        finally:
            bare.shutdown()


# ===========================================================================
# Stacked-buttons rendering (pure CLI helpers)
# ===========================================================================

class TestChoiceRendering:
    def test_buttons_are_numbered_and_stacked(self, picker_request):
        assert choice_buttons(picker_request) == [
            "[1] Marriott Downtown",
            "[2] Holiday Inn Express",
            "[3] Other (I'll name my own)",
        ]

    def test_no_buttons_for_none(self):
        assert choice_buttons(None) == []

    def test_number_picks_the_opaque_ref(self, picker_request):
        assert resolve_pick(picker_request, "1") == ("ref", "marriott")
        assert resolve_pick(picker_request, "2") == ("ref", "holiday_inn")

    def test_other_button_asks_for_free_text(self, picker_request):
        assert resolve_pick(picker_request, "3") == ("text", "")

    def test_free_text_passes_through(self, picker_request):
        assert resolve_pick(picker_request, "something else") == ("text", "something else")

    def test_empty_and_whitespace_are_no_pick(self, picker_request):
        assert resolve_pick(picker_request, "") is None
        assert resolve_pick(picker_request, "   ") is None

    def test_out_of_range_number_falls_through_to_text(self, picker_request):
        # Not a trap: a user typing "7" when only 3 buttons exist just has
        # something else to say, and the typed path converges server-side.
        assert resolve_pick(picker_request, "7") == ("text", "7")


# ===========================================================================
# Health preflight — 503 means "degraded", not "unreachable"
# ===========================================================================

def _client_with(handler) -> CoraApiClient:
    """A CoraApiClient whose transport is a mock — no sockets involved."""
    api = CoraApiClient("http://cora.test")
    api._client.close()
    api._client = httpx.Client(transport=httpx.MockTransport(handler))
    return api


class TestHealthTolerance:
    def test_health_accepts_503_degraded(self):
        # The real server answers 503 when any subsystem is unhappy, but
        # the report is still valid JSON and chat keeps working — the CLI
        # must not treat this as "server down" (that was the original bug).
        api = _client_with(lambda request: httpx.Response(
            503, json={"status": "degraded", "subsystems": {"google": {"state": "error"}}},
        ))
        report = api.health()
        assert report["status"] == "degraded"

    def test_health_passes_through_200(self):
        api = _client_with(lambda request: httpx.Response(
            200, json={"status": "ok", "subsystems": {}},
        ))
        assert api.health()["status"] == "ok"

    def test_health_still_raises_on_hard_errors(self):
        api = _client_with(lambda request: httpx.Response(
            404, json={"error": "not found"},
        ))
        with pytest.raises(CoraApiError):
            api.health()

    def test_plain_get_does_not_swallow_503(self):
        # Only /health opts into 503-as-data; every other route keeps the
        # strict behaviour so real errors still surface.
        api = _client_with(lambda request: httpx.Response(
            503, json={"error": "todo store not available"},
        ))
        with pytest.raises(CoraApiError):
            api.get("/api/todos")
