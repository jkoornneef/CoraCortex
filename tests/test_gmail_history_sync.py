"""Tests for Gmail historyId incremental sync (Phase 1 catch-up)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.google.gmail_history import HistoryExpiredError, walk_history
from src.google.gmail_plugin import GmailIngestionPlugin


class FakeHttpError(Exception):
    """Duck-typed googleapiclient HttpError (resp.status)."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.resp = SimpleNamespace(status=status)


class _Exec:
    def __init__(self, payload=None, exc: Exception | None = None):
        self._payload = payload
        self._exc = exc

    def execute(self):
        if self._exc is not None:
            raise self._exc
        return self._payload


class FakeHistoryResource:
    def __init__(self, owner: "FakeGmail"):
        self._owner = owner

    def list(self, **kwargs):
        self._owner.history_calls.append(kwargs)
        pages = self._owner.history_pages
        if self._owner.history_exc is not None:
            return _Exec(exc=self._owner.history_exc)
        if not pages:
            raise AssertionError("history.list called with no queued page")
        return _Exec(pages.pop(0))


class FakeMessagesResource:
    def __init__(self, owner: "FakeGmail"):
        self._owner = owner

    def list(self, **kwargs):
        self._owner.list_calls.append(kwargs)
        return _Exec(self._owner.list_resp)

    def get(self, **kwargs):
        self._owner.get_calls.append(kwargs)
        return _Exec(self._owner.raw_message)


class FakeGmail:
    """Minimal Gmail API Resource for discovery/watch tests."""

    def __init__(
        self,
        *,
        history_pages: list | None = None,
        history_exc: Exception | None = None,
        list_resp: dict | None = None,
        profile_exc: Exception | None = None,
        profile_history_id: str | int | None = None,
        watch_resp: dict | None = None,
        raw_message: dict | None = None,
    ):
        self.history_pages = list(history_pages or [])
        self.history_exc = history_exc
        self.list_resp = list_resp if list_resp is not None else {}
        self.profile_exc = profile_exc
        self.profile_history_id = profile_history_id
        self.watch_resp = watch_resp or {}
        self.raw_message = raw_message or {}
        self.history_calls: list[dict] = []
        self.list_calls: list[dict] = []
        self.watch_calls: list[dict] = []
        self.get_calls: list[dict] = []

    # googleapiclient surface
    def users(self):
        return self

    def history(self):
        return FakeHistoryResource(self)

    def messages(self):
        return FakeMessagesResource(self)

    def getProfile(self, **kwargs):
        payload = {"historyId": self.profile_history_id} if self.profile_history_id else {}
        return _Exec(payload, exc=self.profile_exc)

    def watch(self, **kwargs):
        self.watch_calls.append(kwargs)
        return _Exec(self.watch_resp)


# ---------------------------------------------------------------------------
# walk_history
# ---------------------------------------------------------------------------

class TestWalkHistory:
    def test_single_page_complete_returns_current_history_id(self) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [
                {"id": "10", "messages": [{"id": "m1"}]},
                {"id": "11", "messages": [{"id": "m2"}]},
            ],
            "historyId": "99",
        }])
        result = walk_history(gmail, start_history_id="5", labels=["INBOX"], max_messages=50)

        assert result.complete is True
        assert [m["id"] for m in result.messages] == ["m1", "m2"]
        assert result.new_history_id == "99"
        # Single configured label is applied server-side
        assert gmail.history_calls[0]["labelId"] == "INBOX"
        assert gmail.history_calls[0]["startHistoryId"] == "5"
        assert gmail.history_calls[0]["historyTypes"] == ["messageAdded"]

    def test_multiple_labels_not_sent_server_side(self) -> None:
        gmail = FakeGmail(history_pages=[{"history": [], "historyId": "9"}])
        walk_history(gmail, start_history_id="5", labels=["INBOX", "SENT"])
        assert "labelId" not in gmail.history_calls[0]

    def test_dedupes_messages_and_messages_added(self) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [{
                "id": "10",
                "messages": [{"id": "m1"}],
                "messagesAdded": [{"message": {"id": "m1"}}, {"message": {"id": "m2"}}],
            }],
            "historyId": "99",
        }])
        result = walk_history(gmail, start_history_id="5")
        assert [m["id"] for m in result.messages] == ["m1", "m2"]

    def test_cap_returns_incomplete_with_last_record_id(self) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [
                {"id": "10", "messages": [{"id": "m1"}]},
                {"id": "11", "messages": [{"id": "m2"}]},
                {"id": "12", "messages": [{"id": "m3"}]},
            ],
            "historyId": "99",
        }])
        result = walk_history(gmail, start_history_id="5", max_messages=2)

        assert result.complete is False
        assert [m["id"] for m in result.messages] == ["m1", "m2"]
        # Cursor stops at the last FULLY processed record — record 12 and
        # anything after is re-served next call.
        assert result.new_history_id == "11"

    def test_multipage_follows_next_page_token(self) -> None:
        gmail = FakeGmail(history_pages=[
            {"history": [{"id": "10", "messages": [{"id": "m1"}]}], "nextPageToken": "T"},
            {"history": [{"id": "11", "messages": [{"id": "m2"}]}], "historyId": "99"},
        ])
        result = walk_history(gmail, start_history_id="5")
        assert [m["id"] for m in result.messages] == ["m1", "m2"]
        assert result.complete is True and result.new_history_id == "99"
        assert gmail.history_calls[1]["pageToken"] == "T"

    def test_http_404_raises_history_expired(self) -> None:
        gmail = FakeGmail(history_exc=FakeHttpError(404))
        with pytest.raises(HistoryExpiredError):
            walk_history(gmail, start_history_id="stale")

    def test_other_errors_propagate(self) -> None:
        gmail = FakeGmail(history_exc=FakeHttpError(500))
        with pytest.raises(FakeHttpError):
            walk_history(gmail, start_history_id="5")


# ---------------------------------------------------------------------------
# GmailIngestionPlugin discovery tiers
# ---------------------------------------------------------------------------

def _plugin(tmp_path: Path, gmail: FakeGmail, history_id: str | None = None) -> GmailIngestionPlugin:
    state_file = tmp_path / "gmail_history.json"
    if history_id is not None:
        state_file.write_text(json.dumps({"history_id": history_id}), encoding="utf-8")
    plugin = GmailIngestionPlugin({
        "gmail_service": gmail,
        "labels": ["INBOX"],
        "max_results": 25,
        "history_id_path": str(state_file),
    })
    assert plugin._history_path == state_file
    return plugin


class TestGmailDiscoveryTiers:
    def test_tier1_history_walk_when_cursor_exists(self, tmp_path) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [{"id": "10", "messages": [{"id": "new1"}]}],
            "historyId": "99",
        }])
        plugin = _plugin(tmp_path, gmail, history_id="5")

        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["new1"]
        # Cursor advanced on disk; no full list performed
        assert json.loads(plugin._history_path.read_text())["history_id"] == "99"
        assert gmail.list_calls == []

    def test_tier2_full_sync_seeds_profile_cursor(self, tmp_path) -> None:
        gmail = FakeGmail(
            profile_history_id="12345",
            list_resp={"messages": [{"id": "m1"}, {"id": "m2"}]},
        )
        plugin = _plugin(tmp_path, gmail)  # no cursor → full sync

        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["m1", "m2"]
        # Cursor seeded from the pre-listing profile call
        assert json.loads(plugin._history_path.read_text())["history_id"] == "12345"

    def test_tier2_does_not_seed_when_profile_unavailable(self, tmp_path) -> None:
        gmail = FakeGmail(
            profile_exc=FakeHttpError(403),
            list_resp={"messages": [{"id": "m1"}]},
        )
        plugin = _plugin(tmp_path, gmail)
        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["m1"]
        # No profile cursor → nothing written; the next cycle just retries.
        if plugin._history_path.exists():
            assert not json.loads(plugin._history_path.read_text()).get("history_id")

    def test_expired_cursor_clears_and_falls_back_to_full_sync(self, tmp_path) -> None:
        gmail = FakeGmail(
            history_exc=FakeHttpError(404),
            profile_history_id="777",
            list_resp={"messages": [{"id": "fallback"}]},
        )
        plugin = _plugin(tmp_path, gmail, history_id="way-too-old")

        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["fallback"]
        # Stale cursor replaced by a fresh seed
        assert json.loads(plugin._history_path.read_text())["history_id"] == "777"

    def test_inert_without_service(self, tmp_path) -> None:
        plugin = GmailIngestionPlugin({
            "labels": ["INBOX"],
            "history_id_path": str(tmp_path / "h.json"),
        })
        assert list(plugin.discover_documents()) == []
        assert plugin.validate_config() is False

    def test_invalid_response_does_not_crash(self, tmp_path) -> None:
        gmail = FakeGmail(profile_history_id="1", list_resp="garbage")
        plugin = _plugin(tmp_path, gmail)
        assert list(plugin.discover_documents()) == []


class TestGmailBacklog:
    def test_bootstrap_saves_token_then_drains_one_page_per_cycle(self, tmp_path) -> None:
        # Cycle 1: no cursor → tier 2 — newest page + continuation token.
        gmail = FakeGmail(
            profile_history_id="100",
            list_resp={"messages": [{"id": "p1a"}, {"id": "p1b"}], "nextPageToken": "T2"},
        )
        plugin = _plugin(tmp_path, gmail)
        first = list(plugin.discover_documents())
        assert [p.name for p in first] == ["p1a", "p1b"]

        state = json.loads(plugin._history_path.read_text())
        assert state["history_id"] == "100"
        assert state["backlog_page_token"] == "T2"  # both keys coexist

        # Cycle 2: backlog page 2 (final) + tier 1 reports no new mail.
        gmail.list_resp = {"messages": [{"id": "p2a"}]}
        gmail.history_pages = [{"history": [], "historyId": "100"}]
        second = list(plugin.discover_documents())
        assert [p.name for p in second] == ["p2a"]

        state = json.loads(plugin._history_path.read_text())
        assert state["history_id"] == "100"
        assert "backlog_page_token" not in state  # drained

        # Cycle 3: backlog gone → only the history tier runs (no list call).
        gmail.history_pages = [{"history": [], "historyId": "100"}]
        list_calls_before = len(gmail.list_calls)
        third = list(plugin.discover_documents())
        assert third == []
        assert len(gmail.list_calls) == list_calls_before  # no tier-2/backlog

    def test_backlog_token_survives_history_save(self, tmp_path) -> None:
        """Saving the cursor must not clobber the backlog token (same file)."""
        gmail = FakeGmail(
            profile_history_id="100",
            list_resp={"messages": [{"id": "m1"}], "nextPageToken": "TX"},
        )
        plugin = _plugin(tmp_path, gmail)
        list(plugin.discover_documents())
        # A later cursor save (tier 1) must preserve the token.
        plugin._save_history_id("101")
        state = json.loads(plugin._history_path.read_text())
        assert state["history_id"] == "101"
        assert state["backlog_page_token"] == "TX"
