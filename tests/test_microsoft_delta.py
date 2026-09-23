"""Tests for the Microsoft Graph delta-query helper (Phase 1)."""

from __future__ import annotations

from src.microsoft.delta import GraphDeltaPuller, _to_path
from src.stores.sync_state import SyncStateStore


class FakeGraphClient:
    """Returns queued responses and records every call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def get(self, path: str, **kwargs):
        self.calls.append((path, kwargs))
        if not self._responses:
            return None
        return self._responses.pop(0)


DELTA_LINK = "https://graph.microsoft.com/v1.0/me/events/delta?$deltatoken=TOK1"
NEXT_LINK = "https://graph.microsoft.com/v1.0/me/events/delta?$skiptoken=SKIP1"


class TestGraphDeltaPuller:
    def _puller(self, client, state, **kwargs):
        defaults = dict(key="ms_test", initial_path="/me/events/delta")
        defaults.update(kwargs)
        return GraphDeltaPuller(client, state, **defaults)

    def test_no_state_returns_none_without_calling_client(self) -> None:
        client = FakeGraphClient([])
        puller = self._puller(client, None)
        assert puller.fetch() is None
        assert client.calls == []

    def test_fresh_round_parses_items_and_saves_deltalink(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        client = FakeGraphClient([
            {"value": [{"id": "a"}, {"id": "b"}], "@odata.deltaLink": DELTA_LINK},
        ])
        batch = self._puller(
            client, state, initial_params={"startDateTime": "2026-01-01"}, page_size=25,
        ).fetch()

        assert batch is not None and batch.complete is True
        assert [i["id"] for i in batch.items] == ["a", "b"]
        assert state.get("ms_test:link") == DELTA_LINK
        assert state.get("ms_test:pending") is None
        assert state.get("ms_test:last_sync") is not None
        # Initial path got the params encoded
        assert "startDateTime=2026-01-01" in client.calls[0][0]
        # Page-size hint sent on the fresh start only
        assert client.calls[0][1]["headers"] == {"Prefer": "odata.maxpagesize=25"}

    def test_second_round_starts_from_stored_deltalink(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        state.set("ms_test:link", DELTA_LINK)
        client = FakeGraphClient([{"value": [{"id": "x"}], "@odata.deltaLink": DELTA_LINK}])
        batch = self._puller(client, state).fetch()

        assert batch is not None
        assert client.calls[0][0] == "/me/events/delta?$deltatoken=TOK1"
        assert "headers" not in client.calls[0][1]  # no hint on continuation

    def test_removed_entries_collected_separately(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        client = FakeGraphClient([
            {
                "value": [
                    {"id": "keep"},
                    {"id": "gone1", "@removed": {"reason": "deleted"}},
                    {"@removed": {"reason": "deleted"}},  # no id → ignored
                ],
                "@odata.deltaLink": DELTA_LINK,
            },
        ])
        batch = self._puller(client, state).fetch()
        assert batch is not None
        assert [i["id"] for i in batch.items] == ["keep"]
        assert batch.removed == ["gone1"]

    def test_page_budget_saves_pending_and_resumes(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        client = FakeGraphClient([
            {"value": [{"id": "p1"}], "@odata.nextLink": NEXT_LINK},
            {"value": [{"id": "p2"}], "@odata.deltaLink": DELTA_LINK},
        ])
        puller = self._puller(client, state, max_pages=1)

        first = puller.fetch()
        assert first is not None and first.complete is False
        assert state.get("ms_test:pending") == NEXT_LINK
        assert state.get("ms_test:link") is None

        second = puller.fetch()  # resumes from pending, not from scratch
        assert second is not None and second.complete is True
        assert "skiptoken=SKIP1" in client.calls[1][0]
        assert state.get("ms_test:link") == DELTA_LINK
        assert state.get("ms_test:pending") is None

    def test_failure_returns_none_and_preserves_state(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        state.set("ms_test:link", DELTA_LINK)
        client = FakeGraphClient([None])  # HTTP error → client returns None
        puller = self._puller(client, state)
        assert puller.fetch() is None
        assert state.get("ms_test:link") == DELTA_LINK  # kept for retry

    def test_non_dict_response_treated_as_failure(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        client = FakeGraphClient([["not", "a", "dict"]])
        assert self._puller(client, state).fetch() is None

    def test_pending_takes_precedence_over_link(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        state.set("ms_test:link", DELTA_LINK)
        state.set("ms_test:pending", NEXT_LINK)
        client = FakeGraphClient([{"value": [], "@odata.deltaLink": DELTA_LINK}])
        self._puller(client, state).fetch()
        assert "skiptoken=SKIP1" in client.calls[0][0]

    def test_missing_terminal_token_treated_as_complete(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        client = FakeGraphClient([{"value": [{"id": "only"}]}])
        batch = self._puller(client, state).fetch()
        assert batch is not None and batch.complete is True
        assert state.get("ms_test:pending") is None

    def test_reset_clears_state(self, tmp_path) -> None:
        state = SyncStateStore(tmp_path / "s.json")
        state.set("ms_test:link", DELTA_LINK)
        state.set("ms_test:pending", NEXT_LINK)
        client = FakeGraphClient([])
        self._puller(client, state).reset()
        assert state.get("ms_test:link") is None
        assert state.get("ms_test:pending") is None


class TestToPath:
    def test_full_url_to_path(self) -> None:
        assert _to_path(DELTA_LINK) == "/me/events/delta?$deltatoken=TOK1"

    def test_relative_path_passthrough(self) -> None:
        assert _to_path("/me/events/delta?x=1") == "/me/events/delta?x=1"
