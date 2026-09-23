"""Tests for the shared SyncStateStore (Phase 1 sync tokens)."""

from __future__ import annotations

import json

from src.stores.sync_state import SyncStateStore


class TestSyncStateStore:
    def test_get_missing_key_returns_none(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "state.json")
        assert store.get("nope") is None

    def test_set_get_roundtrip(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "state.json")
        store.set("ms_mail:link", "https://graph.microsoft.com/v1.0/x?$deltatoken=abc")
        assert store.get("ms_mail:link") == "https://graph.microsoft.com/v1.0/x?$deltatoken=abc"

    def test_values_coerced_to_str(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "state.json")
        store.set("watch_expiration", 1769999999999)
        assert store.get("watch_expiration") == "1769999999999"
        raw = json.loads((tmp_path / "state.json").read_text())
        assert raw["watch_expiration"] == "1769999999999"

    def test_persists_across_instances(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        SyncStateStore(path).set("google_calendar:sync_token", "ST1")
        # Fresh instance (restart) sees the token.
        assert SyncStateStore(path).get("google_calendar:sync_token") == "ST1"

    def test_shares_file_between_instances(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        a = SyncStateStore(path)
        b = SyncStateStore(path)
        a.set("k1", "v1")
        b.set("k2", "v2")  # re-reads from disk — must not clobber k1
        assert a.get("k1") == "v1"
        assert b.get("k2") == "v2"

    def test_delete(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "state.json")
        store.set("k", "v")
        store.delete("k")
        assert store.get("k") is None
        store.delete("never-existed")  # no-op, must not raise

    def test_corrupt_file_recovers(self, tmp_path) -> None:
        path = tmp_path / "state.json"
        path.write_text("{not valid json", encoding="utf-8")
        store = SyncStateStore(path)
        assert store.get("anything") is None
        store.set("fresh", "ok")
        assert store.get("fresh") == "ok"

    def test_as_dict_snapshot(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "state.json")
        store.set("a", "1")
        store.set("b", "2")
        assert store.as_dict() == {"a": "1", "b": "2"}

    def test_creates_parent_directory(self, tmp_path) -> None:
        store = SyncStateStore(tmp_path / "nested" / "deeper" / "state.json")
        store.set("k", "v")
        assert store.get("k") == "v"
