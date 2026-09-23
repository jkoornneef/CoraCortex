"""Tests for the Gmail Pub/Sub watch service (Phase 2 push)."""

from __future__ import annotations

import base64
import json
from unittest.mock import MagicMock, patch

from src.google.gmail_watch import GmailWatchService, RENEW_MARGIN_MS
from src.stores.sync_state import SyncStateStore

from test_gmail_history_sync import FakeGmail, FakeHttpError


def _service(tmp_path, gmail, **kwargs) -> tuple[GmailWatchService, SyncStateStore]:
    state = SyncStateStore(tmp_path / "gmail_history.json")
    defaults = dict(
        state=state,
        project_id="my-proj",
        topic_name="cora-gmail-push",
        subscription_name="cora-gmail-push-sub",
        token_fn=lambda force_refresh=False: "tok-123",
        labels=["INBOX"],
        poll_interval=10.0,
        max_messages=25,
    )
    defaults.update(kwargs)
    return GmailWatchService(gmail, **defaults), state


class TestEnsureWatch:
    def test_registers_watch_and_seeds_history_cursor(self, tmp_path) -> None:
        gmail = FakeGmail(watch_resp={"expiration": "9999999999999", "historyId": "55"})
        service, state = _service(tmp_path, gmail)

        assert service.ensure_watch() is True
        assert gmail.watch_calls[0]["body"]["topicName"] == (
            "projects/my-proj/topics/cora-gmail-push"
        )
        assert gmail.watch_calls[0]["body"]["labelIds"] == ["INBOX"]
        assert state.get("watch_expiration") == "9999999999999"
        assert state.get("history_id") == "55"
        assert state.get("watch_topic") == "cora-gmail-push"

    def test_does_not_rewind_existing_cursor(self, tmp_path) -> None:
        gmail = FakeGmail(watch_resp={"expiration": "9999999999999", "historyId": "999"})
        service, state = _service(tmp_path, gmail)
        state.set("history_id", "100")  # behind the watch's current id

        service.ensure_watch()
        assert state.get("history_id") == "100"  # preserved

    def test_skips_renewal_when_far_from_expiry(self, tmp_path) -> None:
        now_ms = 1_000_000_000_000
        expiry = str(now_ms + RENEW_MARGIN_MS * 2)
        gmail = FakeGmail(watch_resp={"expiration": expiry, "historyId": "1"})
        service, _ = _service(tmp_path, gmail, clock=lambda: now_ms / 1000.0)
        service.ensure_watch()  # registers → records expiry
        gmail.watch_calls.clear()

        assert service.ensure_watch() is True
        assert gmail.watch_calls == []  # not renewed

    def test_renews_when_near_expiry(self, tmp_path) -> None:
        now_ms = 1_000_000_000_000
        gmail = FakeGmail(watch_resp={"expiration": str(now_ms + 1000), "historyId": "1"})
        service, _ = _service(tmp_path, gmail, clock=lambda: now_ms / 1000.0)
        service.ensure_watch()
        gmail.watch_calls.clear()

        assert service.ensure_watch() is True
        assert len(gmail.watch_calls) == 1  # renewed

    def test_registration_failure_returns_false(self, tmp_path) -> None:
        gmail = FakeGmail()
        gmail.history_pages = []  # unused
        service, state = _service(tmp_path, gmail)

        # Simulate watch() raising
        def boom(**kwargs):
            raise FakeHttpError(403)

        gmail.watch = boom
        assert service.ensure_watch() is False
        assert state.get("watch_expiration") is None


class TestCatchUp:
    def test_walks_history_and_invokes_callback(self, tmp_path) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [{"id": "10", "messages": [{"id": "m1"}, {"id": "m2"}]}],
            "historyId": "77",
        }])
        seen: list[list[str]] = []
        service, state = _service(tmp_path, gmail, on_new_messages=seen.append)
        state.set("history_id", "50")

        ids = service.catch_up()
        assert ids == ["m1", "m2"]
        assert seen == [["m1", "m2"]]
        assert state.get("history_id") == "77"

    def test_no_cursor_makes_no_api_calls(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail)
        assert service.catch_up() == []
        assert gmail.history_calls == []

    def test_expired_cursor_resets_for_full_sync(self, tmp_path) -> None:
        gmail = FakeGmail(history_exc=FakeHttpError(404))
        seen: list = []
        service, state = _service(tmp_path, gmail, on_new_messages=seen.append)
        state.set("history_id", "stale")

        assert service.catch_up() == []
        assert state.get("history_id") is None  # cleared → full sync recovers
        assert seen == []

    def test_callback_errors_do_not_propagate(self, tmp_path) -> None:
        gmail = FakeGmail(history_pages=[{
            "history": [{"id": "10", "messages": [{"id": "m1"}]}],
            "historyId": "77",
        }])

        def bad_callback(ids):
            raise RuntimeError("consumer exploded")

        service, state = _service(tmp_path, gmail, on_new_messages=bad_callback)
        state.set("history_id", "50")
        assert service.catch_up() == ["m1"]  # ids still returned
        assert state.get("history_id") == "77"


class TestPullOnce:
    def _response(self, messages: list[dict], status: int = 200) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status
        resp.json.return_value = {"receivedMessages": messages}
        resp.text = ""
        return resp

    def test_pulls_and_acknowledges(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail)
        payload = base64.b64encode(
            json.dumps({"emailAddress": "a@b.c", "historyId": "42"}).encode()
        ).decode()

        pull_resp = self._response([{"ackId": "ack-1", "message": {"data": payload}}])
        ack_resp = self._response({})

        with patch("src.google.gmail_watch.requests.post", side_effect=[pull_resp, ack_resp]) as post:
            count = service._pull_once()

        assert count == 1
        pull_call, ack_call = post.call_args_list
        assert pull_call.args[0].endswith(
            "/projects/my-proj/subscriptions/cora-gmail-push-sub:pull"
        )
        assert pull_call.kwargs["headers"]["Authorization"] == "Bearer tok-123"
        assert ack_call.args[0].endswith(":acknowledge")
        assert ack_call.kwargs["json"]["ackIds"] == ["ack-1"]

    def test_non_200_returns_zero(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail)
        with patch("src.google.gmail_watch.requests.post", return_value=self._response({}, status=500)):
            assert service._pull_once() == 0

    def test_missing_token_returns_zero_without_http(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail, token_fn=lambda force_refresh=False: None)
        with patch("src.google.gmail_watch.requests.post") as post:
            assert service._pull_once() == 0
            post.assert_not_called()


class TestRunOnceAndLifecycle:
    def test_run_once_ensures_watch_then_catches_up_when_due(self, tmp_path) -> None:
        gmail = FakeGmail(watch_resp={"expiration": "9999999999999", "historyId": "1"})
        service, state = _service(tmp_path, gmail, clock=lambda: 10_000.0)

        events: list[str] = []
        service.ensure_watch = lambda force=False: events.append("watch") or True
        service._pull_once = lambda: events.append("pull") or 1
        service.catch_up = lambda: events.append("catchup") or []

        assert service.run_once() == 1
        assert events == ["watch", "pull", "catchup"]  # notifications>0 → catch up

    def test_catch_up_not_due_without_notifications(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail)
        service.ensure_watch = lambda force=False: True
        service._pull_once = lambda: 0
        service.catch_up = lambda: (_ for _ in ()).throw(AssertionError("should not run"))
        service._last_catchup = 5_000.0  # recent (clock default is time.time ≫)
        # clock() - last_catchup >= 60 → due... force not-due with a huge stamp
        service._last_catchup = float("inf")
        service.run_once()

    def test_stop_without_start_is_safe(self, tmp_path) -> None:
        gmail = FakeGmail()
        service, _ = _service(tmp_path, gmail)
        service.stop()  # must not raise

    def test_start_stop_thread(self, tmp_path) -> None:
        gmail = FakeGmail(watch_resp={"expiration": "9999999999999", "historyId": "1"})
        service, _ = _service(tmp_path, gmail, poll_interval=0.01)
        service.ensure_watch = lambda force=False: True
        service._pull_once = lambda: 0
        service._last_catchup = float("inf")  # suppress history walks

        service.start()
        service.start()  # idempotent
        service.stop(timeout=5)
        assert service._thread is None
