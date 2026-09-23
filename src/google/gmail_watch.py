"""Gmail push watch via Cloud Pub/Sub (Phase 2 — IMAP IDLE equivalent).

Architecture (no public HTTPS endpoint required):

1. ``users.watch()`` registers the mailbox against a Cloud Pub/Sub
   **topic**; Google publishes ``{"historyId": ...}`` messages there.
2. This service **pulls** from a Pub/Sub *pull subscription* over HTTPS
   (outbound only — works behind NAT, no inbound/webhook, no TLS config),
   the local equivalent of IMAP ``IDLE``.
3. On notification (or periodically as a safety net) it walks Gmail
   history from the **stored** ``historyId`` — notifications may be
   coalesced or missed, so the stored id is authoritative — and hands the
   new message ids to ``on_new_messages``.

State (shared with ``GmailIngestionPlugin`` via the same file):

- ``history_id``           — mailbox cursor (see src/google/gmail_history.py)
- ``watch_expiration``     — epoch millis; watch renews before this
- ``watch_topic``          — topic the watch was registered against

Renewal: Gmail watches expire after ~7 days.  ``ensure_watch()`` renews
when expiry is within ``RENEW_MARGIN``.

Auth modes for the Pub/Sub pull:

- ``oauth``           — reuse the Google OAuth creds; requires the
  ``pubsub`` service (cloud-platform scope) in ``google_workspace.scopes``
  **and** re-authentication afterwards.
- ``service_account`` — a GCP service-account JSON key with
  ``roles/pubsub.subscriber`` on the subscription.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import Any, Callable, Iterable, Optional

import requests

from src.google.gmail_history import HistoryExpiredError, walk_history

logger = logging.getLogger(__name__)

PUBSUB_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
PUBSUB_BASE = "https://pubsub.googleapis.com/v1"

#: Renew the watch when it expires within this many milliseconds.
RENEW_MARGIN_MS = 24 * 60 * 60 * 1000  # 1 day
#: Catch up at least this often even without notifications (seconds).
CATCHUP_INTERVAL_S = 60


class GmailWatchService:
    """Long-lived watch + pull loop for Gmail push notifications."""

    def __init__(
        self,
        gmail_service: Any,
        *,
        state: Any,  # SyncStateStore (duck-typed to keep import light)
        project_id: str,
        topic_name: str,
        subscription_name: str,
        token_fn: Callable[[], Optional[str]] | None = None,
        service_account_path: str = "",
        labels: list[str] | None = None,
        poll_interval: float = 10.0,
        max_messages: int = 50,
        on_new_messages: Callable[[list[str]], None] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._gmail = gmail_service
        self._state = state
        self._project_id = project_id
        self._topic = topic_name
        self._subscription = subscription_name
        self._token_fn = token_fn
        self._service_account_path = service_account_path
        self._labels = list(labels or [])
        self._poll_interval = max(1.0, float(poll_interval))
        self._max_messages = max_messages
        self._on_new_messages = on_new_messages
        self._clock = clock
        self._sleep = sleep

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_catchup = 0.0
        self._warned_scope = False

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Start the background watch/pull loop (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="gmail-watch", daemon=True,
        )
        self._thread.start()
        logger.info(
            "Gmail watch started (topic=%s, subscription=%s, poll=%ss)",
            self._topic, self._subscription, self._poll_interval,
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background loop and wait for it to exit."""
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    # -- watch registration -------------------------------------------------

    def ensure_watch(self, force: bool = False) -> bool:
        """Register/renew the Gmail watch if missing or near expiry.

        Returns True when a valid watch is in place.
        """
        if not force:
            expiry = self._state.get("watch_expiration")
            if expiry:
                try:
                    remaining = int(expiry) - int(self._clock() * 1000)
                    if remaining > RENEW_MARGIN_MS:
                        return True
                except ValueError:
                    pass

        body: dict[str, Any] = {
            "topicName": f"projects/{self._project_id}/topics/{self._topic}",
        }
        if self._labels:
            body["labelIds"] = self._labels

        try:
            resp = self._gmail.users().watch(userId="me", body=body).execute()
        except Exception as exc:
            logger.error("Gmail watch registration failed: %s", exc)
            return False
        if not isinstance(resp, dict):
            logger.error("Gmail watch registration returned unexpected payload")
            return False

        if resp.get("expiration"):
            self._state.set("watch_expiration", resp["expiration"])
        self._state.set("watch_topic", self._topic)

        # Seed the history cursor only if absent — never rewind a cursor
        # that may be behind the current mailbox state.
        watch_hid = resp.get("historyId")
        if watch_hid and not self._state.get("history_id"):
            self._state.set("history_id", watch_hid)

        logger.info(
            "Gmail watch active until %s (historyId=%s)",
            resp.get("expiration", "?"), watch_hid or "-",
        )
        return True

    # -- Pub/Sub pull -------------------------------------------------------

    def _pull_once(self) -> int:
        """Pull up to ``max_messages`` notifications; return count received."""
        url = (
            f"{PUBSUB_BASE}/projects/{self._project_id}"
            f"/subscriptions/{self._subscription}:pull"
        )
        token = self._get_token()
        if not token:
            return 0

        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"returnImmediately": True, "maxMessages": 10},
            timeout=30,
        )
        if resp.status_code == 401:
            token = self._get_token(force_refresh=True)
            if token:
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"returnImmediately": True, "maxMessages": 10},
                    timeout=30,
                )
        if resp.status_code == 403 and not self._warned_scope:
            self._warned_scope = True
            logger.error(
                "Pub/Sub pull forbidden (403). For auth_mode=oauth add "
                "'pubsub' to google_workspace.scopes and re-authenticate; "
                "for service_account check roles/pubsub.subscriber. Body: %s",
                resp.text[:300],
            )
            return 0
        if resp.status_code != 200:
            logger.warning("Pub/Sub pull failed: HTTP %s %s", resp.status_code, resp.text[:300])
            return 0

        try:
            payload = resp.json()
        except ValueError:
            return 0

        received = payload.get("receivedMessages") or []
        ack_ids: list[str] = []
        for msg in received:
            ack_ids.append(msg.get("ackId", ""))
            # Payload is base64 JSON: {"emailAddress": ..., "historyId": ...}
            # (The historyId here is informational only — the stored cursor
            #  is what we sync from.)
            try:
                raw = base64.b64decode(msg.get("message", {}).get("data", ""))
                json.loads(raw) if raw else None
            except Exception:
                pass  # malformed payload → still ack; catch-up covers changes

        if ack_ids:
            self._acknowledge(ack_ids, token)
        return len(received)

    def _acknowledge(self, ack_ids: list[str], token: str) -> None:
        url = (
            f"{PUBSUB_BASE}/projects/{self._project_id}"
            f"/subscriptions/{self._subscription}:acknowledge"
        )
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"ackIds": ack_ids},
                timeout=30,
            )
            if resp.status_code != 200:
                logger.warning("Pub/Sub ack failed: HTTP %s", resp.status_code)
        except requests.RequestException as exc:
            logger.warning("Pub/Sub ack error: %s", exc)

    def _get_token(self, force_refresh: bool = False) -> Optional[str]:
        if self._service_account_path:
            try:
                from google.auth.transport.requests import Request
                from google.oauth2 import service_account

                creds = service_account.Credentials.from_service_account_file(
                    self._service_account_path, scopes=[PUBSUB_SCOPE],
                )
                creds.refresh(Request())
                return creds.token
            except Exception as exc:
                logger.error("Service account auth failed: %s", exc)
                return None

        if self._token_fn is not None:
            try:
                return self._token_fn(force_refresh=force_refresh)
            except TypeError:
                return self._token_fn()

        logger.error("No Pub/Sub credentials configured (oauth token_fn or service_account_path)")
        return None

    # -- catch-up -----------------------------------------------------------

    def catch_up(self) -> list[str]:
        """Walk history from the stored cursor; return new message ids.

        Advances ``history_id`` and invokes ``on_new_messages`` with the
        ids found.  Returns an empty list on no changes or when the
        cursor expired (the scheduled full sync will recover).
        """
        history_id = self._state.get("history_id")
        if not history_id:
            # No cursor yet — the scheduled ingestion full-sync seeds it.
            return []

        try:
            result = walk_history(
                self._gmail,
                start_history_id=history_id,
                labels=self._labels,
                max_messages=self._max_messages,
            )
        except HistoryExpiredError:
            logger.info("Gmail historyId expired — resetting for full sync")
            self._state.delete("history_id")
            return []
        except Exception as exc:
            logger.warning("Gmail watch catch-up failed: %s", exc)
            return []

        if result.new_history_id and (
            result.complete or result.new_history_id != history_id
        ):
            self._state.set("history_id", result.new_history_id)

        ids = [m["id"] for m in result.messages]
        self._last_catchup = self._clock()
        if ids and self._on_new_messages is not None:
            try:
                self._on_new_messages(ids)
            except Exception as exc:
                logger.error("on_new_messages callback failed: %s", exc)
        return ids

    # -- main loop ----------------------------------------------------------

    def run_once(self) -> int:
        """One iteration: ensure watch → pull → (maybe) catch up."""
        self.ensure_watch()
        notifications = self._pull_once()
        due = (
            notifications > 0
            or (self._clock() - self._last_catchup) >= CATCHUP_INTERVAL_S
        )
        if due:
            self.catch_up()
        return notifications

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as exc:  # never let the loop die
                logger.error("Gmail watch loop error: %s", exc)
            self._stop.wait(self._poll_interval)
