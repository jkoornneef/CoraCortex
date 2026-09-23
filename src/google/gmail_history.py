"""Gmail historyId-based incremental change detection (Phase 1 catch-up).

Shared by :class:`GmailIngestionPlugin` (discovery) and
:class:`GmailWatchService` (push catch-up) so both walk history the same
way — the Gmail analogue of the IMAP ``UID > last_uid`` tier.

Semantics (per the Gmail API reference for ``users.history.list``):

- A supplied ``startHistoryId`` that is invalid/expired typically returns
  **HTTP 404** → the caller must perform a full sync (raise
  :class:`HistoryExpiredError`, clear the stored id, fall back).
- When there are no further pages (``nextPageToken`` absent), the
  response's ``historyId`` is the mailbox's current state and should be
  stored for the next round.
- When we stop early (message cap), store the id of the **last history
  record fully processed** — records after it are returned again next
  call, so nothing is skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Google recommends ≤500 history records per page (API maximum).
_HISTORY_PAGE_SIZE = 500


class HistoryExpiredError(Exception):
    """Stored historyId is invalid/expired — caller must full-sync."""


@dataclass
class HistoryResult:
    """Outcome of one history walk."""

    messages: list[dict] = field(default_factory=list)  # {"id": ..., "labelIds": [...]}
    new_history_id: Optional[str] = None  # id to persist (None = unchanged)
    complete: bool = False  # walked to the mailbox's current state


def _http_status(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction from a googleapiclient HttpError."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def walk_history(
    gmail: Any,
    *,
    start_history_id: str,
    labels: list[str] | None = None,
    max_messages: int = 100,
    max_pages: int = 10,
) -> HistoryResult:
    """Collect messages added since ``start_history_id``.

    Parameters
    ----------
    gmail:
        Authenticated Gmail API ``Resource``.
    start_history_id:
        Stored historyId — only records *after* this id are returned.
    labels:
        Configured label filter.  When exactly one label is configured it
        is applied server-side (``labelId`` param); with multiple labels
        the request is unfiltered and results may be a superset (history
        message refs often omit ``labelIds``, so client-side filtering
        would be unreliable).  Ingestion dedup makes supersets harmless.
    max_messages:
        Stop after this many messages have been collected (completing the
        current record first) so a cycle stays within the caller's
        ``max_results`` throttle.

    Raises
    ------
    HistoryExpiredError
        On HTTP 404 — the stored historyId is too old; full-sync instead.
    """
    out: list[dict] = []
    seen: set[str] = set()
    page_token: Optional[str] = None
    last_record_id: Optional[str] = None
    labels = [lbl for lbl in (labels or []) if lbl]

    for _ in range(max_pages):
        kwargs: dict[str, Any] = {
            "userId": "me",
            "startHistoryId": str(start_history_id),
            "maxResults": _HISTORY_PAGE_SIZE,
            "historyTypes": ["messageAdded"],
        }
        if page_token:
            kwargs["pageToken"] = page_token
        if len(labels) == 1:
            kwargs["labelId"] = labels[0]

        try:
            page = gmail.users().history().list(**kwargs).execute()
        except Exception as exc:
            if _http_status(exc) == 404:
                raise HistoryExpiredError(
                    f"startHistoryId {start_history_id} is invalid or expired"
                ) from exc
            raise
        if not isinstance(page, dict):
            raise HistoryExpiredError("unexpected history.list response")

        records = page.get("history", []) or []
        capped = False
        for record in records:
            record_id = record.get("id")
            # messages[] duplicates the change-type lists; union + dedupe.
            candidates = list(record.get("messages", []) or []) + [
                m.get("message", {}) for m in record.get("messagesAdded", []) or []
            ]
            refs: list[dict] = []
            local_seen: set[str] = set()
            for source in candidates:
                msg_id = source.get("id") if isinstance(source, dict) else None
                if msg_id and msg_id not in local_seen:
                    local_seen.add(msg_id)
                    refs.append(source)

            for ref in refs:
                msg_id = str(ref["id"])
                if msg_id not in seen:
                    seen.add(msg_id)
                    out.append({"id": msg_id, "labelIds": ref.get("labelIds", [])})

            if record_id:
                last_record_id = str(record_id)

            if len(out) >= max_messages:
                capped = True
                break

        page_token = page.get("nextPageToken")
        if capped:
            # Stop here; records after last_record_id are re-served next call.
            # (Always incomplete: more records may remain on this very page.)
            return HistoryResult(messages=out, new_history_id=last_record_id, complete=False)

        if not page_token:
            new_hid = page.get("historyId")
            return HistoryResult(
                messages=out,
                new_history_id=str(new_hid) if new_hid else last_record_id,
                complete=True,
            )

    # Page budget exhausted mid-round: resume from the last processed record.
    return HistoryResult(messages=out, new_history_id=last_record_id, complete=False)
