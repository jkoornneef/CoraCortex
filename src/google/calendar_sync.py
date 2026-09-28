"""
Google Calendar bidirectional sync service.

Syncs events between the local :class:`CalendarStore` and Google Calendar
using the Calendar API v3.  Supports:

- **Pull** (Google → Local): Fetch events, upsert into local store
- **Push** (Local → Google): Create agent-generated events in Google,
  and delete events that were deleted locally (tombstones)
- **Conflict resolution**: Timestamp-based (Google wins for human events,
  local wins for agent-created events)

The sync service is designed to be scheduled periodically via
:class:`TaskScheduler` or called on-demand.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import Any

from googleapiclient.discovery import Resource

from src.core.contracts import CalendarEvent, CalendarEventStatus
from src.core.shutdown import is_shutdown_requested
from src.stores.calendar_store import CalendarStore

logger = logging.getLogger(__name__)

# External source identifier for Google Calendar
EXTERNAL_SOURCE = "google"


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


def _google_to_calendar_event(google_event: dict) -> dict[str, Any]:
    """Convert a Google Calendar event resource to CalendarStore kwargs.

    Google also returns explicit ``null`` for absent optional fields, so
    every lookup is guarded with ``or {}`` / ``or ""`` / ``or []``.
    """
    # Parse start/end times
    start = google_event.get("start") or {}
    end = google_event.get("end") or {}

    all_day = "date" in start
    if all_day:
        start_time = start.get("date", "")
        end_time = end.get("date", "")
    else:
        start_time = start.get("dateTime", "")
        end_time = end.get("dateTime", "")

    # Capture the event's timezone (Google provides this alongside dateTime)
    event_tz = start.get("timeZone", "UTC") or "UTC"

    # Map Google status to CalendarEventStatus
    status_map = {
        "confirmed": CalendarEventStatus.CONFIRMED,
        "tentative": CalendarEventStatus.TENTATIVE,
        "cancelled": CalendarEventStatus.CANCELLED,
    }
    status = status_map.get(
        google_event.get("status", "confirmed"),
        CalendarEventStatus.CONFIRMED,
    )

    # Extract RRULE from recurrence list
    recurrence = None
    recurrences = google_event.get("recurrence") or []
    for r in recurrences:
        if r.startswith("RRULE:"):
            recurrence = r[6:]  # strip "RRULE:" prefix
            break

    return {
        "summary": google_event.get("summary") or "(No title)",
        "description": google_event.get("description") or "",
        "location": google_event.get("location") or "",
        "start_time": start_time,
        "end_time": end_time,
        "all_day": all_day,
        "recurrence": recurrence,
        "status": status,
        "calendar_id": (google_event.get("organizer") or {}).get("email")
        or "primary",
        "timezone": event_tz,
    }


def _calendar_event_to_google(event: CalendarEvent) -> dict[str, Any]:
    """Convert a local CalendarEvent to a Google Calendar event resource."""
    start: dict[str, str]
    end: dict[str, str]

    if event.all_day:
        start = {"date": event.start_time[:10]}  # YYYY-MM-DD
        end = {"date": event.end_time[:10]}
    else:
        start = {"dateTime": event.start_time, "timeZone": "UTC"}
        end = {"dateTime": event.end_time, "timeZone": "UTC"}

    body: dict[str, Any] = {
        "summary": event.summary,
        "start": start,
        "end": end,
    }
    if event.description:
        body["description"] = event.description
    if event.location:
        body["location"] = event.location
    if event.recurrence:
        body["recurrence"] = [f"RRULE:{event.recurrence}"]

    return body


class GoogleCalendarSync:
    """Bidirectional sync between local CalendarStore and Google Calendar.

    Parameters
    ----------
    service:
        Authenticated Google Calendar API ``Resource``.
    store:
        Local :class:`CalendarStore` for persistence.
    calendar_id:
        Google Calendar ID, calendar address, *or display name* to sync
        with.  Defaults to ``"primary"``.
    """

    external_source = EXTERNAL_SOURCE

    def __init__(
        self,
        service: Resource,
        store: CalendarStore,
        calendar_id: str = "primary",
        state: Any = None,
    ) -> None:
        self._gcal = service
        self._store = store
        self.calendar_id = calendar_id
        # Name → ID resolution (lazy, cached): calendar_id may be a
        # display name as written in app.yaml, not just an address/ID.
        self._resolved_calendar_id: str | None = None
        self._calendar_resolved = False
        # Optional SyncStateStore — persists nextSyncToken across restarts
        # so a restart resumes incrementally instead of a full window pull.
        self._state = state
        stored_token = state.get("google_calendar:sync_token") if state is not None else None
        self._sync_token: str | None = stored_token or None

    def _calendar_id(self) -> str:
        """Effective Google Calendar ID for API calls.

        ``calendar_id`` may be a calendar *display name* (e.g.
        ``Holidays in Canada``), a calendar address/ID
        (``user@example.com``), or ``"primary"``.  Display names are
        looked up once via ``calendarList().list()`` and cached;
        ``"primary"`` is passed straight through.  A miss falls back to
        using the configured value as-is, so addresses/IDs keep working
        (same policy as the Drive ``folder_ids`` resolver).
        """
        ref = (self.calendar_id or "primary").strip()
        if ref == "primary":
            return ref
        if self._calendar_resolved:
            return self._resolved_calendar_id or ref

        resolved: str | None = None
        try:
            page_token: str | None = None
            for _ in range(5):  # page cap — covers 1000 calendars
                kwargs: dict[str, Any] = {"maxResults": 250}
                if page_token:
                    kwargs["pageToken"] = page_token
                result = self._gcal.calendarList().list(**kwargs).execute()
                for cal in result.get("items", []) or []:
                    summary = str(cal.get("summary", "")).strip().casefold()
                    if cal.get("id") and summary == ref.casefold():
                        resolved = cal["id"]
                        break
                token = result.get("nextPageToken")
                # isinstance guard: never follow a non-string page token
                if resolved or not isinstance(token, str) or not token:
                    break
                page_token = token
        except Exception as exc:
            logger.warning("Could not resolve Google calendar %r: %s", ref, exc)

        if resolved:
            if resolved != ref:
                logger.info("Google calendar %r -> %s", ref, resolved)
        else:
            logger.warning(
                "No Google calendar named %r — using the value as a calendar ID",
                ref,
            )
        self._resolved_calendar_id = resolved
        self._calendar_resolved = True
        return resolved or ref

    # -- pull (Google → Local) ---------------------------------------------

    def pull(self, time_min: str | None = None, time_max: str | None = None) -> dict[str, int]:
        """Fetch events from Google Calendar and upsert into local store.

        Parameters
        ----------
        time_min:
            ISO datetime — only fetch events after this time.  Defaults
            to now - 30 days.
        time_max:
            ISO datetime — only fetch events before this time.  Defaults
            to now + 365 days.

        Returns
        -------
        Dict with counts: ``{"added": N, "updated": N, "skipped": N, "errors": N}``.
        """
        now = datetime.now(timezone.utc)
        if time_min is None:
            time_min = (now - timedelta(days=30)).isoformat()
        if time_max is None:
            time_max = (now + timedelta(days=365)).isoformat()

        stats = {"added": 0, "updated": 0, "skipped": 0, "errors": 0}
        page_token = None

        try:
            while True:
                if is_shutdown_requested():
                    # Stop at the page boundary.  The sync token is only
                    # persisted after a clean full pass (below), so the
                    # old token stays valid and nothing is skipped.
                    logger.info("Google Calendar pull stopped — shutdown requested")
                    break
                kwargs: dict[str, Any] = {
                    "calendarId": self._calendar_id(),
                    "singleEvents": True,  # expand recurring events
                    "maxResults": 250,
                }
                if self._sync_token:
                    # Incremental round: the token encodes the original
                    # window — syncToken alone returns everything changed
                    # since it, so sliding timeMin/timeMax must not be sent.
                    kwargs["syncToken"] = self._sync_token
                else:
                    kwargs["timeMin"] = time_min
                    kwargs["timeMax"] = time_max
                if page_token:
                    kwargs["pageToken"] = page_token

                try:
                    result = self._gcal.events().list(**kwargs).execute()
                except Exception as exc:
                    status = None
                    if self._sync_token:
                        resp = getattr(exc, "resp", None)
                        try:
                            status = int(
                                getattr(exc, "status_code", None)
                                or getattr(resp, "status", None)
                                or 0
                            )
                        except (TypeError, ValueError):
                            status = None
                        if status in (400, 410):
                            # Expired/invalid sync token → drop it and do
                            # one full-window resync from the top.
                            logger.info(
                                "Google Calendar sync token expired — full resync"
                            )
                            self._sync_token = None
                            page_token = None
                            if self._state is not None:
                                self._state.delete("google_calendar:sync_token")
                            continue
                    raise

                for google_event in result.get("items", []):
                    google_id = google_event.get("id")
                    if not google_id:
                        stats["errors"] += 1
                        continue

                    # Skip cancelled events (delete from local)
                    if google_event.get("status") == "cancelled":
                        existing = self._store.find_by_external_id(
                            google_id, EXTERNAL_SOURCE
                        )
                        if existing:
                            # Upstream already knows — no tombstone needed.
                            self._store.delete(existing.event_id, tombstone=False)
                            stats["updated"] += 1
                        continue

                    try:
                        fields = _google_to_calendar_event(google_event)
                        existing = self._store.find_by_external_id(
                            google_id, EXTERNAL_SOURCE
                        )

                        if existing:
                            if self._store.is_dirty(existing.event_id):
                                # Local edit still waiting for its push — keep
                                # it; the next pull catches up afterwards.
                                continue
                            # Conflict resolution: Google wins for all events
                            # (it's the authoritative source for human-created events)
                            saved = self._store.update(existing.event_id, **fields)
                            if saved:
                                # Remote data — don't echo it straight back.
                                self._store.mark_pushed(saved.event_id, saved.updated_at)
                            stats["updated"] += 1
                        else:
                            self._store.create(
                                external_id=google_id,
                                external_source=EXTERNAL_SOURCE,
                                **fields,
                            )
                            stats["added"] += 1

                    except Exception as exc:
                        logger.warning(
                            "Failed to sync Google event %s: %s", google_id, exc
                        )
                        stats["errors"] += 1

                page_token = result.get("nextPageToken")
                if not page_token:
                    # Store sync token for next incremental sync — in
                    # memory AND on disk so restarts resume incrementally.
                    next_token = result.get("nextSyncToken")
                    self._sync_token = next_token or None
                    if next_token and self._state is not None:
                        self._state.set("google_calendar:sync_token", next_token)
                    break

        except Exception as exc:
            logger.error("Google Calendar pull failed: %s", exc)
            stats["errors"] += 1

        logger.info(
            "Google Calendar pull: +%d ~%d =%d !%d",
            stats["added"], stats["updated"], stats["skipped"], stats["errors"],
        )
        return stats

    # -- push (Local → Google) ---------------------------------------------

    def push(self, events: list[CalendarEvent] | None = None) -> dict[str, int]:
        """Push local events to Google Calendar.

        Parameters
        ----------
        events:
            Specific events to push.  If ``None``, pushes every local
            user-scoped event not yet owned by a provider
            (:meth:`CalendarStore.list_pending_push` — system events
            never leave SQLite).

        Notes
        -----
        Pending local deletions (tombstones recorded by
        :meth:`CalendarStore.delete`) are always flushed first, so events
        deleted in the UI/skills are deleted in Google Calendar as well.

        Returns
        -------
        Dict with counts: ``{"created": N, "updated": N, "deleted": N, "errors": N}``.
        """
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}

        self._push_deletions(stats)

        if events is None:
            # Local events no provider owns yet (scope=user only)
            events = self._store.list_pending_push()

        for event in events:
            try:
                body = _calendar_event_to_google(event)

                if event.external_id:
                    # Update existing Google event.  patch() — not update() —
                    # so a partial local row can't wipe fields we don't model
                    # (attendees, attachments, reminders).  Capture the row's
                    # updated_at first so an edit during the call stays dirty.
                    pushed_at = event.updated_at
                    self._gcal.events().patch(
                        calendarId=self._calendar_id(),
                        eventId=event.external_id,
                        body=body,
                    ).execute()
                    self._store.mark_pushed(event.event_id, pushed_at)
                    stats["updated"] += 1
                else:
                    # Create new Google event
                    result = (
                        self._gcal.events()
                        .insert(calendarId=self._calendar_id(), body=body)
                        .execute()
                    )
                    # Store Google's ID back into local store
                    saved = self._store.update(
                        event.event_id,
                        external_id=result.get("id"),
                        external_source=EXTERNAL_SOURCE,
                    )
                    if saved:
                        self._store.mark_pushed(saved.event_id, saved.updated_at)
                    stats["created"] += 1

            except Exception as exc:
                logger.warning(
                    "Failed to push event %s to Google: %s", event.event_id, exc
                )
                stats["errors"] += 1

        logger.info(
            "Google Calendar push: +%d ^%d -%d !%d",
            stats["created"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _push_deletions(self, stats: dict[str, int]) -> None:
        """Delete locally-deleted events in Google Calendar (tombstone flush).

        Failures keep the tombstone so the next sync cycle retries;
        a 404/410 means the event is already gone upstream.
        """
        for tomb in self._store.list_tombstones(EXTERNAL_SOURCE):
            # An event that reappeared locally (edited upstream after it was
            # deleted here) must not survive its own deletion.
            resurrected = self._store.find_by_external_id(
                tomb["external_id"], EXTERNAL_SOURCE
            )
            if resurrected:
                self._store.delete(resurrected.event_id, tombstone=False)

            try:
                self._gcal.events().delete(
                    calendarId=self._calendar_id(),
                    eventId=tomb["external_id"],
                ).execute()
            except Exception as exc:
                if _http_status(exc) not in (404, 410):
                    logger.warning(
                        "Failed to delete event %s from Google Calendar: %s",
                        tomb["event_id"],
                        exc,
                    )
                    stats["errors"] += 1
                    continue  # keep the tombstone, retry next cycle
            self._store.drop_tombstone(tomb["event_id"])
            stats["deleted"] += 1

    # -- bidirectional sync -------------------------------------------------

    def sync(
        self,
        time_min: str | None = None,
        time_max: str | None = None,
    ) -> dict[str, Any]:
        """Run a full bidirectional sync.

        1. Pull changes from Google → local
        2. Push new local events → Google

        Returns combined stats from both operations.
        """
        pull_stats = self.pull(time_min=time_min, time_max=time_max)
        push_stats = self.push()

        return {
            "pull": pull_stats,
            "push": push_stats,
            "total_added": pull_stats.get("added", 0) + push_stats.get("created", 0),
            "total_updated": pull_stats.get("updated", 0) + push_stats.get("updated", 0),
            "total_deleted": push_stats.get("deleted", 0),
            "total_errors": pull_stats.get("errors", 0) + push_stats.get("errors", 0),
        }

    # -- utilities ----------------------------------------------------------

    def list_calendars(self) -> list[dict[str, str]]:
        """List available Google Calendars for the authenticated user."""
        try:
            result = self._gcal.calendarList().list().execute()
            return [
                {
                    "id": cal.get("id", ""),
                    "summary": cal.get("summary", ""),
                    "primary": cal.get("primary", False),
                }
                for cal in result.get("items", [])
            ]
        except Exception as exc:
            logger.error("Failed to list Google calendars: %s", exc)
            return []

    def get_sync_state(self) -> dict[str, Any]:
        """Return current sync state for monitoring."""
        return {
            "calendar_id": self.calendar_id,
            "sync_token": self._sync_token is not None,
            "local_events": self._store.count(),
            "google_source_events": len(
                self._store.list_by_external_source(EXTERNAL_SOURCE)
            ),
        }
