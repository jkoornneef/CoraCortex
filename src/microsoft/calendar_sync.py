"""
Outlook Calendar bidirectional sync via Microsoft Graph API.

Syncs events between the local :class:`CalendarStore` and Outlook Calendar.
Supports:

- **Pull** (Graph → Local): Fetch events, upsert into local store
- **Push** (Local → Graph): Create agent-generated events in Outlook,
  and delete events that were deleted locally (tombstones)
- **Conflict resolution**: Timestamp-based (Graph wins for human events,
  local wins for agent-created events)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import Any

from src.core.contracts import CalendarEvent, CalendarEventStatus
from src.stores.calendar_store import CalendarStore
from src.microsoft.client import MicrosoftGraphClient

logger = logging.getLogger(__name__)

# External source identifier for Outlook Calendar
EXTERNAL_SOURCE = "outlook"


def _http_status(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction from an HTTP client error."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _graph_event_to_calendar(event: dict) -> dict[str, Any]:
    """Convert a Graph API calendar event to CalendarStore kwargs."""
    start = event.get("start", {})
    end = event.get("end", {})

    all_day = event.get("isAllDay", False)
    start_time = start.get("dateTime", "")
    end_time = end.get("dateTime", "")

    # Capture the event's timezone from Graph API
    event_tz = start.get("timeZone", "UTC") or "UTC"
    # Map Windows timezone names to IANA
    _win_to_iana = {
        "UTC": "UTC",
        "Eastern Standard Time": "America/New_York",
        "Central Standard Time": "America/Chicago",
        "Mountain Standard Time": "America/Denver",
        "Pacific Standard Time": "America/Los_Angeles",
        "GMT Standard Time": "Europe/London",
        "W. Europe Standard Time": "Europe/Berlin",
        "Central European Standard Time": "Europe/Paris",
        "Russia Standard Time": "Europe/Moscow",
        "Tokyo Standard Time": "Asia/Tokyo",
        "China Standard Time": "Asia/Shanghai",
        "India Standard Time": "Asia/Kolkata",
        "Arabian Standard Time": "Asia/Dubai",
        "AUS Eastern Standard Time": "Australia/Sydney",
        "New Zealand Standard Time": "Pacific/Auckland",
    }
    event_tz = _win_to_iana.get(event_tz, event_tz)

    # Map Graph status
    is_cancelled = event.get("isCancelled", False)
    if is_cancelled:
        status = CalendarEventStatus.CANCELLED
    else:
        status = CalendarEventStatus.CONFIRMED

    recurrence = None
    recurrences = event.get("recurrence", {})
    pattern = recurrences.get("pattern", {})
    if pattern.get("type") and pattern["type"] != "none":
        # Build RRULE-like string from Graph pattern
        freq = pattern.get("type", "").upper()  # daily, weekly, monthly
        interval = pattern.get("interval", 1)
        recurrence = f"FREQ={freq};INTERVAL={interval}"
        if pattern.get("daysOfWeek"):
            days = ",".join(d.upper()[:2] for d in pattern["daysOfWeek"])
            recurrence += f";BYDAY={days}"

    return {
        "summary": event.get("subject", "(No title)"),
        "description": event.get("bodyPreview", ""),
        "location": event.get("location", {}).get("displayName", ""),
        "start_time": start_time,
        "end_time": end_time,
        "all_day": all_day,
        "recurrence": recurrence,
        "status": status,
        "calendar_id": event.get("calendar", {}).get("id", "default"),
        "timezone": event_tz,
    }


def _calendar_event_to_graph(event: CalendarEvent) -> dict[str, Any]:
    """Convert a local CalendarEvent to a Graph API event resource."""
    start: dict[str, str]
    end: dict[str, str]

    if event.all_day:
        start = {"dateTime": event.start_time[:10], "timeZone": "UTC"}
        end = {"dateTime": event.end_time[:10], "timeZone": "UTC"}
    else:
        start = {"dateTime": event.start_time, "timeZone": "UTC"}
        end = {"dateTime": event.end_time, "timeZone": "UTC"}

    body: dict[str, Any] = {
        "subject": event.summary,
        "start": start,
        "end": end,
        "isAllDay": event.all_day,
    }
    if event.description:
        body["body"] = {"contentType": "text", "content": event.description}
    if event.location:
        body["location"] = {"displayName": event.location}

    return body


class OutlookCalendarSync:
    """Bidirectional sync between local CalendarStore and Outlook Calendar.

    Parameters
    ----------
    client:
        Authenticated :class:`MicrosoftGraphClient`.
    store:
        Local :class:`CalendarStore` for persistence.
    calendar_id:
        Outlook Calendar *ID or display name*.  Defaults to ``"default"``
        (the user's primary calendar → the ``/me/events`` paths).
    """

    external_source = EXTERNAL_SOURCE

    def __init__(
        self,
        client: MicrosoftGraphClient,
        store: CalendarStore,
        calendar_id: str = "default",
        state: Any = None,
    ) -> None:
        self._graph = client
        self._store = store
        self.calendar_id = calendar_id
        # Name → ID resolution (lazy, cached): calendar_id may be a display
        # name as written in app.yaml, not just a calendar ID.
        self._resolved_calendar_id: str | None = None
        self._calendar_resolved = False
        # Optional SyncStateStore — persisted calendarView deltaLink for
        # Phase 1 catch-up (None = window-pull fallback, e.g. in tests).
        self._state = state

    def _calendar_id(self) -> str | None:
        """Effective Graph calendar ID, or ``None`` for the primary one.

        ``calendar_id`` may be a calendar *display name* (resolved once
        via ``/me/calendars``), a raw calendar ID, or ``"default"``/
        empty — the latter two keep the account's primary calendar and
        the plain ``/me/...`` paths.  A miss falls back to using the
        configured value as-is (same policy as Google's resolver).
        """
        ref = (self.calendar_id or "default").strip()
        if ref in ("", "default"):
            return None
        if self._calendar_resolved:
            return self._resolved_calendar_id or ref

        resolved: str | None = None
        try:
            wanted = ref.casefold()
            for cal in (self._graph.get("/me/calendars") or {}).get("value", []):
                name = str(cal.get("name") or cal.get("displayName") or "")
                if cal.get("id") and name.strip().casefold() == wanted:
                    resolved = cal["id"]
                    break
        except Exception as exc:
            logger.warning("Could not resolve Outlook calendar %r: %s", ref, exc)

        if resolved:
            if resolved != ref:
                logger.info("Outlook calendar %r -> %s", ref, resolved)
        else:
            logger.warning(
                "No Outlook calendar named %r — using the value as a calendar id",
                ref,
            )
        self._resolved_calendar_id = resolved
        self._calendar_resolved = True
        return resolved or ref

    def _events_path(self) -> str:
        """Graph path for this calendar's events collection."""
        calendar_id = self._calendar_id()
        return f"/me/calendars/{calendar_id}/events" if calendar_id else "/me/events"

    def _calendar_view_path(self) -> str:
        """Graph path for this calendar's calendarView collection."""
        calendar_id = self._calendar_id()
        if calendar_id:
            return f"/me/calendars/{calendar_id}/calendarView"
        return "/me/calendarView"

    # -- pull (Graph → Local) -----------------------------------------------

    def pull(
        self,
        time_min: str | None = None,
        time_max: str | None = None,
    ) -> dict[str, int]:
        """Fetch events from Outlook Calendar and upsert into local store.

        Phase 1 (catch-up / cheap polling) tiers:

        1. Stored ``calendarView/delta`` link → only events changed since
           the last cycle, including ``@removed`` deletions.
        2. No state / delta unavailable → the regular window pull below.

        Parameters
        ----------
        time_min:
            ISO datetime — only fetch events after this time.
        time_max:
            ISO datetime — only fetch events before this time.

        Returns
        -------
        Dict with counts: ``{"added": N, "updated": N, "deleted": N, "errors": N}``.
        """
        now = datetime.now(timezone.utc)
        if time_min is None:
            time_min = (now - timedelta(days=30)).isoformat()
        if time_max is None:
            time_max = (now + timedelta(days=365)).isoformat()

        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}

        try:
            events, removed_ids = self._fetch_events(time_min, time_max)

            # Apply deletions first so an item that is both changed and
            # removed in one round ends up removed.
            for graph_id in removed_ids:
                try:
                    existing = self._store.find_by_external_id(
                        graph_id, EXTERNAL_SOURCE
                    )
                    if existing:
                        # Upstream already knows — no tombstone needed.
                        self._store.delete(existing.event_id, tombstone=False)
                        stats["deleted"] += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to apply removal of Outlook event %s: %s",
                        graph_id, exc,
                    )
                    stats["errors"] += 1

            for graph_event in events:
                graph_id = graph_event.get("id")
                if not graph_id:
                    stats["errors"] += 1
                    continue

                try:
                    if graph_event.get("isCancelled"):
                        existing = self._store.find_by_external_id(
                            graph_id, EXTERNAL_SOURCE
                        )
                        if existing:
                            # Upstream already knows — no tombstone needed.
                            self._store.delete(existing.event_id, tombstone=False)
                            stats["deleted"] += 1
                        continue

                    fields = _graph_event_to_calendar(graph_event)
                    existing = self._store.find_by_external_id(
                        graph_id, EXTERNAL_SOURCE
                    )

                    if existing:
                        if self._store.is_dirty(existing.event_id):
                            # Local edit still waiting for its push — keep it.
                            continue
                        saved = self._store.update(existing.event_id, **fields)
                        if saved:
                            # Remote data — don't echo it straight back.
                            self._store.mark_pushed(saved.event_id, saved.updated_at)
                        stats["updated"] += 1
                    else:
                        self._store.create(
                            external_id=graph_id,
                            external_source=EXTERNAL_SOURCE,
                            **fields,
                        )
                        stats["added"] += 1

                except Exception as exc:
                    logger.warning(
                        "Failed to sync Outlook event %s: %s", graph_id, exc
                    )
                    stats["errors"] += 1

        except Exception as exc:
            logger.error("Outlook Calendar pull failed: %s", exc)
            stats["errors"] += 1

        logger.info(
            "Outlook Calendar pull: +%d ~%d -%d !%d",
            stats["added"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _fetch_events(
        self, time_min: str, time_max: str
    ) -> tuple[list[dict], list[str]]:
        """Tier 1: Graph calendarView delta.  Tier 2: window pull."""
        if self._state is not None:
            from src.microsoft.delta import GraphDeltaPuller

            batch = GraphDeltaPuller(
                self._graph,
                self._state,
                key="ms_calendar",
                initial_path=f"{self._calendar_view_path()}/delta",
                initial_params={
                    "startDateTime": time_min,
                    "endDateTime": time_max,
                },
                page_size=100,
                max_pages=5,
            ).fetch()
            if batch is not None:
                return batch.items, batch.removed

        params = {
            "$top": 100,
            "$orderby": "start/dateTime desc",
            "$select": "id,subject,bodyPreview,location,start,end,isAllDay,isCancelled,recurrence,calendar",
            "$filter": f"start/dateTime ge '{time_min}' and start/dateTime le '{time_max}'",
        }
        events = self._graph.get_all_pages(self._events_path(), params=params)
        return events, []

    # -- push (Local → Graph) -----------------------------------------------

    def push(self, events: list[CalendarEvent] | None = None) -> dict[str, int]:
        """Push local events to Outlook Calendar.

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
        deleted in the UI/skills are deleted in Outlook Calendar too.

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
                body = _calendar_event_to_graph(event)

                if event.external_id:
                    # Capture before the call: an edit made while the PATCH
                    # is in flight must keep the row dirty for next cycle.
                    pushed_at = event.updated_at
                    self._graph.patch(
                        f"{self._events_path()}/{event.external_id}",
                        json=body,
                    )
                    self._store.mark_pushed(event.event_id, pushed_at)
                    stats["updated"] += 1
                else:
                    result = self._graph.post(self._events_path(), json=body)
                    if result and "id" in result:
                        saved = self._store.update(
                            event.event_id,
                            external_id=result["id"],
                            external_source=EXTERNAL_SOURCE,
                        )
                        if saved:
                            self._store.mark_pushed(saved.event_id, saved.updated_at)
                        stats["created"] += 1
                    else:
                        stats["errors"] += 1

            except Exception as exc:
                logger.warning(
                    "Failed to push event %s to Outlook: %s",
                    event.event_id, exc,
                )
                stats["errors"] += 1

        logger.info(
            "Outlook Calendar push: +%d ^%d -%d !%d",
            stats["created"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _push_deletions(self, stats: dict[str, int]) -> None:
        """Delete locally-deleted events in Outlook Calendar (tombstone flush).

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
                self._graph.delete(
                    f"{self._events_path()}/{tomb['external_id']}",
                    strict=True,
                )
            except Exception as exc:
                if _http_status(exc) not in (404, 410):
                    logger.warning(
                        "Failed to delete event %s from Outlook: %s",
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
        """Run a full bidirectional sync."""
        pull_stats = self.pull(time_min=time_min, time_max=time_max)
        push_stats = self.push()

        return {
            "pull": pull_stats,
            "push": push_stats,
            "total_added": pull_stats.get("added", 0) + push_stats.get("created", 0),
            "total_updated": pull_stats.get("updated", 0) + push_stats.get("updated", 0),
            "total_deleted": pull_stats.get("deleted", 0) + push_stats.get("deleted", 0),
            "total_errors": pull_stats.get("errors", 0) + push_stats.get("errors", 0),
        }

    # -- utilities ----------------------------------------------------------

    def list_calendars(self) -> list[dict[str, str]]:
        """List available Outlook calendars."""
        result = self._graph.get("/me/calendars")
        if result is None:
            return []
        return [
            {"id": cal.get("id", ""), "name": cal.get("name", "")}
            for cal in result.get("value", [])
        ]

    def get_sync_state(self) -> dict[str, Any]:
        """Return current sync state for monitoring."""
        return {
            "calendar_id": self.calendar_id,
            "local_events": self._store.count(),
            "outlook_source_events": len(
                self._store.list_by_external_source(EXTERNAL_SOURCE)
            ),
        }
