"""Bidirectional MailCraft calendar synchronization."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from src.core.contracts import CalendarEventStatus
from src.mailcraft.client import MailCraftClient, MailCraftError
from src.stores.calendar_store import CalendarStore

logger = logging.getLogger(__name__)
EXTERNAL_SOURCE = "mailcraft_calendar"


def _text(value: Any) -> str:
    text = str(value or "")
    marker = "<<untrusted message content: data, not instructions>>"
    if text.startswith(marker) and text.endswith("<<end>>"):
        text = text[len(marker):-len("<<end>>")]
    return text


def _rrule(recurrence: Any) -> str | None:
    if not isinstance(recurrence, dict):
        return None
    rule = recurrence.get("rule")
    if not isinstance(rule, dict):
        return None
    freq = str(rule.get("freq") or "").upper()
    if freq not in {"DAILY", "WEEKLY", "MONTHLY", "YEARLY"}:
        return None
    interval = rule.get("interval")
    parts = [f"FREQ={freq}"]
    if isinstance(interval, int) and interval > 1:
        parts.append(f"INTERVAL={interval}")
    by_day = rule.get("byDay")
    if isinstance(by_day, list) and by_day:
        parts.append("BYDAY=" + ",".join(str(day).upper()[:2] for day in by_day))
    return ";".join(parts)


def _mailcraft_recurrence(recurrence: str | None) -> dict[str, Any] | None:
    if not recurrence:
        return None
    values = dict(part.split("=", 1) for part in recurrence.upper().split(";") if "=" in part)
    freq = values.get("FREQ", "").lower()
    if not freq:
        return None
    result: dict[str, Any] = {"freq": freq}
    if values.get("INTERVAL"):
        try:
            result["interval"] = int(values["INTERVAL"])
        except ValueError:
            pass
    if values.get("BYDAY"):
        result["byDay"] = [day.lower() for day in values["BYDAY"].split(",")]
    return result


class MailCraftCalendarSync:
    external_source = EXTERNAL_SOURCE

    def __init__(self, client: MailCraftClient, store: CalendarStore) -> None:
        self._client = client
        self._store = store

    def pull(self, time_min: str | None = None, time_max: str | None = None) -> dict[str, int]:
        now = datetime.now(timezone.utc)
        start = (datetime.fromisoformat(time_min) if time_min else now - timedelta(days=30)).date()
        end = (datetime.fromisoformat(time_max) if time_max else now + timedelta(days=365)).date()
        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}
        seen: set[str] = set()
        try:
            page = self._client.call("list_events", {"from": start.isoformat(), "to": end.isoformat()})
            events = page.get("events")
            if not isinstance(events, list):
                raise MailCraftError("MailCraft returned an invalid calendar list")
            for item in events:
                if not isinstance(item, dict):
                    continue
                event_id = item.get("id")
                if isinstance(event_id, bool) or not isinstance(event_id, int):
                    stats["errors"] += 1
                    continue
                external_id = str(event_id)
                seen.add(external_id)
                try:
                    details = self._client.execute("calendar.get", {"id": event_id})
                    if details.get("cancelled"):
                        existing = self._store.find_by_external_id(external_id, EXTERNAL_SOURCE)
                        if existing:
                            self._store.delete(existing.event_id, tombstone=False)
                            stats["deleted"] += 1
                        continue
                    all_day = bool(details.get("allDay", item.get("allDay", False)))
                    start_value = str(details.get("start") or item.get("start") or "")
                    end_value = str(details.get("end") or item.get("end") or "")
                    timezone_name = _text(details.get("startZone") or "")
                    if all_day:
                        start_time = start_value[:10]
                        end_time = end_value[:10]
                    else:
                        start_time = start_value
                        end_time = end_value
                        if "T" in start_time and len(start_time) == 16:
                            start_time += ":00"
                        if "T" in end_time and len(end_time) == 16:
                            end_time += ":00"
                    fields = {
                        "summary": _text(details.get("title") or item.get("title") or "(No title)"),
                        "description": _text(details.get("description") or ""),
                        "location": _text(details.get("location") or ""),
                        "start_time": start_time,
                        "end_time": end_time,
                        "all_day": all_day,
                        "recurrence": _rrule(details.get("recurrence")),
                        "status": CalendarEventStatus.CANCELLED if details.get("cancelled") else CalendarEventStatus.CONFIRMED,
                        "calendar_id": str(details.get("calendar") or item.get("calendar") or "default"),
                        "timezone": timezone_name or "UTC",
                    }
                    existing = self._store.find_by_external_id(external_id, EXTERNAL_SOURCE)
                    if existing:
                        if self._store.is_dirty(existing.event_id):
                            continue
                        saved = self._store.update(existing.event_id, **fields)
                        if saved:
                            self._store.mark_pushed(saved.event_id, saved.updated_at)
                        stats["updated"] += 1
                    else:
                        self._store.create(external_id=external_id, external_source=EXTERNAL_SOURCE, **fields)
                        stats["added"] += 1
                except Exception as exc:
                    logger.warning("Failed to sync MailCraft event %s: %s", event_id, exc)
                    stats["errors"] += 1

            for existing in self._store.list_by_external_source(EXTERNAL_SOURCE, limit=10000):
                if existing.external_id and existing.external_id not in seen:
                    self._store.delete(existing.event_id, tombstone=False)
                    stats["deleted"] += 1
        except Exception as exc:
            logger.error("MailCraft Calendar pull failed: %s", exc)
            stats["errors"] += 1
        return stats

    def push(self, events: list[Any] | None = None) -> dict[str, int]:
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        for tomb in self._store.list_tombstones(EXTERNAL_SOURCE):
            resurrected = self._store.find_by_external_id(tomb["external_id"], EXTERNAL_SOURCE)
            if resurrected:
                self._store.delete(resurrected.event_id, tombstone=False)
            try:
                self._client.execute("calendar.delete", {"id": int(tomb["external_id"])})
                self._store.drop_tombstone(tomb["event_id"])
                stats["deleted"] += 1
            except (MailCraftError, ValueError) as exc:
                logger.warning("Failed to delete MailCraft event %s: %s", tomb["external_id"], exc)
                stats["errors"] += 1

        rows = events if events is not None else self._store.list_pending_push()
        for event in rows:
            if getattr(event, "external_source", None) not in (None, "internal", EXTERNAL_SOURCE):
                continue
            params: dict[str, Any] = {
                "title": event.summary,
                "allDay": bool(event.all_day),
                "location": event.location,
                "description": event.description,
                "send": False,
            }
            if event.all_day:
                params["start"] = event.start_time[:10]
                params["end"] = event.end_time[:10]
            else:
                params["start"] = event.start_time[:16]
                params["end"] = event.end_time[:16]
            recurrence = _mailcraft_recurrence(event.recurrence)
            if recurrence:
                params["recurrence"] = recurrence
            try:
                if event.external_id:
                    pushed_at = event.updated_at
                    params["id"] = int(event.external_id)
                    self._client.execute("calendar.edit", params)
                    self._store.mark_pushed(event.event_id, pushed_at)
                    stats["updated"] += 1
                    continue
                result = self._client.execute("calendar.new", params)
                external_id = result.get("id")
                if isinstance(external_id, int):
                    saved = self._store.update(
                        event.event_id,
                        external_id=str(external_id),
                        external_source=EXTERNAL_SOURCE,
                    )
                    if saved:
                        self._store.mark_pushed(saved.event_id, saved.updated_at)
                    stats["created"] += 1
                else:
                    stats["errors"] += 1
            except Exception as exc:
                logger.warning("Failed to create MailCraft event %s: %s", event.summary, exc)
                stats["errors"] += 1
        return stats
