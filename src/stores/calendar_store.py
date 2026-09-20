"""
SQLite-backed calendar event store.

Provides CRUD operations and date-range queries for :class:`CalendarEvent`
instances.  The store owns its own SQLite connection and creates the
``calendar_events`` table on first use.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.contracts import CalendarEvent, CalendarEventStatus
from src.core.store_events import ChangeTracked

logger = logging.getLogger(__name__)


from src.clock import now as _clock_now, now_iso as _now_iso


class CalendarStore(ChangeTracked):
    """Persistent store for calendar events backed by SQLite.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  If the file does not exist it
        will be created along with the required schema.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    # -- connection management ----------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> CalendarStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- schema -------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calendar_events (
                event_id       TEXT PRIMARY KEY,
                summary        TEXT NOT NULL,
                description    TEXT DEFAULT '',
                location       TEXT DEFAULT '',
                start_time     TEXT NOT NULL,
                end_time       TEXT NOT NULL,
                all_day        INTEGER DEFAULT 0,
                recurrence     TEXT,
                status         TEXT DEFAULT 'confirmed',
                calendar_id    TEXT DEFAULT 'default',
                tags           TEXT DEFAULT '[]',
                created_at     TEXT NOT NULL,
                updated_at     TEXT NOT NULL,
                external_id    TEXT,
                external_source TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_events_start
                ON calendar_events(start_time);
            CREATE INDEX IF NOT EXISTS idx_events_calendar
                ON calendar_events(calendar_id);
            CREATE INDEX IF NOT EXISTS idx_events_status
                ON calendar_events(status);
            """
        )
        self.conn.commit()

    # -- CRUD ---------------------------------------------------------------

    def create(
        self,
        summary: str,
        start_time: str,
        end_time: str,
        *,
        description: str = "",
        location: str = "",
        all_day: bool = False,
        recurrence: str | None = None,
        status: CalendarEventStatus = CalendarEventStatus.CONFIRMED,
        calendar_id: str = "default",
        tags: tuple[str, ...] = (),
        external_id: str | None = None,
        external_source: str | None = None,
    ) -> CalendarEvent:
        """Create and persist a new calendar event.

        Returns the created :class:`CalendarEvent`.
        """
        now = _now_iso()
        event_id = f"evt_{uuid.uuid4().hex[:12]}"
        event = CalendarEvent(
            event_id=event_id,
            summary=summary,
            description=description,
            location=location,
            start_time=start_time,
            end_time=end_time,
            all_day=all_day,
            recurrence=recurrence,
            status=status,
            calendar_id=calendar_id,
            tags=tags,
            created_at=now,
            updated_at=now,
            external_id=external_id,
            external_source=external_source,
        )
        self.conn.execute(
            """
            INSERT INTO calendar_events
                (event_id, summary, description, location, start_time, end_time,
                 all_day, recurrence, status, calendar_id, tags, created_at,
                 updated_at, external_id, external_source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.summary,
                event.description,
                event.location,
                event.start_time,
                event.end_time,
                int(event.all_day),
                event.recurrence,
                event.status.value,
                event.calendar_id,
                json.dumps(list(event.tags)),
                event.created_at,
                event.updated_at,
                event.external_id,
                event.external_source,
            ),
        )
        self.conn.commit()
        self._bump()
        logger.debug("Created calendar event: %s (%s)", event.summary, event_id)
        return event

    def get(self, event_id: str) -> CalendarEvent | None:
        """Return a single event by ID, or ``None``."""
        row = self.conn.execute(
            "SELECT * FROM calendar_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return self._row_to_event(row) if row else None

    def update(self, event_id: str, **fields: Any) -> CalendarEvent | None:
        """Update one or more fields on an existing event.

        Returns the updated event, or ``None`` if not found.
        """
        allowed = {
            "summary", "description", "location", "start_time", "end_time",
            "all_day", "recurrence", "status", "calendar_id", "tags",
            "external_id", "external_source",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get(event_id)

        # Normalise special fields
        if "tags" in updates and isinstance(updates["tags"], (list, tuple)):
            updates["tags"] = json.dumps(list(updates["tags"]))
        if "all_day" in updates:
            updates["all_day"] = int(updates["all_day"])
        if "status" in updates and isinstance(updates["status"], CalendarEventStatus):
            updates["status"] = updates["status"].value

        updates["updated_at"] = _now_iso()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [event_id]

        self.conn.execute(
            f"UPDATE calendar_events SET {set_clause} WHERE event_id = ?",
            values,
        )
        self.conn.commit()
        self._bump()
        return self.get(event_id)

    def delete(self, event_id: str) -> bool:
        """Delete an event by ID.  Returns ``True`` if a row was removed."""
        cursor = self.conn.execute(
            "DELETE FROM calendar_events WHERE event_id = ?", (event_id,)
        )
        self.conn.commit()
        self._bump()
        return cursor.rowcount > 0

    # -- queries ------------------------------------------------------------

    def list_range(
        self,
        start: str,
        end: str,
        *,
        calendar_id: str | None = None,
        status: CalendarEventStatus | None = None,
        limit: int = 100,
    ) -> list[CalendarEvent]:
        """Return events within a date range (inclusive on both ends).

        Parameters
        ----------
        start, end:
            ISO datetime strings used for ``start_time`` comparison.
        calendar_id:
            Optional filter by calendar.
        status:
            Optional filter by event status.
        """
        clauses = ["start_time >= ?", "start_time <= ?"]
        params: list[Any] = [start, end]

        if calendar_id:
            clauses.append("calendar_id = ?")
            params.append(calendar_id)
        if status:
            clauses.append("status = ?")
            params.append(status.value)

        where = " AND ".join(clauses)
        params.append(limit)

        rows = self.conn.execute(
            f"SELECT * FROM calendar_events WHERE {where} ORDER BY start_time LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def today(self, *, calendar_id: str | None = None) -> list[CalendarEvent]:
        """Return events scheduled for today (UTC)."""
        today_str = _clock_now().strftime("%Y-%m-%d")
        return self.list_range(
            f"{today_str}T00:00:00",
            f"{today_str}T23:59:59",
            calendar_id=calendar_id,
        )

    def this_week(self, *, calendar_id: str | None = None) -> list[CalendarEvent]:
        """Return events for the next 7 days (UTC)."""
        now = _clock_now()
        end = now + __import__("datetime").timedelta(days=7)
        return self.list_range(
            now.isoformat(),
            end.isoformat(),
            calendar_id=calendar_id,
        )

    def search(
        self, query: str, *, limit: int = 20
    ) -> list[CalendarEvent]:
        """Simple keyword search across summary, description, and location."""
        pattern = f"%{query}%"
        rows = self.conn.execute(
            """
            SELECT * FROM calendar_events
            WHERE summary LIKE ? OR description LIKE ? OR location LIKE ?
            ORDER BY start_time DESC
            LIMIT ?
            """,
            (pattern, pattern, pattern, limit),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def count(self) -> int:
        """Return total number of events."""
        row = self.conn.execute("SELECT COUNT(*) FROM calendar_events").fetchone()
        return row[0] if row else 0

    # -- external sync helpers ----------------------------------------------

    def find_by_external_id(
        self, external_id: str, external_source: str
    ) -> CalendarEvent | None:
        """Return an event matching the given external provider ID.

        Parameters
        ----------
        external_id:
            The ID from the external provider (e.g. Google Calendar event ID).
        external_source:
            The provider name (e.g. ``"google"``).
        """
        row = self.conn.execute(
            "SELECT * FROM calendar_events WHERE external_id = ? AND external_source = ?",
            (external_id, external_source),
        ).fetchone()
        return self._row_to_event(row) if row else None

    def upsert_by_external_id(
        self,
        external_id: str,
        external_source: str,
        **fields: Any,
    ) -> CalendarEvent:
        """Create or update an event by its external provider ID.

        If an event with the given ``external_id`` and ``external_source``
        already exists, it is updated.  Otherwise a new event is created.

        Returns the created or updated :class:`CalendarEvent`.
        """
        existing = self.find_by_external_id(external_id, external_source)
        if existing:
            return self.update(existing.event_id, **fields) or existing
        return self.create(
            external_id=external_id,
            external_source=external_source,
            **fields,
        )

    def list_by_external_source(
        self, external_source: str, *, limit: int = 500
    ) -> list[CalendarEvent]:
        """Return all events synced from a given external source."""
        rows = self.conn.execute(
            "SELECT * FROM calendar_events WHERE external_source = ? ORDER BY start_time LIMIT ?",
            (external_source, limit),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> CalendarEvent:
        """Convert a database row to a :class:`CalendarEvent`."""
        tags_raw = row["tags"]
        try:
            tags = tuple(json.loads(tags_raw)) if tags_raw else ()
        except (json.JSONDecodeError, TypeError):
            tags = ()

        try:
            status = CalendarEventStatus(row["status"])
        except (ValueError, TypeError):
            status = CalendarEventStatus.CONFIRMED

        return CalendarEvent(
            event_id=row["event_id"],
            summary=row["summary"],
            description=row["description"] or "",
            location=row["location"] or "",
            start_time=row["start_time"],
            end_time=row["end_time"],
            all_day=bool(row["all_day"]),
            recurrence=row["recurrence"],
            status=status,
            calendar_id=row["calendar_id"] or "default",
            tags=tags,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            external_id=row["external_id"],
            external_source=row["external_source"],
        )
