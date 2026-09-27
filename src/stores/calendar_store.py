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

# ---------------------------------------------------------------------------
# Timezone helpers
# ---------------------------------------------------------------------------

def _resolve_tz(tz_name: str) -> Any:
    """Resolve an IANA timezone name to a ``zoneinfo.ZoneInfo`` object.

    Falls back to UTC for unknown names.
    """
    if not tz_name or tz_name == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(tz_name)
    except (ImportError, KeyError):
        return timezone.utc


def _to_utc_iso(dt_str: str, tz: str = "UTC") -> str:
    """Normalize any ISO datetime string to UTC with ``+00:00`` suffix.

    Parameters
    ----------
    dt_str:
        An ISO datetime string (e.g. ``"2026-09-20T14:30:00"``).
    tz:
        IANA timezone name for *naive* inputs (e.g. ``"America/Los_Angeles"``).
        Ignored when ``dt_str`` already has timezone info.

    Handles:
    - Naive strings + tz → localised to ``tz``, then converted to UTC.
    - Naive strings + UTC → appended with ``+00:00`` (legacy behaviour).
    - Timezone-aware strings → converted to UTC regardless of ``tz`` param.
    - All-day dates (no ``T``) → returned unchanged.
    """
    if not dt_str or "T" not in dt_str:
        return dt_str
    try:
        dt = datetime.fromisoformat(dt_str)
    except (ValueError, TypeError):
        return dt_str
    if dt.tzinfo is None:
        # Naive — localise to the provided timezone, then convert to UTC
        local_tz = _resolve_tz(tz)
        dt = dt.replace(tzinfo=local_tz).astimezone(timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def utc_to_tz(utc_iso: str, target_tz: str = "UTC") -> str:
    """Convert a UTC ISO datetime string to the target timezone.

    Returns a ``"%Y-%m-%d %H:%M:%S"`` formatted string in the target tz.
    If ``target_tz`` is ``"UTC"`` or the input is a date-only string,
    returns the input unchanged.
    """
    if not utc_iso or "T" not in utc_iso or target_tz == "UTC":
        return utc_iso
    try:
        dt = datetime.fromisoformat(utc_iso)
    except (ValueError, TypeError):
        return utc_iso
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_tz = _resolve_tz(target_tz)
    dt_local = dt.astimezone(local_tz)
    return dt_local.strftime("%Y-%m-%d %H:%M:%S")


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
                external_source TEXT,
                timezone       TEXT DEFAULT 'UTC',
                scope          TEXT NOT NULL DEFAULT 'user',
                action         TEXT,
                fired_at       TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_events_start
                ON calendar_events(start_time);
            CREATE INDEX IF NOT EXISTS idx_events_calendar
                ON calendar_events(calendar_id);
            CREATE INDEX IF NOT EXISTS idx_events_status
                ON calendar_events(status);

            -- Pending provider deletions: written when an event that lives
            -- in an external calendar (Google, Outlook, ...) is deleted
            -- locally, so the sync services can delete it upstream too.
            CREATE TABLE IF NOT EXISTS calendar_tombstones (
                event_id        TEXT PRIMARY KEY,
                external_id     TEXT NOT NULL,
                external_source TEXT NOT NULL,
                deleted_at      TEXT NOT NULL
            );
            """
        )
        self.conn.commit()
        # Migrate existing databases: add timezone column if missing
        try:
            self.conn.execute(
                "ALTER TABLE calendar_events ADD COLUMN timezone TEXT DEFAULT 'UTC'"
            )
            self.conn.commit()
        except sqlite3.OperationalError:
            pass  # column already exists
        # Migrate databases created before scope/action/fired_at existed
        for ddl in (
            "ALTER TABLE calendar_events ADD COLUMN scope TEXT NOT NULL DEFAULT 'user'",
            "ALTER TABLE calendar_events ADD COLUMN action TEXT",
            "ALTER TABLE calendar_events ADD COLUMN fired_at TEXT",
            # Dirty tracking for push: a provider-owned event is pushed only
            # while updated_at is newer than the last successful push.
            "ALTER TABLE calendar_events ADD COLUMN last_pushed_at TEXT",
        ):
            try:
                self.conn.execute(ddl)
                self.conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists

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
        timezone: str = "UTC",
        scope: str = "user",
        action: str | None = None,
    ) -> CalendarEvent:
        """Create and persist a new calendar event.

        Returns the created :class:`CalendarEvent`.

        Raises
        ------
        ValueError
            If ``end_time`` is before ``start_time`` for non-all-day events.
        """
        # Normalize to UTC-aware ISO so string comparisons in queries stay correct.
        if not all_day:
            start_time = _to_utc_iso(start_time, tz=timezone)
            end_time = _to_utc_iso(end_time, tz=timezone)
            # Validate end >= start
            if end_time < start_time:
                raise ValueError(
                    f"End time ({end_time}) must not be before start time ({start_time})"
                )
        now = _now_iso()
        # Rows that arrive FROM a provider (pull) are born clean — they must
        # not be pushed straight back. Locally created events stay dirty
        # until a provider has actually taken them.
        last_pushed = (
            now
            if external_id and external_source and external_source != "internal"
            else None
        )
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
            timezone=timezone,
            scope=scope,
            action=action,
        )
        self.conn.execute(
            """
            INSERT INTO calendar_events
                (event_id, summary, description, location, start_time, end_time,
                 all_day, recurrence, status, calendar_id, tags, created_at,
                 updated_at, external_id, external_source, timezone, scope, action,
                 last_pushed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                event.timezone,
                event.scope,
                event.action,
                last_pushed,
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
            "external_id", "external_source", "timezone",
            "scope", "action", "fired_at",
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
        # Normalize datetime fields to UTC-aware ISO (using event's timezone)
        evt_tz = updates.get("timezone") or "UTC"
        for dt_key in ("start_time", "end_time"):
            if dt_key in updates and isinstance(updates[dt_key], str):
                updates[dt_key] = _to_utc_iso(updates[dt_key], tz=evt_tz)

        # Validate end >= start after normalization
        evt = self.get(event_id)
        final_start = updates.get("start_time", evt.start_time if evt else "")
        final_end = updates.get("end_time", evt.end_time if evt else "")
        if final_start and final_end and final_end < final_start:
            raise ValueError(
                f"End time ({final_end}) must not be before start time ({final_start})"
            )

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

    def delete(self, event_id: str, *, tombstone: bool = True) -> bool:
        """Delete an event by ID.  Returns ``True`` if a row was removed.

        Parameters
        ----------
        tombstone:
            When ``True`` (default) and the event is synced with an external
            calendar (it carries an ``external_id``), a tombstone is recorded
            so the matching sync service can delete it upstream too.
            Pass ``False`` when the deletion originated upstream — the
            provider already knows and must not be told again.
        """
        row = self.conn.execute(
            "SELECT external_id, external_source FROM calendar_events "
            "WHERE event_id = ?",
            (event_id,),
        ).fetchone()

        if (
            tombstone
            and row is not None
            and row["external_id"]
            and row["external_source"]
            and row["external_source"] != "internal"
        ):
            self.conn.execute(
                """
                INSERT OR REPLACE INTO calendar_tombstones
                    (event_id, external_id, external_source, deleted_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    event_id,
                    row["external_id"],
                    row["external_source"],
                    _now_iso(),
                ),
            )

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
            Normalized to UTC for consistent string comparison.
        calendar_id:
            Optional filter by calendar.
        status:
            Optional filter by event status.
        """
        clauses = ["start_time >= ?", "start_time <= ?"]
        params: list[Any] = [_to_utc_iso(start), _to_utc_iso(end)]

        # Fired system triggers are hidden — one-shot: done means gone.
        clauses.append("(scope IS NULL OR scope != 'system' OR fired_at IS NULL)")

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
            WHERE (scope IS NULL OR scope != 'system' OR fired_at IS NULL)
              AND (summary LIKE ? OR description LIKE ? OR location LIKE ?)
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

    def list_tombstones(
        self, external_source: str | None = None
    ) -> list[dict[str, str]]:
        """Return pending upstream deletions recorded by :meth:`delete`.

        Each entry is ``{"event_id", "external_id", "external_source",
        "deleted_at"}``.  Optionally filtered by provider.
        """
        query = (
            "SELECT event_id, external_id, external_source, deleted_at "
            "FROM calendar_tombstones"
        )
        params: tuple[Any, ...] = ()
        if external_source:
            query += " WHERE external_source = ?"
            params = (external_source,)
        rows = self.conn.execute(query + " ORDER BY deleted_at", params).fetchall()
        return [dict(r) for r in rows]

    def drop_tombstone(self, event_id: str) -> None:
        """Forget a pending deletion once the provider confirmed it."""
        self.conn.execute(
            "DELETE FROM calendar_tombstones WHERE event_id = ?", (event_id,)
        )
        self.conn.commit()

    # -- sync + system-event helpers ----------------------------------------

    def list_pending_push(self, *, limit: int = 500) -> list[CalendarEvent]:
        """Return local, user-scoped events a sync push must flush.

        Two kinds of row:

        * **not owned yet** — ``scope='user'``, no ``external_id``: an event
          waiting for its first push.
        * **owned but dirty** — provider-owned events whose ``updated_at``
          is newer than ``last_pushed_at``: local edits that still have to
          be PATCHed upstream (without this, edits to synced events never
          leave SQLite).

        ``scope='system'`` rows never leave SQLite.
        """
        rows = self.conn.execute(
            """
            SELECT * FROM calendar_events
            WHERE scope = 'user'
              AND (
                (external_id IS NULL
                 AND (external_source IS NULL OR external_source = 'internal'))
                OR
                (external_id IS NOT NULL
                 AND external_source IS NOT NULL
                 AND external_source != 'internal'
                 AND (last_pushed_at IS NULL OR last_pushed_at < updated_at))
              )
            ORDER BY start_time
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def mark_pushed(self, event_id: str, when: str | None = None) -> None:
        """Record that an event was successfully mirrored upstream.

        Pass the row's ``updated_at`` captured *before* the API call so an
        edit made while the request was in flight keeps the row dirty.
        """
        self.conn.execute(
            "UPDATE calendar_events SET last_pushed_at = ? WHERE event_id = ?",
            (when or _now_iso(), event_id),
        )
        self.conn.commit()

    def is_dirty(self, event_id: str) -> bool:
        """True when an event has changes upstream hasn't confirmed yet.

        Unowned events are always dirty (they still need creating); owned
        events are dirty while ``updated_at`` is newer than
        ``last_pushed_at``.  Pulls consult this so an unpushed local edit is
        not clobbered by the copy that happens to still be upstream.
        """
        row = self.conn.execute(
            "SELECT external_id, external_source, updated_at, last_pushed_at "
            "FROM calendar_events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if row is None:
            return False
        if (
            not row["external_id"]
            or not row["external_source"]
            or row["external_source"] == "internal"
        ):
            return True
        return (
            row["last_pushed_at"] is None
            or row["last_pushed_at"] < row["updated_at"]
        )

    def system_due(self, now: str | None = None) -> list[CalendarEvent]:
        """Unfired ``scope='system'`` events whose start time has passed.

        Also serves as the downtime catch-up: anything missed while the app
        was down is still unfired, so it is returned here on the next run.
        """
        now = now or _now_iso()
        rows = self.conn.execute(
            """
            SELECT * FROM calendar_events
            WHERE scope = 'system'
              AND fired_at IS NULL
              AND status != 'cancelled'
              AND start_time <= ?
            ORDER BY start_time
            LIMIT 200
            """,
            (now,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def mark_fired(self, event_id: str) -> bool:
        """Record that a system event has run — it is hidden from queries."""
        ts = _now_iso()
        cursor = self.conn.execute(
            "UPDATE calendar_events SET fired_at = ?, updated_at = ? "
            "WHERE event_id = ? AND scope = 'system'",
            (ts, ts, event_id),
        )
        self.conn.commit()
        self._bump()
        return cursor.rowcount > 0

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
            timezone=row["timezone"] if "timezone" in row.keys() else "UTC",
            scope=row["scope"] if "scope" in row.keys() else "user",
            action=row["action"] if "action" in row.keys() else None,
            fired_at=row["fired_at"] if "fired_at" in row.keys() else None,
        )
