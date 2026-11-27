"""
SQLite persistence for the Vacation Planner orchestrator.

Stores trip state and scheduled check-ins.  Follows the same connection
pattern as :class:`CalendarStore` (lazy connect, ``check_same_thread=False``).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.plugins.orchestrators.vacation.models import (
    Reservation,
    ReservationStatus,
    Trip,
    TripCheckIn,
)

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TripStore:
    """Persistent store for trip orchestrator state.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Created if it does not exist.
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

    def __enter__(self) -> TripStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- schema -------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trips (
                trip_id    TEXT PRIMARY KEY,
                name       TEXT NOT NULL,
                data       JSON NOT NULL,
                phase      TEXT NOT NULL DEFAULT 'initial_planning',
                status     TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trip_checkins (
                checkin_id   TEXT PRIMARY KEY,
                trip_id      TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                purpose      TEXT NOT NULL,
                completed    INTEGER DEFAULT 0,
                notes        TEXT DEFAULT '',
                FOREIGN KEY (trip_id) REFERENCES trips(trip_id)
            );

            CREATE TABLE IF NOT EXISTS trip_reservations (
                reservation_id TEXT PRIMARY KEY,
                trip_id        TEXT NOT NULL,
                reservation_type TEXT NOT NULL,
                status         TEXT NOT NULL,
                confirmed      INTEGER NOT NULL DEFAULT 0,
                start_at       TEXT NOT NULL DEFAULT '',
                end_at         TEXT NOT NULL DEFAULT '',
                location       TEXT NOT NULL DEFAULT '',
                data           JSON NOT NULL,
                created_at     TEXT NOT NULL,
                updated_at     TEXT NOT NULL,
                FOREIGN KEY (trip_id) REFERENCES trips(trip_id)
            );

            CREATE INDEX IF NOT EXISTS idx_trips_status
                ON trips(status);
            CREATE INDEX IF NOT EXISTS idx_trips_phase
                ON trips(phase);
            CREATE INDEX IF NOT EXISTS idx_checkins_scheduled
                ON trip_checkins(scheduled_at, completed);
            CREATE INDEX IF NOT EXISTS idx_checkins_trip
                ON trip_checkins(trip_id);
            CREATE INDEX IF NOT EXISTS idx_reservations_trip
                ON trip_reservations(trip_id);
            CREATE INDEX IF NOT EXISTS idx_reservations_status
                ON trip_reservations(trip_id, status, confirmed);
            """
        )
        self.conn.commit()

    # -- trip CRUD ----------------------------------------------------------

    def save_trip(self, trip: Trip) -> None:
        """Insert or update a trip."""
        now = _now_iso()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO trips
                    (trip_id, name, data, phase, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trip.trip_id,
                    trip.name,
                    json.dumps(trip.to_dict()),
                    trip.phase,
                    trip.status,
                    trip.created_at or now,
                    now,
                ),
            )
        for reservation in trip.reservations:
            reservation.trip_id = trip.trip_id
            self.save_reservation(reservation)

    def get_trip(self, trip_id: str) -> Trip | None:
        """Return a trip by ID, or ``None``."""
        row = self.conn.execute(
            "SELECT data FROM trips WHERE trip_id = ?", (trip_id,)
        ).fetchone()
        if row:
            trip = Trip.from_dict(json.loads(row[0]))
            trip.reservations = self.list_reservations(trip_id)
            return trip
        return None

    def get_active_trip(self) -> Trip | None:
        """Return the most recently updated active trip, or ``None``."""
        row = self.conn.execute(
            "SELECT data FROM trips WHERE status = 'active' "
            "ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        if row:
            trip = Trip.from_dict(json.loads(row[0]))
            trip.reservations = self.list_reservations(trip.trip_id)
            return trip
        return None

    def list_trips(self, *, status: str | None = None) -> list[Trip]:
        """List trips, optionally filtered by status."""
        if status:
            rows = self.conn.execute(
                "SELECT data FROM trips WHERE status = ? ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT data FROM trips ORDER BY updated_at DESC"
            ).fetchall()
        trips: list[Trip] = []
        for row in rows:
            trip = Trip.from_dict(json.loads(row[0]))
            trip.reservations = self.list_reservations(trip.trip_id)
            trips.append(trip)
        return trips

    def delete_trip(self, trip_id: str) -> bool:
        """Delete a trip and its check-ins.  Returns ``True`` if deleted."""
        with self.conn:
            cursor = self.conn.execute(
                "DELETE FROM trips WHERE trip_id = ?", (trip_id,)
            )
            self.conn.execute(
                "DELETE FROM trip_checkins WHERE trip_id = ?", (trip_id,)
            )
            self.conn.execute(
                "DELETE FROM trip_reservations WHERE trip_id = ?", (trip_id,)
            )
            return cursor.rowcount > 0

    # -- reservation CRUD -----------------------------------------------

    def save_reservation(self, reservation: Reservation) -> Reservation:
        """Insert or update a typed reservation."""
        now = _now_iso()
        reservation.created_at = reservation.created_at or now
        reservation.updated_at = now
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO trip_reservations
                    (reservation_id, trip_id, reservation_type, status, confirmed,
                     start_at, end_at, location, data, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reservation.reservation_id,
                    reservation.trip_id,
                    reservation.reservation_type.value,
                    reservation.status.value,
                    1 if reservation.confirmed else 0,
                    reservation.start_at,
                    reservation.end_at,
                    reservation.location,
                    json.dumps(reservation.to_dict()),
                    reservation.created_at,
                    reservation.updated_at,
                ),
            )
        return reservation

    def get_reservation(self, reservation_id: str) -> Reservation | None:
        row = self.conn.execute(
            """
            SELECT data FROM trip_reservations
            WHERE reservation_id = ?
            """,
            (reservation_id,),
        ).fetchone()
        return Reservation.from_dict(json.loads(row[0])) if row else None

    def list_reservations(
        self,
        trip_id: str,
        *,
        confirmed: bool | None = None,
    ) -> list[Reservation]:
        if confirmed is None:
            rows = self.conn.execute(
                """
                SELECT data FROM trip_reservations
                WHERE trip_id = ?
                ORDER BY start_at, created_at
                """,
                (trip_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT data FROM trip_reservations
                WHERE trip_id = ? AND confirmed = ?
                ORDER BY start_at, created_at
                """,
                (trip_id, 1 if confirmed else 0),
            ).fetchall()
        return [Reservation.from_dict(json.loads(row[0])) for row in rows]

    def confirm_reservation(
        self,
        reservation_id: str,
        *,
        status: ReservationStatus = ReservationStatus.BOOKED,
    ) -> Reservation | None:
        reservation = self.get_reservation(reservation_id)
        if reservation is None:
            return None
        reservation.confirmed = True
        reservation.status = status
        now = _now_iso()
        reservation.updated_at = now
        data = reservation.to_dict()
        with self.conn:
            cursor = self.conn.execute(
                """
                UPDATE trip_reservations
                SET confirmed = 1,
                    status = ?,
                    data = ?,
                    updated_at = ?
                WHERE reservation_id = ?
                """,
                (
                    status.value,
                    json.dumps(data),
                    now,
                    reservation_id,
                ),
            )
        if cursor.rowcount <= 0:
            return None
        return reservation

    def delete_reservation(self, reservation_id: str) -> bool:
        with self.conn:
            cursor = self.conn.execute(
                "DELETE FROM trip_reservations WHERE reservation_id = ?",
                (reservation_id,),
            )
            return cursor.rowcount > 0

    # -- check-in CRUD ------------------------------------------------------

    def save_checkin(self, checkin: TripCheckIn) -> None:
        """Insert or update a check-in."""
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO trip_checkins
                    (checkin_id, trip_id, scheduled_at, purpose, completed, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    checkin.checkin_id,
                    checkin.trip_id,
                    checkin.scheduled_at,
                    checkin.purpose,
                    1 if checkin.completed else 0,
                    checkin.notes,
                ),
            )

    def get_pending_checkins(self, *, before_iso: str | None = None) -> list[TripCheckIn]:
        """Return pending (not completed) check-ins, optionally filtered by time."""
        if before_iso:
            rows = self.conn.execute(
                """
                SELECT checkin_id, trip_id, scheduled_at, purpose, completed, notes
                FROM trip_checkins
                WHERE completed = 0 AND scheduled_at <= ?
                ORDER BY scheduled_at
                """,
                (before_iso,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT checkin_id, trip_id, scheduled_at, purpose, completed, notes
                FROM trip_checkins
                WHERE completed = 0
                ORDER BY scheduled_at
                """,
            ).fetchall()
        return [
            TripCheckIn(
                checkin_id=r[0],
                trip_id=r[1],
                scheduled_at=r[2],
                purpose=r[3],
                completed=bool(r[4]),
                notes=r[5],
            )
            for r in rows
        ]

    def mark_checkin_complete(self, checkin_id: str, notes: str = "") -> bool:
        """Mark a check-in as completed.  Returns ``True`` if found."""
        with self.conn:
            cursor = self.conn.execute(
                """
                UPDATE trip_checkins
                SET completed = 1, notes = ?
                WHERE checkin_id = ? AND completed = 0
                """,
                (notes, checkin_id),
            )
            return cursor.rowcount > 0

    def get_checkins_for_trip(self, trip_id: str) -> list[TripCheckIn]:
        """Return all check-ins for a trip."""
        rows = self.conn.execute(
            """
            SELECT checkin_id, trip_id, scheduled_at, purpose, completed, notes
            FROM trip_checkins
            WHERE trip_id = ?
            ORDER BY scheduled_at
            """,
            (trip_id,),
        ).fetchall()
        return [
            TripCheckIn(
                checkin_id=r[0],
                trip_id=r[1],
                scheduled_at=r[2],
                purpose=r[3],
                completed=bool(r[4]),
                notes=r[5],
            )
            for r in rows
        ]
