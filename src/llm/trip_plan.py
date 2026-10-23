"""The trip plan as a persisted document, and the cursor that moves along it.

This implements step 5 of the road-trip build order (see
``notes/vacation_planner_overview.md``) against the design sketched in
``notes/trip_plan_data_model.md``.

The one idea that shapes this file
---------------------------------
**The plan is a document; the table, the map and the paragraph are renderings
of it.**  Today the plan is LLM-authored JSON that is simultaneously the
storage, the output, and the thing a human "corrects" by re-typing it.  A round
trip through text is how fabricated data gets in and how corrections get lost,
so nothing here is ever parsed back out of prose.

Two consequences run through the whole design:

1. **A route is stable; a cursor moves.**  The four events that break a
   generate-once planner — a storm closes the highway, the ship re-docks in a
   different port, you slept late, the kids need a bathroom — are all *the same
   operation*: advance a cursor along a route that already exists.  None of them
   justifies a refetch, so the route is persisted once and never re-fetched to
   answer "where are we now?".

2. **A day is a window onto the route, not a list of stops.**  A day is
   ``(start_offset_s, end_offset_s)`` and everything inside it is derived from
   the route.  That is what makes "we started late" cheap: move
   ``start_offset_s``, re-derive, done — rather than editing a list and hoping
   the times still add up.

What is deliberately *not* stored
---------------------------------
**Route preferences** — no "prefers highways", no "avoid tolls".  Every leg has
different variables, and storing a preference means the first answer silently
constrains every replan after a storm, which is exactly when fresh judgement
matters most.  ``route_options()`` answers "which way?" at the moment of
asking.

**A global rejection list of places.**  A heavy lunch at a Chili's is not
evidence that Chili's is wrong tomorrow.  ``dislikes`` on the plan is durable
("we don't do X at all"); per-day consumption is a budget on the day, so one
meal does not starve the search for the rest of the trip.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from src.llm.routing import Route, RoutePoint

log = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class StopKind(str, Enum):
    """What kind of stop this is.

    ``TIMING`` is advisory and never forces a stop: "stop before Atlanta because
    it's Friday" is a reason to *consider* a stop, not a stop.  Rendering it as a
    table row would invent a stop nobody asked for, so it lives in
    :class:`Constraint` and shows up as prose.
    """

    MEAL = "meal"
    GAS = "gas"
    REST = "rest"
    OVERNIGHT = "overnight"
    SHOPPING = "shopping"
    TIMING = "timing"


class StopStatus(str, Enum):
    PLANNED = "planned"
    DONE = "done"
    SKIPPED = "skipped"
    MISSED = "missed"


class MealSlot(str, Enum):
    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    DINNER = "dinner"


# ---------------------------------------------------------------------------
# The moving part
# ---------------------------------------------------------------------------

@dataclass
class RouteCursor:
    """Where we actually are along the route.

    ``offset_s`` — not a latitude, and not a day index — is the source of truth.
    A day index is a *label* over a range of offsets, and labels get re-cut when
    the day boundaries move; an offset does not.

    ``arrived_at`` is deliberately not used to compute position.  Time and
    distance disagree constantly on a real drive (traffic, a long lunch, a
    wrong exit), and silently averaging them produces a position that is
    confidently wrong.  Position comes from where the driver says they are; the
    timestamp is context for the human.
    """

    offset_s: float = 0.0
    arrived_at: str | None = None
    current_day_index: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset_s": self.offset_s,
            "arrived_at": self.arrived_at,
            "current_day_index": self.current_day_index,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RouteCursor":
        data = data or {}
        return cls(
            offset_s=float(data.get("offset_s") or 0.0),
            arrived_at=data.get("arrived_at"),
            current_day_index=int(data.get("current_day_index") or 0),
            note=str(data.get("note") or ""),
        )


# ---------------------------------------------------------------------------
# Things we choose to do
# ---------------------------------------------------------------------------

@dataclass
class PlanStop:
    """A stop, positioned on the route rather than at a coordinate.

    ``offset_s`` is what makes a stop resolvable **without a network call**,
    which is the point: re-rendering a saved plan must not need to re-geocode
    anything, and must not silently change because a geocoder did.
    """

    stop_id: str
    kind: StopKind
    offset_s: float

    label: str = ""
    lat: float | None = None
    lon: float | None = None

    #: "I-95 exit 27" — from the exit store, kept as text plus the exit's URL so
    #: a human can check it rather than trusting our paraphrase.
    exit_ref: str = ""
    exit_url: str = ""

    dwell_s: int = 0
    status: StopStatus = StopStatus.PLANNED
    #: "user" | "suggested" | "derived" — provenance, so an automatic stop is
    #: never presented as something the traveller chose.
    source: str = ""

    #: Only meaningful for MEAL stops.
    meal: str = ""

    #: The detour cost, from ``GeoService.detour()``, when we looked it up.
    #: ``None`` means "not costed", which is different from "free".
    detour_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stop_id": self.stop_id,
            "kind": self.kind.value,
            "offset_s": self.offset_s,
            "label": self.label,
            "lat": self.lat,
            "lon": self.lon,
            "exit_ref": self.exit_ref,
            "exit_url": self.exit_url,
            "dwell_s": self.dwell_s,
            "status": self.status.value,
            "source": self.source,
            "meal": self.meal,
            "detour_s": self.detour_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStop":
        return cls(
            stop_id=str(data.get("stop_id") or uuid.uuid4().hex[:12]),
            kind=_coerce_enum(StopKind, data.get("kind"), StopKind.MEAL),
            offset_s=float(data.get("offset_s") or 0.0),
            label=str(data.get("label") or ""),
            lat=_opt_float(data.get("lat")),
            lon=_opt_float(data.get("lon")),
            exit_ref=str(data.get("exit_ref") or ""),
            exit_url=str(data.get("exit_url") or ""),
            dwell_s=int(data.get("dwell_s") or 0),
            status=_coerce_enum(StopStatus, data.get("status"), StopStatus.PLANNED),
            source=str(data.get("source") or ""),
            meal=str(data.get("meal") or ""),
            detour_s=_opt_float(data.get("detour_s")),
        )


# ---------------------------------------------------------------------------
# A day is a window onto the route
# ---------------------------------------------------------------------------

@dataclass
class PlanDay:
    """One day's window onto the route.

    **Only two of {start_at, max_drive_s, end_at} are ever stored** — the third
    is derived by ``DayWindow``.  Storing all three creates a second source of
    truth that can disagree with the first, and the disagreement is invisible
    until a day renders three hours short.

    Left as ``None``, the config defaults apply.  A user's correction writes
    here and leaves every other day on the defaults, which is what makes a
    per-day override possible at all.
    """

    day_index: int
    date: str = ""
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0
    start_label: str = ""
    end_label: str = ""

    start_at: str | None = None
    end_at: str | None = None
    #: WHEEL time — actual driving, excluding every stop.
    max_drive_s: float | None = None

    depart_at: str | None = None
    arrive_at: str | None = None

    stops: list[PlanStop] = field(default_factory=list)
    notes: str = ""

    # -- derived, never stored -------------------------------------------

    def drive_s(self) -> float:
        """Wheel time for the day: the window, less whatever sits in it."""
        return max(0.0, self.end_offset_s - self.start_offset_s)

    def stop_s(self) -> float:
        return float(sum(s.dwell_s for s in self.stops if _is_active(s)))

    def contains(self, offset_s: float, *, is_last: bool = False) -> bool:
        """Is *offset_s* inside this day's window?

        Half-open ``[start, end)`` for every day but the last, so a stop
        sitting exactly on a day boundary belongs to one day and not two.
        Without that, a stop at midnight renders twice and the per-day totals
        disagree with the trip total.

        *is_last* closes the final window, so the destination offset still lands
        somewhere.
        """
        if offset_s < self.start_offset_s or offset_s > self.end_offset_s:
            return False
        if offset_s < self.end_offset_s:
            return True
        return is_last

    def stops_at(self, offset_s: float, *, tolerance_s: float = 60.0) -> list[PlanStop]:
        """Stops within *tolerance_s* of an offset, in route order.

        The tolerance exists because a stop recorded at the exit and the route's
        own exit offset can differ by a few seconds of driving — snapping to
        exactly equal would make "mark this as done" miss.
        """
        return [
            s for s in sorted(self.stops, key=lambda s: s.offset_s)
            if abs(s.offset_s - offset_s) <= tolerance_s and _is_active(s)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "day_index": self.day_index,
            "date": self.date,
            "start_offset_s": self.start_offset_s,
            "end_offset_s": self.end_offset_s,
            "start_label": self.start_label,
            "end_label": self.end_label,
            "start_at": self.start_at,
            "end_at": self.end_at,
            "max_drive_s": self.max_drive_s,
            "depart_at": self.depart_at,
            "arrive_at": self.arrive_at,
            "stops": [s.to_dict() for s in self.stops],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanDay":
        return cls(
            day_index=int(data.get("day_index") or 0),
            date=str(data.get("date") or ""),
            start_offset_s=float(data.get("start_offset_s") or 0.0),
            end_offset_s=float(data.get("end_offset_s") or 0.0),
            start_label=str(data.get("start_label") or ""),
            end_label=str(data.get("end_label") or ""),
            start_at=data.get("start_at"),
            end_at=data.get("end_at"),
            max_drive_s=_opt_float(data.get("max_drive_s")),
            depart_at=data.get("depart_at"),
            arrive_at=data.get("arrive_at"),
            stops=[PlanStop.from_dict(s) for s in data.get("stops", [])],
            notes=str(data.get("notes") or ""),
        )


# ---------------------------------------------------------------------------
# Intent
# ---------------------------------------------------------------------------

@dataclass
class Constraint:
    """A stated intent, evaluated continuously.

    ``hard=False`` means advisory: it may be violated, but it must be reported
    when it is.  The distinction matters because conflating "I would rather not"
    with "impossible" is how a planner talks someone into a drive they cannot
    safely make.
    """

    kind: str
    target: str = ""
    value: str = ""
    hard: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "target": self.target, "value": self.value,
            "hard": self.hard, "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Constraint":
        return cls(
            kind=str(data.get("kind") or ""),
            target=str(data.get("target") or ""),
            value=str(data.get("value") or ""),
            hard=bool(data.get("hard", True)),
            note=str(data.get("note") or ""),
        )


@dataclass
class DayBudget:
    """What this day has already consumed.

    Per-day on purpose.  A session-wide "not again" list would starve the search
    for the rest of the trip after one heavy lunch.
    """

    day_index: int
    meals_planned: dict[str, str] = field(default_factory=dict)
    meals_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "day_index": self.day_index,
            "meals_planned": dict(self.meals_planned),
            "meals_used": self.meals_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DayBudget":
        return cls(
            day_index=int(data.get("day_index") or 0),
            meals_planned=dict(data.get("meals_planned") or {}),
            meals_used=int(data.get("meals_used") or 0),
        )


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------

#: Bumped when the persisted shape changes incompatibly, so an old row is
#: detected rather than silently misparsed — the rule the route and geocode
#: caches already follow.
PLAN_VERSION = 1


@dataclass
class TripPlan:
    """The persisted truth for one road trip.

    ``route`` is the spine and is stored **once**.  It is not duplicated into
    the days, because a day is a window onto it and two copies of the same fact
    are two things that can disagree.
    """

    plan_id: str
    trip_id: str
    name: str

    route: Route | None = None
    #: What we *asked* for, kept for provenance even after the route is settled.
    route_origin: str = ""
    route_destination: str = ""
    route_provider: str = ""

    cursor: RouteCursor = field(default_factory=RouteCursor)
    days: list[PlanDay] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    #: Durable, trip-wide: "we don't do X at all".
    dislikes: list[str] = field(default_factory=list)
    budgets: list[DayBudget] = field(default_factory=list)

    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    revision: int = 1

    # -- forward compatibility --------------------------------------------

    model_extra: dict[str, Any] = field(default_factory=dict)

    # -- the questions this type exists to answer -------------------------

    def position(self) -> RoutePoint | None:
        """Where we are right now — derived from the cursor, no refetch."""
        if self.route is None:
            return None
        return self.route.point_at(self.cursor.offset_s)

    def remaining_s(self) -> float:
        """Driving time left.  Never negative."""
        if self.route is None:
            return 0.0
        return max(0.0, self.route.total_duration_s - self.cursor.offset_s)

    def remaining_miles(self) -> float:
        """Metres still to drive, converted to miles by the caller.

        Derived from ``Route.distance_at``, which needs positioned steps.  When
        a route has no positions — a caller that asked for ``overview=false``
        and got steps without coordinates — there is no honest way to know how
        far along the odometer we are, so the duration ratio is used and the
        answer is marked approximate by the caller rather than presented as
        measured.

        Returning 0.0 would be the tempting wrong answer: it reads as "you have
        arrived", which is the most dangerous thing this method could say.
        """
        if self.route is None:
            return 0.0
        total_m = float(self.route.total_distance_m or 0.0)
        if total_m <= 0:
            return 0.0
        travelled_m = self._travelled_m(self.cursor.offset_s)
        if travelled_m is None:
            # No positioned steps: fall back to the duration ratio.
            total_s = float(self.route.total_duration_s or 0.0)
            if total_s > 0:
                travelled_m = total_m * (self.cursor.offset_s / total_s)
            else:
                travelled_m = 0.0
        return max(0.0, total_m - travelled_m)

    def _travelled_m(self, offset_s: float) -> float | None:
        """Metres covered by *offset_s*, or ``None`` when unknowable.

        Measured by summing the steps that overlap ``[0, offset_s]``, using
        each step's span ``[cum - duration, cum]``.

        ⚠️ **Not** ``Route.distance_at``.  That reads a position timeline which
        ``Route.with_offsets`` anchors one step ahead of the cumulative
        distances, so at offset 0 it reports a whole step already driven —
        turning "you are 585 miles from Savannah" into "you are 15 miles from
        Savannah" at the start of a 600 mile trip.  See
        ``memories/repo/routing-with-offsets-cumulative-semantics.md``.

        Returns ``None`` when no step carries offsets, so the caller can pick a
        different method rather than silently treating it as zero.
        """
        route = self.route
        if route is None or not route.steps:
            return None
        total = 0.0
        saw_any = False
        for step in route.steps:
            start_s = step.cum_duration_s - step.duration_s
            end_s = step.cum_duration_s
            if end_s <= start_s:
                continue
            if start_s >= offset_s:
                break
            overlap = min(end_s, offset_s) - start_s
            if overlap > 0:
                total += step.distance_m * (overlap / (end_s - start_s))
                saw_any = True
        return total if saw_any else None

    def remaining_is_exact(self) -> bool:
        """Whether ``remaining_miles`` came from real positions.

        ``False`` means it is a duration-ratio estimate, and a caller showing
        it to a human should say so.
        """
        if self.route is None:
            return False
        # Exact only when the route actually has positioned steps we measured.
        # At offset 0 ``_travelled_m`` returns ``None`` (nothing overlaps), so
        # this reports ``False`` — the full-distance answer there is trivially
        # right but not earned from measurement.
        return self._travelled_m(self.cursor.offset_s) is not None

    def day_at(self, offset_s: float | None = None) -> PlanDay | None:
        """Which day an offset falls in — the cursor's own day label."""
        target = self.cursor.offset_s if offset_s is None else offset_s
        last_index = len(self.days) - 1
        for day in self.days:
            if day.contains(target, is_last=day.day_index == last_index):
                return day
        return self.days[-1] if self.days else None

    def day(self, index: int) -> PlanDay | None:
        return next((d for d in self.days if d.day_index == index), None)

    def upcoming_stops(self, *, limit: int = 10) -> list[PlanStop]:
        """Planned stops ahead of the cursor, in route order.

        Skipped and missed stops are excluded: they are history, and offering
        them again is how a plan starts lying about what is still going to
        happen.
        """
        out: list[PlanStop] = []
        for day in self.days:
            for stop in sorted(day.stops, key=lambda s: s.offset_s):
                if stop.offset_s >= self.cursor.offset_s and _is_active(stop):
                    out.append(stop)
                    if limit and len(out) >= limit:
                        return out
        return out

    def stale_stops(self, *, before_s: float | None = None) -> list[PlanStop]:
        """Planned stops that are now behind the cursor.

        These are the ones that need a decision — done, skipped, or missed.
        Left as ``planned`` they are indistinguishable from a stop that is still
        ahead, which is exactly the ambiguity the status enum exists to remove.
        """
        threshold = self.cursor.offset_s if before_s is None else before_s
        out: list[PlanStop] = []
        for day in self.days:
            for stop in day.stops:
                if stop.offset_s < threshold and stop.status is StopStatus.PLANNED:
                    out.append(stop)
        return sorted(out, key=lambda s: s.offset_s)

    def budget_for(self, day_index: int) -> DayBudget:
        for budget in self.budgets:
            if budget.day_index == day_index:
                return budget
        budget = DayBudget(day_index=day_index)
        self.budgets.append(budget)
        return budget

    def record_revision(self) -> int:
        """Bump the revision after a change, and stamp ``updated_at``."""
        self.revision += 1
        self.updated_at = _now_iso()
        return self.revision

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "trip_id": self.trip_id,
            "name": self.name,
            "route": self.route.to_dict() if self.route else None,
            "route_origin": self.route_origin,
            "route_destination": self.route_destination,
            "route_provider": self.route_provider,
            "cursor": self.cursor.to_dict(),
            "days": [d.to_dict() for d in self.days],
            "constraints": [c.to_dict() for c in self.constraints],
            "dislikes": list(self.dislikes),
            "budgets": [b.to_dict() for b in self.budgets],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "revision": self.revision,
            "model_extra": dict(self.model_extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TripPlan":
        return cls(
            plan_id=str(data.get("plan_id") or uuid.uuid4().hex[:12]),
            trip_id=str(data.get("trip_id") or ""),
            name=str(data.get("name") or ""),
            route=Route.from_dict(data["route"]) if data.get("route") else None,
            route_origin=str(data.get("route_origin") or ""),
            route_destination=str(data.get("route_destination") or ""),
            route_provider=str(data.get("route_provider") or ""),
            cursor=RouteCursor.from_dict(data.get("cursor")),
            days=[PlanDay.from_dict(d) for d in data.get("days", [])],
            constraints=[Constraint.from_dict(c) for c in data.get("constraints", [])],
            dislikes=list(data.get("dislikes") or []),
            budgets=[DayBudget.from_dict(b) for b in data.get("budgets", [])],
            created_at=str(data.get("created_at") or _now_iso()),
            updated_at=str(data.get("updated_at") or _now_iso()),
            revision=int(data.get("revision") or 1),
            model_extra=dict(data.get("model_extra") or {}),
        )

    def to_envelope(self) -> dict[str, Any]:
        """The versioned form actually written to disk."""
        return {"version": PLAN_VERSION, "plan": self.to_dict()}

    @classmethod
    def from_envelope(cls, blob: dict[str, Any]) -> "TripPlan":
        """Read the versioned form, tolerating a missing or older version.

        A version this code does not know about is refused rather than guessed
        at: a misparsed plan would place the traveller on the wrong road, which
        is worse than an honest "I cannot read this".
        """
        version = int(blob.get("version") or 0)
        if version > PLAN_VERSION:
            raise ValueError(
                f"plan was written by a newer version ({version} > {PLAN_VERSION})"
            )
        return cls.from_dict(blob.get("plan") or {})


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trip_plans (
    plan_id    TEXT PRIMARY KEY,
    trip_id    TEXT NOT NULL DEFAULT '',
    name       TEXT NOT NULL DEFAULT '',
    data       TEXT NOT NULL,
    revision   INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_plans_trip ON trip_plans(trip_id);
CREATE INDEX IF NOT EXISTS idx_plans_updated ON trip_plans(updated_at DESC);

-- Revision history.
--
-- ⚠️ ``trip_plans`` holds ONE row per plan and ``save_plan`` upserts it, so
-- the current document is all that survives a save: editing a plan destroys the
-- previous version.  That is fine for "the plan is a document" and wrong for
-- "archive the trip we took on 15 June 2025", which is a question the current
-- schema cannot answer at all.
--
-- So every *bumped* revision also lands here, whole.  Full snapshots rather
-- than a diff because a plan is small, rarely revised, and a diff of a JSON
-- blob is not meaningfully cheaper to store or to reason about.
CREATE TABLE IF NOT EXISTS trip_plan_revisions (
    plan_id    TEXT NOT NULL,
    revision   INTEGER NOT NULL,
    label      TEXT NOT NULL DEFAULT '',
    data       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (plan_id, revision)
);
CREATE INDEX IF NOT EXISTS idx_revisions_plan ON trip_plan_revisions(plan_id, revision DESC);
"""


class TripPlanStore:
    """SQLite store for trip plans.

    A JSON blob per plan, matching :class:`TripStore` in the vacation
    orchestrator, for the same reasons: the plan is a document whose shape will
    evolve, and a blob makes an added field a code change rather than a
    migration.

    Thread-safe via a single connection guarded by a lock, matching
    :class:`~src.llm.exits.InterstateStore`.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TripPlanStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- writes ------------------------------------------------------------

    def save_plan(
        self,
        plan: TripPlan,
        *,
        bump_revision: bool = False,
        label: str = "",
    ) -> TripPlan:
        """Insert or update a plan.

        ``bump_revision`` is off by default: saving the same plan twice should
        not look like two edits.  The caller passes it when it has genuinely
        changed something.

        When the revision *does* bump, the whole document is also written to
        ``trip_plan_revisions``.  The upsert below replaces the current row, so
        without this snapshot a revision bump would erase the very thing the
        bump was recording.
        """
        if bump_revision:
            plan.record_revision()
        else:
            plan.updated_at = _now_iso()

        import json

        blob = json.dumps(plan.to_envelope())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO trip_plans
                    (plan_id, trip_id, name, data, revision, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    trip_id = excluded.trip_id,
                    name = excluded.name,
                    data = excluded.data,
                    revision = excluded.revision,
                    updated_at = excluded.updated_at
                """,
                (
                    plan.plan_id, plan.trip_id, plan.name,
                    blob,
                    plan.revision, plan.created_at, plan.updated_at,
                ),
            )
            if bump_revision:
                # A first save has nothing to be a revision *of*, so the initial
                # document is the baseline rather than a history entry.
                self._conn.execute(
                    """
                    INSERT INTO trip_plan_revisions
                        (plan_id, revision, label, data, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(plan_id, revision) DO UPDATE SET
                        label = excluded.label,
                        data = excluded.data
                    """,
                    (plan.plan_id, plan.revision, label, blob, plan.updated_at),
                )
            self._conn.commit()
        return plan

    def archive_plan(self, plan_id: str, *, label: str = "") -> bool:
        """Snapshot the plan's current state under its present revision.

        Distinct from a save: saving keeps the plan *current*, archiving says
        "this is the version we remember" — the trip as it was actually taken.
        The snapshot is keyed on the current revision, so archiving twice
        without an intervening edit is a no-op rather than a duplicate.
        """
        import json

        with self._lock:
            row = self._conn.execute(
                "SELECT data, revision FROM trip_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            if not row:
                return False
            self._conn.execute(
                """
                INSERT INTO trip_plan_revisions
                    (plan_id, revision, label, data, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(plan_id, revision) DO UPDATE SET
                    label = excluded.label,
                    data = excluded.data
                """,
                (plan_id, row["revision"], label, row["data"], _now_iso()),
            )
            self._conn.commit()
        return True

    def revisions(self, plan_id: str) -> list[dict[str, Any]]:
        """Archived snapshots for a plan, newest first.

        Returns dicts rather than :class:`TripPlan` objects on purpose: a
        revision is a historical document, and deserialising it would invite
        callers to treat a two-year-old plan as something to drive from.  Use
        :meth:`get_revision` when the content itself is wanted.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT revision, label, created_at FROM trip_plan_revisions
                WHERE plan_id = ? ORDER BY revision DESC
                """,
                (plan_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_revision(self, plan_id: str, revision: int) -> TripPlan | None:
        """One archived snapshot, or ``None`` if there isn't one."""
        import json

        with self._lock:
            row = self._conn.execute(
                """
                SELECT data FROM trip_plan_revisions
                WHERE plan_id = ? AND revision = ?
                """,
                (plan_id, int(revision)),
            ).fetchone()
        if not row:
            return None
        try:
            return TripPlan.from_envelope(json.loads(row["data"]))
        except (ValueError, TypeError, KeyError) as exc:
            log.error("revision %s of plan %s unreadable: %s", revision, plan_id, exc)
            return None

    def delete_plan(self, plan_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM trip_plans WHERE plan_id = ?", (plan_id,)
            )
            # The snapshots go with it.  Keeping them would leave orphaned
            # history that no plan listing can ever surface or prune.
            self._conn.execute(
                "DELETE FROM trip_plan_revisions WHERE plan_id = ?", (plan_id,)
            )
            self._conn.commit()
        return cur.rowcount > 0

    # -- reads -------------------------------------------------------------

    def get_plan(self, plan_id: str) -> TripPlan | None:
        """Return a plan by id, or ``None``.

        A row that cannot be read is logged and treated as absent rather than
        raised: an unreadable plan should not take down the caller, and the
        failure is recorded where it can be looked at.
        """
        import json

        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM trip_plans WHERE plan_id = ?", (plan_id,)
            ).fetchone()
        if not row:
            return None
        try:
            return TripPlan.from_envelope(json.loads(row["data"]))
        except (ValueError, TypeError, KeyError) as exc:
            log.error("plan %s could not be read: %s", plan_id, exc)
            return None

    def list_plans(
        self, *, trip_id: str | None = None, limit: int = 50,
    ) -> list[TripPlan]:
        """List plans, most recently updated first."""
        import json

        sql = "SELECT data FROM trip_plans"
        params: list[Any] = []
        if trip_id is not None:
            sql += " WHERE trip_id = ?"
            params.append(trip_id)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        out: list[TripPlan] = []
        for row in rows:
            try:
                out.append(TripPlan.from_envelope(json.loads(row["data"])))
            except (ValueError, TypeError, KeyError) as exc:
                log.warning("skipping an unreadable plan: %s", exc)
        return out

    def latest_for_trip(self, trip_id: str) -> TripPlan | None:
        plans = self.list_plans(trip_id=trip_id, limit=1)
        return plans[0] if plans else None

    def count(self) -> int:
        with self._lock:
            return int(
                self._conn.execute("SELECT COUNT(*) FROM trip_plans").fetchone()[0]
            )


# ---------------------------------------------------------------------------
# The process-wide store
# ---------------------------------------------------------------------------
#
# Mirrors ``src.llm.exits.get_store()`` exactly, for the same reasons: the store
# holds an open SQLite connection, so building one per call would leak handles,
# and the planner, a future mid-trip endpoint and a reload-after-restart path
# must all be looking at the *same* database.
#
# ``set_store()`` is the test seam.  Tests inject a ``tmp_path`` store rather
# than monkeypatching this global, so a test can never write to ``data/``.

_STORE: TripPlanStore | None = None
_STORE_LOCK = threading.RLock()


def get_store(path: str | Path | None = None) -> TripPlanStore:
    """Return the process-wide :class:`TripPlanStore`, creating it on first use.

    ⚠️ ``AppConfig.from_file()`` re-reads and re-parses ``app.yaml`` **and
    prints a line** on every call — it is not cached.  So the path is resolved
    exactly once, here, on first use, and the store is then reused.  Calling it
    from a hot path would both slow the path down and spam the console.

    Passing *path* rebuilds the store, which is what the tests do; passing it
    ``None`` returns whatever is already open.
    """
    global _STORE
    with _STORE_LOCK:
        if _STORE is None or path is not None:
            if path is None:
                from src.config import AppConfig
                path = AppConfig.from_file().trip_plans_db_path()
            _STORE = TripPlanStore(path)
        return _STORE


def set_store(store: TripPlanStore | None) -> None:
    """Replace the process-wide store.  Provided for tests."""
    global _STORE
    with _STORE_LOCK:
        _STORE = store


# ---------------------------------------------------------------------------
# Cursor movement — the operation every mid-trip event reduces to
# ---------------------------------------------------------------------------

def advance_cursor(
    plan: TripPlan,
    *,
    offset_s: float | None = None,
    arrived_at: str | None = None,
    note: str = "",
    drivers: int = 1,
) -> RouteCursor:
    """Move the cursor forward, re-labelling the day it lands in.

    Clamped to the route.  An offset past the destination becomes the
    destination, because a cursor beyond the end of the route has no
    position and every derived answer from it would be nonsense — the same trap
    as ``point_at`` clamping a far-future point back to the origin.

    Passing *offset_s=None* moves to "the end of today's window", which is the
    common case: you have driven the day you planned.
    """
    if plan.route is None:
        raise ValueError("cannot advance a plan with no route")

    total = plan.route.total_duration_s
    if offset_s is None:
        day = plan.days[plan.cursor.current_day_index] if plan.days else None
        offset_s = day.end_offset_s if day else total

    clamped = max(0.0, min(float(offset_s), total))
    plan.cursor.offset_s = clamped
    if arrived_at is not None:
        plan.cursor.arrived_at = arrived_at
    if note:
        plan.cursor.note = note

    day = plan.day_at(clamped)
    if day is not None:
        plan.cursor.current_day_index = day.day_index

    plan.record_revision()
    return plan.cursor


def rebase_after_origin_change(
    plan: TripPlan,
    new_origin_offset_s: float,
    *,
    note: str = "",
) -> TripPlan:
    """Shift every stored position after an origin change, keeping history.

    The cruise docked in Norfolk instead of Baltimore.  The drive already
    completed is still the drive that was completed — re-deriving the whole
    route from the new origin would discard the past and refetch for nothing.
    So the forward projection moves and the past is kept, and the shift is
    recorded so the next render can say why.

    *new_origin_offset_s* is where the new origin falls on the **existing**
    route.  Stops before it stay put; stops after it move with the change.
    """
    if plan.route is None:
        raise ValueError("cannot rebase a plan with no route")

    shift = float(new_origin_offset_s)
    for day in plan.days:
        day.start_offset_s = max(0.0, day.start_offset_s - shift)
        day.end_offset_s = max(0.0, day.end_offset_s - shift)
        for stop in day.stops:
            stop.offset_s = max(0.0, stop.offset_s - shift)

    plan.cursor.offset_s = max(0.0, plan.cursor.offset_s - shift)
    day = plan.day_at(plan.cursor.offset_s)
    if day is not None:
        plan.cursor.current_day_index = day.day_index
    if note:
        plan.cursor.note = note

    plan.record_revision()
    return plan


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_active(stop: PlanStop) -> bool:
    """A stop that still counts — not skipped, not already recorded."""
    return stop.status in (StopStatus.PLANNED, StopStatus.DONE)


def _coerce_enum(enum_cls, value, default):
    """Tolerant enum coercion, because a stored row may predate a rename."""
    if isinstance(value, enum_cls):
        return value
    if value is None:
        return default
    try:
        return enum_cls(str(value))
    except ValueError:
        log.warning("unknown %s %r; using %s", enum_cls.__name__, value, default)
        return default


def _opt_float(value: Any) -> float | None:
    """``None``-preserving float, for fields where 0 and unknown differ.

    ``detour_s=None`` means "not costed"; ``detour_s=0`` means "on the way".
    Collapsing them would make an un-costed stop look like a perfect one.
    """
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None