"""Turn a route into days, and render a plan as a table or a paragraph.

This is step 6 of the road-trip build order: the last piece that makes the plan
*legible*.  It does two things, and deliberately nothing else.

1. **Derive the days.**  Cut the route into driving days, hand each day's wheel
   time to :class:`~src.llm.day_window.DayWindow`, and write the resulting
   ``start_at`` / ``end_at`` back onto the :class:`~src.llm.trip_plan.PlanDay`.
   The plan stores the *window*; this module fills in the *clock*.

2. **Render it.**  ``Date | Leave | From | Status | To | Drive | Finish |
   Notes``, and a paragraph for a chat reply.

Why this lives apart from the model
----------------------------------
A day is a window onto the route; that is a data fact.  When the day starts and
ends is a *calculation* that depends on config, on effort assessment, and on
whether the day fits — and it should be re-runnable without rewriting the plan.
Keeping derivation out of the persisted model means a config change re-derives
timings without a migration, and the stored window stays the stable spine.

The rendering is deliberately a pure function of the plan plus the route.  A table
that is built by asking an LLM to describe the plan is how the numbers stop
matching the route; here the From/To/Drive/Finish columns are read straight off
the route offsets and cannot drift.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date as _date, datetime, timedelta
from typing import Any, Iterable, Sequence

from src.llm.day_window import DayWindow, StopCost, format_hhmm, parse_hhmm
from src.llm.trip_plan import PlanDay, PlanStop, StopKind, StopStatus, TripPlan

log = logging.getLogger(__name__)

#: Fallback when a route or a config cannot say otherwise.  Nine hours is a
#: common US long-drive day and keeps the first render honest while config
#: loads.
_DEFAULT_DRIVE_H = 8.0


# ---------------------------------------------------------------------------
# Configuration bridge
# ---------------------------------------------------------------------------

def _config_drive_h(config: Any) -> float:
    hours = getattr(config, "max_drive_hours_per_day", None)
    try:
        value = float(hours)
    except (TypeError, ValueError):
        return _DEFAULT_DRIVE_H
    return value if value > 0 else _DEFAULT_DRIVE_H


def _window_config(config: Any) -> Any:
    """A ``DayWindow``-shaped config.

    ``DayWindow`` reads a handful of attributes off whatever it is handed.  The
    planner's ``RoadTripPlannerConfig`` already carries every one of them, so the
    real config is passed straight through; this only guards the case where a
    caller has something that is not a config at all, in which case
    ``DayWindow``'s own defaults (via its attribute reads) keep it working.
    """
    return config


# ---------------------------------------------------------------------------
# Cutting the route into days
# ---------------------------------------------------------------------------

def _place_dates(start_date: str | None, count: int) -> list[str]:
    """Consecutive ISO dates from *start_date*, or blanks if it is unusable."""
    base: _date | None = None
    if start_date:
        try:
            base = _date.fromisoformat(start_date[:10])
        except ValueError:
            log.warning("unparseable start_date %r; days will be undated", start_date)
    if base is None:
        return [""] * count
    return [(base + timedelta(days=i)).isoformat() for i in range(count)]


def _first_stop_offset(day: PlanDay) -> float | None:
    active = [s.offset_s for s in day.stops if s.status is not StopStatus.SKIPPED]
    return min(active) if active else None


def derive_days(
    plan: TripPlan,
    *,
    config: Any,
    start_date: str | None = None,
    stop_costs: Sequence[StopCost] | None = None,
) -> list[PlanDay]:
    """Fill in each day's clock from its window, using ``DayWindow``.

    The wheel time each day can cover is derived from the route window **and**
    the day's stops — the day's *elapsed* time is what fits the guideline, and
    the stops are what eat into it.  So the sequence is:

    1. Give ``DayWindow`` the route's wheel seconds and the day's stops.
    2. Take the ``end_at`` it returns and write it onto the day.
    3. Carry the user overrides through: if the day already has ``start_at`` or
       ``end_at`` set, derive against those instead of the defaults, so a
       stored correction is honoured rather than overwritten.

    Days whose window is empty (a zero-length day) are left alone — there is
    nothing to time.

    Returns the same list object held on the plan, mutated in place, so the
    caller keeps its reference.
    """
    if plan.route is None:
        return plan.days

    dates = _place_dates(start_date or _first_day_date(plan), len(plan.days))
    shared_stops = list(stop_costs or [])

    for index, day in enumerate(plan.days):
        if not day.date and index < len(dates):
            day.date = dates[index]

        wheel_s = day.drive_s()
        if wheel_s <= 0:
            continue

        # Stops the day actually carries, as wheel costs DayWindow understands.
        costs = shared_stops + [_stop_cost(s) for s in day.stops
                                if s.status is not StopStatus.SKIPPED]

        window = _derive_for_day(
            config=config, wheel_s=wheel_s, stops=costs,
            start_at=day.start_at, end_at=day.end_at,
        )
        if window is None:
            continue

        # Persist the derived clock.  start_at/end_at stay None unless the user
        # set them — only the two-of-three rule permits storing a pair.
        day.depart_at = _iso_at(day.date, window.start_at)
        day.arrive_at = _iso_at(day.date, window.end_at)
        day.notes = _merge_notes(day.notes, window)

    return plan.days


def _derive_for_day(
    *, config: Any, wheel_s: float, stops: list[StopCost],
    start_at: str | None, end_at: str | None,
) -> DayWindow | None:
    """Call ``DayWindow`` respecting any stored override.

    ``derive`` already implements the two-of-three rule and refuses to guess a
    missing slot.  This only chooses *which* derivation to ask for, based on what
    the day already has stored.

    ⚠️ The measured leg wins over ``propose()``.  ``propose()`` deliberately
    ignores wheel time — it builds the day's shape *from config* (the earliest
    start and the target wheel hours) because it exists to **offer** a day to
    someone who has not decided one yet.  But a route already measured this
    day: it is a 40-mile, one-hour leg.  Proposing against it produced a table
    reading "Leave 08:00 … Finish 16:00" for a one-hour drive, which is not a
    generous estimate, it is simply wrong, and it taught the reader to distrust
    every other number on the row.

    So when the day carries real wheel time, that is the ``wheel_s`` argument
    and ``derive`` is asked for the finish — the offer was made and answered
    before we got here.
    """
    try:
        if start_at and end_at:
            # Both bounds given — the wheel time may not fit, and derive() will
            # say so via fits=False rather than silently shifting the end.
            return DayWindow.derive(config=_window_config(config),
                                    wheel_s=wheel_s, start_at=start_at,
                                    end_at=end_at, stops=stops)
        if end_at:
            return DayWindow.derive(config=_window_config(config),
                                    wheel_s=wheel_s, end_at=end_at, stops=stops)
        # A start_at override, or the config's earliest-on-road, plus the
        # measured leg: the finish is derived, and it is the true finish.
        return DayWindow.derive(
            config=_window_config(config), wheel_s=wheel_s,
            start_at=start_at or getattr(config, "earliest_on_road", None),
            stops=stops,
        )
    except Exception as exc:  # pragma: no cover - defensive
        log.error("day derivation failed (wheel=%.0fs): %s", wheel_s, exc)
        return None


def _stop_cost(stop: PlanStop) -> StopCost:
    """A ``PlanStop`` as a ``StopCost`` DayWindow can sum."""
    kind = "break"
    if stop.kind is StopKind.MEAL:
        kind = stop.meal or "lunch"
    elif stop.kind is StopKind.GAS:
        kind = "fuel"
    elif stop.kind is StopKind.REST:
        kind = "break"
    elif stop.kind is StopKind.OVERNIGHT:
        kind = "overnight"
    return StopCost(kind=kind, duration_s=float(stop.dwell_s),
                    label=stop.label)


def _first_day_date(plan: TripPlan) -> str | None:
    for day in plan.days:
        if day.date:
            return day.date
    return None


def _merge_notes(existing: str, window: DayWindow) -> str:
    """Combine a day's hand note with whatever the derivation wants to say."""
    parts = [existing.strip()] if existing and existing.strip() else []
    for note in window.notes:
        if note not in parts:
            parts.append(note)
    return ". ".join(parts)


def _iso_at(day_date: str, hhmm: Any) -> str | None:
    """Combine a date with an ``HH:MM`` into a local ISO datetime."""
    if not day_date:
        return None
    try:
        return datetime.fromisoformat(f"{day_date}T{format_hhmm(hhmm)}").isoformat()
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _place_name(point: Any) -> str:
    """The best available name for a position.

    ``snapped_name`` is preferred over ``name``: a step's own name is the road
    it drives along ("I-95"), while the snapped name is what the provider
    matched the coordinate to, which is closer to a place a person would
    recognise.
    """
    for attribute in ("snapped_name", "name"):
        value = getattr(point, attribute, "") or ""
        value = str(value).strip()
        if value:
            return value
    return ""


def _place_at(plan: TripPlan, offset_s: float) -> str:
    if plan.route is None:
        return ""
    try:
        return _place_name(plan.route.point_at(offset_s))
    except Exception:  # pragma: no cover - defensive
        return ""


def _format_drive(seconds: float) -> str:
    hours = seconds / 3600.0
    if hours < 1:
        return f"{int(round(seconds / 60))}m"
    return f"{hours:.1f}h"


def _format_miles(metres: float) -> str:
    return f"{metres / 1609.344:.0f} mi"


def _hhmm(value: str | None) -> str:
    """Pull ``HH:MM`` out of either a bare time or a full ISO datetime.

    ``depart_at`` is stored as a full datetime; ``start_at`` as ``"HH:MM"``.
    Two call sites extracting it slightly differently is exactly how a column
    ends up blank for one day and populated for another, so there is one
    function and both paths go through it.
    """
    if not value:
        return ""
    text = str(value).strip()
    if "T" in text:
        text = text.split("T", 1)[1]
    return text[:5]


def _distance_span_m(plan: TripPlan, day: PlanDay) -> float | None:
    """Metres driven during *day*, or ``None`` when it cannot be known.

    Summed from the route's steps whose cumulative offsets fall inside the day's
    window, rather than read off ``Route.distance_at``.  The two are not
    interchangeable: ``distance_at`` interpolates a position timeline that is
    anchored on steps, so at a window edge it reports the distance at the
    nearest step boundary rather than at the offset asked for.  A day's figure
    has to be exact at its own edges, or two days can each claim a segment the
    other already counted.

    Returns ``None`` when no step carries offsets, so the caller can leave the
    cell blank rather than print a confident zero.

    Each day is measured independently and the caller is not policed, so the
    day windows must *partition* the route — contiguous, no gaps and no
    overlaps.  Overlapping windows legitimately double-count; that is a bug in
    whoever built the days, not here.
    """
    route = plan.route
    if route is None or not route.steps:
        return None

    low, high = day.start_offset_s, day.end_offset_s
    total = 0.0
    saw_any = False
    for step in route.steps:
        # A step's cumulative offsets mark where it *ends*
        # (``Route.with_offsets`` adds the step before assigning), so its span
        # is ``[cum - duration, cum]``.  Measuring the overlap against
        # ``[cum, cum + duration]`` instead silently drops one step at the head
        # of every window — a day covering eight hours of a ten-hour route
        # reported seven hours' worth of miles.
        start_s = step.cum_duration_s - step.duration_s
        frac = _overlap_fraction(
            start_s, step.cum_duration_s, low, high,
        )
        if frac > 0:
            total += step.distance_m * frac
            saw_any = True
    return total if saw_any else None


def _overlap_fraction(a0: float, a1: float, b0: float, b1: float) -> float:
    """Fraction of ``[a0, a1]`` that lies inside ``[b0, b1]``."""
    if a1 <= a0:
        return 0.0
    overlap = min(a1, b1) - max(a0, b0)
    return max(0.0, min(1.0, overlap / (a1 - a0)))


def _stop_summary(day: PlanDay) -> str:
    """The day's stops, in the order they happen.

    Without this the rendered row is unreadable as a *plan*.  A row saying
    ``08:00 -> 16:45`` invites exactly the reading that started all this:
    "where are the stops that make up the extra 45 minutes?"  The dwell time
    is in the Finish column whether or not the reader can see its cause, so
    the stops are what turn the arithmetic into something checkable.

    Ordering matters: stops are sorted by offset, not listed in insertion
    order, because a break attached before a meal was derived is still
    encountered first on the road.
    """
    stops = [s for s in (getattr(day, "stops", None) or [])]
    if not stops:
        return ""

    def key(stop: Any) -> float:
        try:
            return float(getattr(stop, "offset_s", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    parts: list[str] = []
    for stop in sorted(stops, key=key):
        label = str(getattr(stop, "label", "") or "").strip()
        if not label:
            continue
        dwell_s = int(getattr(stop, "dwell_s", 0) or 0)
        if dwell_s > 0:
            label = f"{label} ({dwell_s // 60}m)" if dwell_s >= 60 else f"{label} ({dwell_s}s)"
        # An exit reference a traveller can act on: "I-95 exit 27", not "27".
        ref = str(getattr(stop, "exit_ref", "") or "").strip()
        if ref and ref.lower() not in label.lower():
            label = f"{label} — {ref}"
        parts.append(label)
    return "; ".join(parts)


def _day_row(plan: TripPlan, day: PlanDay, *, is_last: bool,
             detail: bool = True) -> list[str]:
    """One rendered day.

    From/To/Drive come straight off the route offsets, so they cannot disagree
    with the route the way an LLM-authored summary can.

    ``detail=False`` returns the narrower overview row (no Status, no Notes).
    """
    route = plan.route
    leave = _hhmm(day.depart_at) or _hhmm(day.start_at)
    finish = _hhmm(day.arrive_at) or _hhmm(day.end_at)

    origin = _place_at(plan, day.start_offset_s)
    destination = _place_at(plan, day.end_offset_s)
    if day.start_offset_s > 0 and day.start_label:
        origin = day.start_label
    if not is_last and day.end_label:
        destination = day.end_label

    def overnight_label(offset_s: float) -> str:
        return next((
            stop.label.strip()
            for stop in day.stops
            if stop.kind is StopKind.OVERNIGHT
            and stop.status is not StopStatus.SKIPPED
            and abs(stop.offset_s - offset_s) <= 60.0
            and stop.label.strip()
        ), "")

    # The trip's actual endpoints are named by the plan, which knows what the
    # traveller asked for.  The route only knows road names, so without this the
    # first From and the last To read as a street name or sit blank.
    if route is not None:
        if day.start_offset_s <= 0:
            origin = plan.route_origin or _place_name(route.origin()) or origin
        if is_last or day.end_offset_s >= route.total_duration_s:
            destination = (
                plan.route_destination
                or _place_name(route.destination())
                or destination
            )
        if day.start_offset_s > 0:
            previous = next((
                candidate for candidate in plan.days
                if candidate.day_index == day.day_index - 1
                and abs(candidate.end_offset_s - day.start_offset_s) <= 60.0
            ), None)
            previous_label = next((
                stop.label.strip()
                for stop in (previous.stops if previous else [])
                if stop.kind is StopKind.OVERNIGHT
                and stop.status is not StopStatus.SKIPPED
                and abs(stop.offset_s - day.start_offset_s) <= 60.0
                and stop.label.strip()
            ), "")
            origin = previous_label or day.start_label or origin or "(onward)"
        if not is_last:
            destination = (
                overnight_label(day.end_offset_s)
                or day.end_label
                or destination
                or "(overnight)"
            )

    drive = _format_drive(day.drive_s())
    span_m = _distance_span_m(plan, day)
    if span_m is not None:
        drive += f" ({_format_miles(span_m)})"

    # -- Progressive disclosure -------------------------------------------
    # ``detail=False`` drops Status and Notes.  That is the whole difference
    # between "where do I get to today" and "exactly what happens when", and
    # keeping it a *column* difference rather than a second format means the
    # two views cannot disagree: same rows, same route offsets, same clock.
    #
    # ⚠️ Two renderers for one plan is exactly the drift that produced the
    # duplicated, weaker `_format_road_trip_plan` in the vacation
    # orchestrator.  See notes/vacation_orchestrator_architecture.md §4.1.
    if not detail:
        return [day.date, leave, origin, destination, drive, finish]

    status = _day_status(plan, day)

    # Notes = the day's own note, then the stops it actually contains.  The
    # stops are the reason the Finish column differs from Leave + Drive, so
    # leaving them out makes the row impossible to check.
    notes = " — ".join(
        part for part in (str(day.notes or "").strip(), _stop_summary(day)) if part
    )
    return [day.date, leave, origin, status, destination, drive, finish, notes]


def _day_status(plan: TripPlan, day: PlanDay) -> str:
    """A day's status, derived from its stops — never stored."""
    if day.end_offset_s <= plan.cursor.offset_s:
        return "done"
    if day.start_offset_s > plan.cursor.offset_s:
        return "planned"
    return "current"


def render_table(plan: TripPlan) -> list[list[str]]:
    """The rendered table as rows, header first.

    ``Date | Leave | From | Status | To | Drive | Finish | Notes``.

    Returned as data rather than a string so a caller can hand it to Gradio, to
    Markdown, or to a chat reply without re-parsing anything.
    """
    header = ["Date", "Leave", "From", "Status", "To", "Drive", "Finish", "Notes"]
    rows = [header]
    last = len(plan.days) - 1
    for index, day in enumerate(plan.days):
        rows.append(_day_row(plan, day, is_last=index == last))
    return rows


#: The overview column set: where you get to, and when.  Deliberately omits
#: Status and Notes so a multi-day drive reads at a glance and the detail is
#: one question away.
SUMMARY_HEADERS = ["Date", "Leave", "From", "To", "Drive", "Arrive"]


def render_summary_rows(plan: TripPlan) -> list[list[str]]:
    """One row per day, without the stop detail. See ``render_table``."""
    rows = [list(SUMMARY_HEADERS)]
    last = len(plan.days) - 1
    for index, day in enumerate(plan.days):
        rows.append(_day_row(plan, day, is_last=index == last, detail=False))
    return rows


def render_summary_table(plan: TripPlan) -> str:
    """The overview as Markdown — the default view of a multi-day drive.

    This is the level a reply should lead with.  "Day 1 drive to here, day 2
    drive to there, day 3 arrive" is a *shape*, and a table says it in five
    columns and one line, where a paragraph has to be read and re-read to be
    compared against the next one.

    It is the same renderer as the detail view with two columns removed, so a
    number cannot be right in one and wrong in the other.
    """
    rows = render_summary_rows(plan)
    if len(rows) <= 1:
        return ""
    return _markdown(rows)


def _markdown(rows: Sequence[Sequence[str]]) -> str:
    """Assemble GFM table rows.  Shared so summary and detail cannot diverge
    on escaping."""
    out = ["| " + " | ".join(rows[0]) + " |",
           "|" + "|".join("---" for _ in rows[0]) + "|"]
    for row in rows[1:]:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def render_markdown_table(plan: TripPlan) -> str:
    """The table as GitHub-flavoured Markdown — the day-by-day detail view.

    Ask for this when the user wants *when* and *where exactly*: it carries
    Status and the Notes column holding the day's stops, which is what makes
    the Finish column checkable against the stops that produced it.
    """
    rows = render_table(plan)
    if not rows:
        return ""
    return _markdown(rows)


def render_paragraph(plan: TripPlan) -> str:
    """A short prose summary, for a chat reply.

    Deliberately derived from the plan rather than written: the numbers here are
    the same numbers the table shows, because both read the same fields.
    """
    if plan.route is None:
        return "No route is attached to this plan yet."

    lines = [
        f"{plan.name}: {plan.route_origin} to {plan.route_destination}.",
        f"About {_format_miles(plan.route.total_distance_m)} "
        f"({plan.route.total_duration_s / 3600.0:.1f}h driving) "
        f"over {len(plan.days)} day(s).",
    ]

    position = plan.position()
    if position is not None:
        lines.append(
            f"You are {_format_miles(plan.remaining_miles())} / "
            f"{plan.remaining_s() / 3600.0:.1f}h from the end."
        )

    ahead = plan.upcoming_stops(limit=3)
    if ahead:
        stops = ", ".join(s.label or s.exit_ref or s.kind.value for s in ahead)
        lines.append(f"Next up: {stops}.")
    if plan.stale_stops():
        lines.append(
            f"{len(plan.stale_stops())} stop(s) behind you still need a status."
        )
    return " ".join(lines)