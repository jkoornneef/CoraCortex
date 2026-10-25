"""Stops for a drive: find the meals first, then fit the breaks around them.

The model this implements
------------------------
Breaks used to be placed on a lattice of intervals — every
``break_every_hours`` of driving — with no reference to the clock.  Meals were
never placed at all: :class:`~src.llm.trip_plan.MealSlot` and
:class:`~src.config.MealTimes` existed, with six configured durations, and
nothing read them.

So a six-hour drive leaving at 08:00 got breaks at 10:30 and 13:00 and **no
lunch at all**, on a day whose whole purpose was the twelve-thirty meal.

The correction, in the traveller's own framing:

    A 6 hour drive, leaving at 8:00am, is 4 hours in at 12:00 — lunch time.
    You'll plan a lunch at 12:00 regardless of whether it's a 1 day or a
    12 day drive.

## Venues first, breaks second — and that ordering is the whole design

The first draft computed the ideal break lattice, then looked for places near
it.  That is backwards, and the user is who corrected it:

    You need to find a venue and then plan the stops — a venue might be at
    12:10 or 12:30 and that may change your other morning (and afternoon)
    break times. If you have to have a 1:00 lunch, then you may only need 1
    rest before dinner. If you have a 12:00 lunch I may need 2.

A meal is a **place you must be at**, and the only places that exist are the
ones in the corpus.  A rest break is a pause that can happen almost anywhere.
So the meal fixes the shape of the day and the breaks are what fit around it —
not the other way round.  Get this backwards and you produce a tidy lattice
with no lunch on it.

## Windows, not instants

A meal is a *window*, not a time:

* lunch starts between :data:`LUNCH_WINDOW_S`;
* dinner starts between :data:`DINNER_WINDOW_S`.

Within its window a meal slides to wherever a real venue is, because *"there
should be some sort of venue within a hour driving time"*.  If nothing is
reachable the meal is **dropped**, not scheduled at an ideal time with nothing
attached — a lunch stop at 12:00 that names nowhere to eat is worse than no
lunch stop, because it occupies the clock without offering a choice.

## What this is not

A lattice is a **suggestion**, never a constraint, exactly as
``routing.break_every_hours`` documents.  Nothing here refuses a trip; a
traveller who wants to push through can, and the day is reported longer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

#: When lunch may start, as seconds past midnight.
#:
#: ⚠️ A window, not a point.  Hungry at 11:45 or at 13:00 is normal, and
#: pinning lunch to 12:00 would either contradict the traveller or put a stop
#: in the middle of a meeting.
LUNCH_WINDOW_S: tuple[int, int] = (12 * 3600, 13 * 3600)

#: When dinner may start.
#:
#: ⚠️ No breakfast.  The traveller is assumed to have eaten before setting off,
#: an explicit instruction: *"We assume they had breakfast before they
#: started."*  A fifteen-minute stop at 07:15 for a meal already eaten is a
#: stop that exists only to satisfy the planner.
DINNER_WINDOW_S: tuple[int, int] = (17 * 3600, 19 * 3600)

#: The least driving that earns a break.  Below this the stop costs more than
#: it restores — the user's figure, and the reason a short hop gets nothing:
#: *"1.5 hours driving time before break, any less is distracting."*
MIN_DRIVE_BEFORE_BREAK_S: float = 1.5 * 3600.0

#: How far off its window a meal may be pushed to reach a real venue.
#:
#: One hour of driving, per *"there should be some sort of venue within an
#: hour driving time"*.  Beyond that the meal has become a different meal at a
#: different time of day, and the window would be fiction.
MEAL_SLIDE_S: float = 3600.0

#: How far from an ideal break point to look for an exit.  Matches
#: ``_exit_near``'s default; generous because the corpus is sparse.
BREAK_SNAP_WINDOW_S: float = 5400.0


@dataclass
class ProposedStop:
    """One stop the day calls for, and whatever place was found for it."""

    offset_s: float
    clock: str
    #: ``"meal"`` or ``"rest"``.
    kind: str
    dwell_s: int
    #: "lunch" / "dinner"; empty for a plain break.
    meal: str = ""
    #: True when this stop also discharges the periodic-break obligation.
    serves_break: bool = False
    name: str = ""
    exit_ref: str = ""
    exit_url: str = ""
    #: Seconds between the ideal point and the place actually chosen.  The
    #: user calls this sliding; keeping it lets the log show it.
    slide_s: float = 0.0
    #: Why there is no place, when there isn't one.  Never guessed.
    no_place_reason: str = ""
    #: Cost of reaching the venue, seconds — the plan §5 ladder via
    #: :func:`src.llm.route_places.estimate_detour_s`, as carried on the
    #: venue finder's dict. ``None`` = not costed, never 0.
    detour_s: int | None = None

    @property
    def found(self) -> bool:
        return bool(self.name)

    def label(self) -> str:
        if not self.found:
            return f"{self._role()} at {self.clock}"
        bits = [self.name]
        if self.exit_ref:
            bits.append(f"exit {self.exit_ref}")
        return " — ".join(bits)

    def _role(self) -> str:
        if self.kind == "meal":
            return f"{self.meal.capitalize()} break" if self.meal else "Meal"
        return "Break"


@dataclass
class MealRequest:
    """What the caller is being asked to find for one meal.

    A plain value rather than three positional arguments, because the finder is
    a callback and the call site is read by people debugging a bad suggestion.
    """

    meal: str
    #: Earliest acceptable offset from departure, in seconds.
    earliest_offset_s: float
    #: Latest acceptable offset.
    latest_offset_s: float
    #: What a caller should do if nothing is reachable.
    fallback: str = "drop"


#: The signature a venue finder must satisfy.  Returns a dict with at least
#: ``offset_s`` and ``name``, optionally ``exit_ref``, ``exit_url``, ``slide_s``;
#: or ``None`` when nothing is reachable.
VenueFinder = Callable[[MealRequest], "dict[str, Any] | None"]


def _clock(depart_s: float, offset_s: float) -> str:
    """``HH:MM`` for *offset_s* after a departure at *depart_s* past midnight.

    Wraps rather than producing "25:10": someone leaving at 22:00 reaches a
    legitimate 01:30, and an hour field of 25 is not a time anyone reads.
    """
    total = (int(depart_s) + int(offset_s)) % 86400
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}"


def _breaks_in(gap_s: float, interval_s: float, min_drive_s: float) -> int:
    """How many plain breaks a gap of *gap_s* needs.

    ⚠️ ``ceil``, and the reason is that a break at the far end is not a break.

    The first draft used ``round``, and it silently disagreed with
    ``routing.suggest_breaks`` on every drive — the router places breaks at
    ``interval, 2*interval, ...`` while ``boundary < finish``, so a 4.74 hour
    drive at a 2.5 hour cadence gets **one** break (2.5h in; 5.0h would be
    past the end).  Rounding 4.74/2.5 = 1.9 gives two, and the day's arrival
    moved by fifteen minutes for a stop that does not exist.

    ``ceil`` matches the router exactly: one break per completed interval, and
    the tail of the gap — the stretch most likely to run into the meal the
    driver is looking forward to — is covered.

    The remaining rules are the user's:

    * a gap under ``min_drive_s`` earns nothing, because *"1.5 hours driving
      time before break, any less is distracting"*;
    * and no stretch between two breaks may be shorter than that either, which
      is what stops rounding-up from producing a stop twenty minutes after a
      meal.
    """
    if gap_s < min_drive_s or interval_s <= 0:
        return 0
    count = int(gap_s // interval_s)
    # A gap that rounds to nothing still gets one break when it clears the
    # minimum, because otherwise a 1.6 hour gap — long enough to be tiring —
    # would be driven end to end.
    if count == 0 and gap_s >= min_drive_s:
        count = 1
    while count > 1 and gap_s / count < min_drive_s:
        count -= 1
    return count


def plan_day(
    *,
    depart_s: float,
    drive_s: float,
    interval_s: float,
    break_dwell_s: int,
    meal_dwell: dict[str, int] | None = None,
    find_venue: VenueFinder | None = None,
    lunch_window_s: tuple[int, int] = LUNCH_WINDOW_S,
    dinner_window_s: tuple[int, int] = DINNER_WINDOW_S,
    min_drive_s: float = MIN_DRIVE_BEFORE_BREAK_S,
) -> list[ProposedStop]:
    """The stops one day's drive calls for, in order.

    ``depart_s`` is seconds past midnight and ``drive_s`` the day's driving
    time, so every meal can be placed on the clock rather than on a fraction.

    ``find_venue`` is called once per meal with a :class:`MealRequest`.  It is
    what makes this venue-first: the meal's offset comes back from the corpus,
    and only then are the surrounding gaps measured and filled.

    Returns stops sorted by offset.  A meal with no reachable venue is absent
    entirely — see the module docstring for why it is not scheduled at an ideal
    time with nothing attached.
    """
    meal_dwell = meal_dwell or {}
    end_s = max(0.0, float(drive_s))
    depart_s = float(depart_s)

    # ── Meals: resolve each to a real venue before anything else ─────────
    anchors: list[ProposedStop] = []
    for meal, window in (("lunch", lunch_window_s), ("dinner", dinner_window_s)):
        if find_venue is None:
            continue
        earliest = float(window[0]) - depart_s
        latest = float(window[1]) - depart_s
        # A window entirely outside the drive cannot happen — nobody lunches at
        # 4am on a two-hour commute they finish at 6am.
        if latest <= 0 or earliest >= end_s:
            continue

        request = MealRequest(
            meal=meal,
            earliest_offset_s=max(0.0, earliest),
            latest_offset_s=min(end_s, latest),
        )
        try:
            found = find_venue(request)
        except Exception as exc:  # noqa: BLE001 — a missing stop is not a failure
            logger.info("stop lattice: %s venue search failed: %s", meal, exc)
            found = None

        if not found or not found.get("name"):
            logger.info(
                "stop lattice: no %s venue reachable — the meal is dropped "
                "rather than scheduled with nowhere to eat", meal,
            )
            continue

        offset = float(found.get("offset_s", earliest))
        offset = max(0.0, min(end_s, offset))
        anchors.append(ProposedStop(
            offset_s=offset,
            clock=_clock(depart_s, offset),
            kind="meal",
            dwell_s=int(meal_dwell.get(meal, 0) or break_dwell_s),
            meal=meal,
            # A lunch break IS a rest stop.  Emitting both would put a
            # five-minute stop twenty minutes after lunch.
            serves_break=True,
            name=str(found["name"]).strip(),
            exit_ref=str(found.get("exit_ref") or ""),
            exit_url=str(found.get("exit_url") or ""),
            slide_s=float(found.get("slide_s", 0.0) or 0.0),
            detour_s=(
                int(found["detour_s"])
                if found.get("detour_s") is not None else None
            ),
        ))

    anchors.sort(key=lambda p: p.offset_s)

    # ── Breaks: fill whatever gaps the meals left behind ─────────────────
    stops: list[ProposedStop] = []
    cursor = 0.0
    for anchor in anchors:
        stops.extend(_fill_gap(
            cursor, anchor.offset_s, depart_s, interval_s,
            break_dwell_s, min_drive_s,
        ))
        stops.append(anchor)
        cursor = anchor.offset_s
        # ⚠️ After eating, the driver is not yet driving.  The gap that follows
        # a meal is measured from the *end* of the stop, not its start, so a
        # 45-minute lunch does not look like 45 minutes of driving already done.
        # Without this, a 12:30 lunch on a 6.2h drive produced a "break" at
        # 13:21 — ninety minutes after eating, for a fifteen-minute pause, on a
        # day whose only real fault was that the numbers were counted from the
        # wrong end.
        cursor = anchor.offset_s + anchor.dwell_s
    stops.extend(_fill_gap(
        cursor, end_s, depart_s, interval_s, break_dwell_s, min_drive_s,
    ))

    stops.sort(key=lambda p: p.offset_s)
    return stops


def plan_breaks_in_gaps(
    *,
    depart_s: float,
    drive_s: float,
    interval_s: float,
    break_dwell_s: int,
    meal_anchors: Sequence[tuple[float, float]],
    fixed_breaks: Sequence[tuple[float, float]] = (),
    min_drive_s: float = MIN_DRIVE_BEFORE_BREAK_S,
) -> list[ProposedStop]:
    """Replan automatic breaks around fixed meals and user-moved breaks.

    Anchor offsets are relative to the start of this day's route window.
    Meal anchors carry their dwell; fixed breaks are preserved by the caller
    and included here only to partition fatigue gaps.
    """
    end_s = max(0.0, float(drive_s))
    anchors = [
        (float(offset_s), float(dwell_s))
        for offset_s, dwell_s in (*meal_anchors, *fixed_breaks)
    ]
    if any(offset_s < 0 or offset_s > end_s for offset_s, _ in anchors):
        raise ValueError("stop anchor falls outside the day's route window")
    anchors.sort(key=lambda anchor: anchor[0])

    stops: list[ProposedStop] = []
    cursor = 0.0
    for offset_s, dwell_s in anchors:
        stops.extend(_fill_gap(
            cursor, offset_s, float(depart_s), float(interval_s),
            int(break_dwell_s), float(min_drive_s),
        ))
        cursor = offset_s + dwell_s
    stops.extend(_fill_gap(
        cursor, end_s, float(depart_s), float(interval_s),
        int(break_dwell_s), float(min_drive_s),
    ))
    return stops


def _fill_gap(
    from_s: float, to_s: float, depart_s: float, interval_s: float,
    break_dwell_s: int, min_drive_s: float,
) -> list[ProposedStop]:
    """Plain breaks spread across one gap between two fixed points.

    Spread evenly rather than at multiples of the interval from the gap's
    start: when rounding adds a break, interval-multiple placement leaves the
    tail of the gap unpoliced, which is the stretch most likely to run into the
    meal the driver is looking forward to.
    """
    gap = float(to_s) - float(from_s)
    count = _breaks_in(gap, interval_s, min_drive_s)
    out: list[ProposedStop] = []
    for i in range(count):
        offset = from_s + gap * (i + 1) / (count + 1)
        out.append(ProposedStop(
            offset_s=offset,
            clock=_clock(depart_s, offset),
            kind="rest",
            dwell_s=int(break_dwell_s),
            serves_break=True,
        ))
    return out