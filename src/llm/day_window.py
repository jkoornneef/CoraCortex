"""Daily driving-window arithmetic for the road-trip planner.

Pure computation over configuration and a route's remaining duration.  **No
network, no LLM, no state** — which is deliberate: this is the piece that
decides where a day ends, so it must be testable to the minute without asking
anyone's API for permission.

---

## The three parameters

A day has exactly three unknowns:

======================  ====================================================
``start_at``            local time-of-day the wheel starts turning
``wheel_s``             **actual driving time**, excluding every stop
``end_at``              local time-of-day the wheel stops for the day
======================  ====================================================

Any two determine the third, so **the user only ever constrains two**.  This is
the whole design: we do not interrogate, we derive.

======================  ==================  ==============================
User constrains         Derived              Question still worth asking
======================  ==================  ==============================
start + wheel           ``end_at``           *none*
start + end             ``wheel_s``          *none — may not fit*
wheel + end             ``start_at``         *none*
======================  ==================  ==============================

A **named place** ("stop at Disney World") is better than either time, because
geography supplies ``wheel_s`` directly — see
:meth:`DayWindow.from_place_stop`.

---

## ⭐ ``wheel_s`` is wheel time, not elapsed time

``max_drive_hours_per_day`` is the time **actually driving**.  Breaks, meals
and fuel are *on top of it*::

    elapsed = wheel_s + stop_s

So "start at 08:00 and drive 9.5 hours" does **not** end at 17:30.  It ends at
17:30 *plus* every break and meal, and :meth:`DayWindow.derive` returns the
later time.  Conflating the two is the single easiest way to build a schedule
that is quietly an hour short.

## ⭐ Guidelines are soft

``latest_end_drive`` is a **guideline, not a hard stop**.  Every input here
comes from a static road graph with no live traffic, so finishing at 17:15
against a 17:00 guideline is *fine* and must not be reported as a problem.

Overshoot is absorbed silently up to ``end_time_tolerance_min``; beyond that
the day genuinely does not fit and the caller is expected to say so **with
options**, not merely to refuse.  See :meth:`DayWindow.explain`.

## Inflation

``drive_time_inflation_pct`` corrects for the driver being slower than the
map's estimate.  It converts *route* time into *real* driving time, so it
**reduces how far a day reaches** — it never extends the day::

    route_reachable = wheel_s / (inflation_pct / 100)

At 150% with a 9.5h wheel day, the driver covers 6h20m of map time.  This is
correct and routinely surprises people, so it is stated in the config rather
than left implicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Any

__all__ = [
    "DayWindow",
    "DayPlan",
    "StopCost",
    "Effort",
    "EffortAssessment",
    "TimeFormatError",
    "parse_hhmm",
    "format_hhmm",
]


class TimeFormatError(ValueError):
    """A ``"HH:MM"`` field could not be parsed.

    A distinct type so the planner can tell "you typed 7pm" apart from a
    programming error, and re-ask rather than crash.
    """


class Effort(str, Enum):
    """How hard a day's driving is, relative to the driver's own guidance.

    Deliberately a *reporting* scale rather than a pass/fail.  Telling someone
    a 9-hour day is "invalid" when they have driven 9-hour days for years is
    both wrong and useless — the planner's job is to name the trade, not to
    withhold permission.
    """

    COMFORTABLE = "comfortable"
    LONG = "long"
    VERY_LONG = "very_long"
    BEYOND_LIMIT = "beyond_limit"


class EffortAssessment:
    """Which band a day falls into, and what it would take to change bands.

    ⭐ **The driving guidance is not a cap.**  The user's own words: 8 hours is
    comfortable, 9 is fine, 10 is doable but not often, 11 is not.  That is a
    preference ordering, not a validation rule, and a planner that refuses the
    10-hour day loses the user's trust on the days it is *right* to push.

    So this reports, and names the cost of pushing further.  Only
    ``drive_hours_hard_max`` actually refuses.
    """

    __slots__ = ("band", "wheel_s", "drivers", "comfortable_s", "hard_max_s",
                 "note", "options")

    def __init__(
        self,
        band: Effort,
        wheel_s: float,
        drivers: int,
        comfortable_s: float,
        hard_max_s: float,
        note: str = "",
        options: list[str] | None = None,
    ) -> None:
        self.band = band
        self.wheel_s = wheel_s
        self.drivers = drivers
        self.comfortable_s = comfortable_s
        self.hard_max_s = hard_max_s
        self.note = note
        self.options = list(options or [])

    @property
    def is_viable(self) -> bool:
        """False only past the hard ceiling — never merely for being long."""
        return self.band is not Effort.BEYOND_LIMIT

    @property
    def exceeds_guidance(self) -> bool:
        return self.wheel_s > self.comfortable_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band.value,
            "wheel_s": self.wheel_s,
            "wheel_hours": round(self.wheel_s / 3600.0, 2),
            "drivers": self.drivers,
            "comfortable_hours": round(self.comfortable_s / 3600.0, 2),
            "hard_max_hours": round(self.hard_max_s / 3600.0, 2),
            "exceeds_guidance": self.exceeds_guidance,
            "is_viable": self.is_viable,
            "note": self.note,
            "options": list(self.options),
        }

    def __str__(self) -> str:
        return self.note or self.band.value


def assess_effort(
    *,
    config: Any,
    wheel_s: float,
    drivers: int = 1,
) -> EffortAssessment:
    """Classify a day's wheel time into an :class:`Effort` band.

    ``drivers`` is the number of people sharing the wheel, each able to take
    roughly :attr:`~src.config.RoadTripPlannerConfig.extra_driver_hours` more.
    This is why a couple can do a 10-hour day comfortably that one driver could
    only just manage — and why the band is a judgement about the *people*, not
    the road.

    A second driver is not merely a bigger number: they need their own breaks,
    so pairing drivers genuinely reduces fatigue per driver rather than
    halving it.  The hours are modelled; the extra stop is the caller's to
    add (see :meth:`DayWindow.driver_change_stops`).
    """
    comfortable = float(
        getattr(config, "max_drive_hours_per_day", 8.0) or 0.0
    ) * 3600.0
    per_driver = float(getattr(config, "extra_driver_hours", 1.0) or 0.0) * 3600.0
    hard_max = float(getattr(config, "drive_hours_hard_max", 11.0) or 0.0) * 3600.0

    extra_drivers = max(0, int(drivers) - 1)
    step = per_driver
    # Two thresholds between "what you'd rather not do" and "cannot":
    #     comfortable  <=  LONG  <=  VERY_LONG  <=  BEYOND_LIMIT
    #
    # Interpolating LONG proportionally (rather than deriving each band from
    # `extra_driver_hours`) matters: an earlier version computed the middle
    # band from the per-driver step and produced 18h against an 11h hard
    # ceiling, which made BEYOND_LIMIT unreachable — a 12-hour day then
    # reported as merely "very long".
    #
    # Each extra driver widens the ladder, so the same 10 hours reads very
    # differently solo than it does shared.
    span = hard_max - comfortable
    long_ceiling = comfortable + (span * 0.34) + (step * extra_drivers)
    hard_ceiling = hard_max + (step * extra_drivers)

    wheel = float(wheel_s)

    if wheel <= comfortable:
        return EffortAssessment(
            Effort.COMFORTABLE, wheel, drivers, comfortable, hard_ceiling
        )

    if wheel <= long_ceiling:
        return EffortAssessment(
            Effort.LONG,
            wheel,
            drivers,
            comfortable,
            hard_ceiling,
            note=(
                f"{wheel / 3600.0:.1f}h driving — more than your usual "
                f"{comfortable / 3600.0:.0f}h, but a normal long day."
            ),
        )

    # Inclusive of the ceiling: `drive_hours_hard_max: 11` means eleven hours
    # is the limit, not the first hour past it.  Being exactly at the maximum
    # is already the hardest day the configuration permits, so it belongs in
    # VERY_LONG rather than being refused.
    if wheel <= hard_ceiling + 1e-6:
        return EffortAssessment(
            Effort.VERY_LONG,
            wheel,
            drivers,
            comfortable,
            hard_ceiling,
            note=(
                f"{wheel / 3600.0:.1f}h driving is a long one — doable, but "
                f"not one to do often."
            ),
            options=[
                f"Keep it under {long_ceiling / 3600.0:.1f}h and stop for the "
                f"night.",
                "Add a second driver.",
            ],
        )

    return EffortAssessment(
        Effort.BEYOND_LIMIT,
        wheel,
        drivers,
        comfortable,
        hard_ceiling,
        note=(
            f"{wheel / 3600.0:.1f}h driving is past what can be done safely "
            f"with {drivers} driver{'s' if drivers != 1 else ''}."
        ),
        options=[
            f"Split the day — anything over {hard_ceiling / 3600.0:.1f}h "
            f"needs a second day's driving.",
            "Add another driver if the trip allows it.",
        ],
    )


def parse_hhmm(value: str | None) -> time | None:
    """Parse ``"HH:MM"`` (or ``"H:MM"``) into a :class:`datetime.time`.

    Blank or ``None`` means *unconstrained* and returns ``None`` rather than
    raising — an unset guideline is a legitimate configuration, not an error.

    Also accepts ``"7:30"`` and ``"1930"``, because both turn up in speech and
    in typed input.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None

    candidate = raw
    if ":" not in candidate and candidate.isdigit() and len(candidate) in (3, 4):
        # "730" / "1930" -> "7:30" / "19:30"
        candidate = f"{candidate[:-2]}:{candidate[-2:]}"
    if candidate.isdigit():
        candidate = f"{candidate[:-2]}:{candidate[-2:]}" if len(candidate) > 2 else candidate

    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(candidate, fmt).time()
        except ValueError:
            continue
    raise TimeFormatError(f"Cannot parse time-of-day {value!r}; expected 'HH:MM'")


def format_hhmm(value: time | None) -> str:
    """Render a :class:`datetime.time` as ``"HH:MM"``; blank when ``None``."""
    if value is None:
        return ""
    return f"{value.hour:02d}:{value.minute:02d}"


def _to_seconds(value: time | None) -> float | None:
    if value is None:
        return None
    return value.hour * 3600.0 + value.minute * 60.0


def _from_seconds(seconds: float) -> time:
    """Wrap seconds-since-midnight into a :class:`datetime.time`.

    Wraps rather than clamping: an overflow past midnight is a *fact about the
    plan* (``"00:20"`` the next morning) and the caller decides whether to
    flag it.  Clamping to ``23:59`` would turn a real 25-hour day into a
    plausible-looking wrong one.
    """
    wrapped = seconds % 86400.0
    return time(hour=int(wrapped // 3600), minute=int((wrapped % 3600) // 60))


@dataclass(frozen=True)
class StopCost:
    """One planned stop and the wheel time it consumes.

    ``kind`` is free text rather than an enum so callers can pass whatever the
    stop actually is (``"break"``, ``"lunch"``, ``"fuel"``) without this module
    needing to know the stop vocabulary.
    """

    kind: str
    duration_s: float
    label: str = ""

    def __post_init__(self) -> None:
        if self.duration_s < 0:
            object.__setattr__(self, "duration_s", 0.0)


@dataclass
class DayWindow:
    """A proposed driving day, with the arithmetic already done.

    Construct one via :meth:`propose` (all defaults) or :meth:`derive` (the
    user constrained two of the three parameters).  ``end_at`` is always
    populated, because deriving it is this class's entire purpose.

    ``fits`` is the honest bit: it is ``False`` only when the day exceeds the
    guideline *by more than the tolerance*.  A few minutes over is not a
    failure, and reporting it as one would train the user to ignore warnings.
    """

    start_at: time
    wheel_s: float
    end_at: time

    # Stops are kept, not just summed, because "arrive 17:15" is a much less
    # useful thing to show someone than "arrive 17:15, having stopped twice".
    stops: list[StopCost] = field(default_factory=list)

    # True when end_at is at or before the guideline.
    within_guideline: bool = True
    # Minutes past the guideline; 0 when early or on time.
    overshoot_min: float = 0.0
    # True when the day cannot be made to fit, even with mitigation.
    fits: bool = True
    # Human-readable notes, already phrased for display.
    notes: list[str] = field(default_factory=list)
    # What the user could change to make the day fit.  Empty when it fits.
    options: list[str] = field(default_factory=list)

    # -- derived ---------------------------------------------------------

    @property
    def stop_s(self) -> float:
        """Total wheel time NOT driving."""
        return sum(stop.duration_s for stop in self.stops)

    @property
    def elapsed_s(self) -> float:
        """start_at → end_at.  ``wheel_s + stop_s`` plus any rounding."""
        seconds = _to_seconds(self.start_at) or 0.0
        return (_to_seconds(self.end_at) or 0.0) - seconds + (
            86400.0 if (_to_seconds(self.end_at) or 0.0) < seconds else 0.0
        )

    @property
    def route_reachable_s(self) -> float:
        """Route-native seconds this day's wheel time covers, before inflation.

        Set by :meth:`derive` / :meth:`propose` from the configured
        ``drive_time_inflation_pct``; stored rather than recomputed so the
        figure shown matches the figure the day was built from.
        """
        return self._route_reachable_s

    _route_reachable_s: float = 0.0

    @property
    def drive_hours(self) -> float:
        return self.wheel_s / 3600.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_at": format_hhmm(self.start_at),
            "end_at": format_hhmm(self.end_at),
            "wheel_s": self.wheel_s,
            "stop_s": self.stop_s,
            "elapsed_s": self.elapsed_s,
            "drive_hours": round(self.drive_hours, 3),
            "route_reachable_s": self.route_reachable_s,
            "stops": [
                {
                    "kind": s.kind,
                    "duration_s": s.duration_s,
                    "label": s.label,
                }
                for s in self.stops
            ],
            "within_guideline": self.within_guideline,
            "overshoot_min": round(self.overshoot_min, 1),
            "fits": self.fits,
            "notes": list(self.notes),
            "options": list(self.options),
        }

    # -- construction ----------------------------------------------------

    @classmethod
    def derive(
        cls,
        *,
        config: Any,
        wheel_s: float | None = None,
        start_at: str | time | None = None,
        end_at: str | time | None = None,
        stops: list[StopCost] | None = None,
    ) -> "DayWindow":
        """Build a day from **two** of the three parameters.

        Exactly two of ``wheel_s`` / ``start_at`` / ``end_at`` should be given;
        the third is derived.  Supplying all three is allowed and the
        inconsistency is reported rather than silently resolved, because
        "I want to start at 8, drive 9.5 hours and be done by 5" is a real
        thing to type and deserves an answer, not a guess about which one
        mattered.

        Returns a window whose ``fits``/``options`` say whether the day works.
        """
        start = _coerce_time(start_at, config.earliest_on_road, "start_at")
        finish = _coerce_time(end_at, None, "end_at")
        stops = list(stops or [])
        stop_total = sum(s.duration_s for s in stops)

        given = sum(
            1 for v in (wheel_s, start_at, end_at) if v is not None
        )
        if given < 2:
            raise ValueError(
                "DayWindow.derive needs at least two of "
                "wheel_s / start_at / end_at; the third is derived."
            )

        # ``start`` is resolved from config as a fallback, which is right for
        # propose() but wrong here: with wheel_s AND end_at both supplied, an
        # omitted start_at means "derive it", not "use earliest_on_road".
        # So the decision keys off the RAW argument, not the resolved value.
        start_was_given = start_at is not None

        # -- derive whichever one is missing ----------------------------
        notes: list[str] = []
        conflicts: list[str] = []

        if wheel_s is None:
            # start + end -> how much of the gap is actually driving?
            assert start is not None and finish is not None
            wheel_s = max(0.0, _span_s(start, finish) - stop_total)
            notes.append(
                f"Driving {wheel_s / 3600:.1f}h inside a "
                f"{_span_s(start, finish) / 3600:.1f}h day."
            )

        assert wheel_s is not None

        if not start_was_given and finish is not None:
            # wheel + end -> back-compute the departure.
            start = _from_seconds(_to_seconds(finish) - (wheel_s + stop_total))
            notes.append(
                f"Leaving at {format_hhmm(start)} to finish by "
                f"{format_hhmm(finish)}."
            )

        assert start is not None

        computed_end = _from_seconds(_to_seconds(start) + wheel_s + stop_total)

        # -- all three given: does the stated end actually match? -------
        if finish is not None and finish != computed_end:
            stated_span = _span_s(start, finish)
            actual_span = wheel_s + stop_total
            delta_min = abs(stated_span - actual_span) / 60.0
            conflicts.append(
                f"Starting {format_hhmm(start)} and driving "
                f"{wheel_s / 3600:.1f}h"
                + (f" with {len(stops)} stop(s)" if stops else "")
                + f" ends at {format_hhmm(computed_end)}, not "
                f"{format_hhmm(finish)}."
            )
            if delta_min > 1.0:
                notes.append(
                    f"The stated finish is {delta_min:.0f} minutes from what "
                    f"those figures produce."
                )

        # -- guideline check (soft) --------------------------------------
        guideline = parse_hhmm(getattr(config, "latest_end_drive", "") or "")
        tolerance_s = float(
            getattr(config, "end_time_tolerance_min", 0.0) or 0.0
        ) * 60.0

        overshoot_s = 0.0
        within = True
        if guideline is not None:
            # A guideline is an ABSOLUTE time-of-day, not a span.  Ending at
            # 12:00 against a 17:00 guideline is early, not 19 hours late —
            # so this must be a plain subtraction, never the wrapping
            # _span_s() used for day spans.
            #
            # Only a genuine overnight overrun (end past midnight against an
            # evening guideline) needs the wrap, and then it is the day's
            # elapsed time that has run long, not the clock position.
            delta = _to_seconds(computed_end) - _to_seconds(guideline)
            if delta > 43200.0:
                # More than half a day past means we crossed midnight.
                delta -= 86400.0
            overshoot_s = delta
            if overshoot_s > tolerance_s:
                within = False

        window = cls(
            start_at=start,
            wheel_s=float(wheel_s),
            end_at=computed_end,
            stops=stops,
            within_guideline=within,
            overshoot_min=max(0.0, overshoot_s) / 60.0,
            notes=notes,
            _route_reachable_s=float(wheel_s)
            / (float(getattr(config, "drive_time_inflation_pct", 100.0) or 100.0) / 100.0),
        )

        if conflicts:
            window.notes.extend(conflicts)
        if not within:
            window.fits = False
            window.options = _mitigations(window, config, guideline)
            window.notes.append(
                f"That runs about {window.overshoot_min:.0f} minutes past the "
                f"{format_hhmm(guideline)} guideline."
            )

        return window

    @classmethod
    def propose(cls, *, config: Any, stops: list[StopCost] | None = None) -> "DayWindow":
        """The default day: config's window and wheel time, nothing asked.

        This is what gets offered.  The user corrects it or accepts it, so the
        happy path involves no questions at all.
        """
        return cls.derive(
            config=config,
            wheel_s=float(
                getattr(config, "max_drive_hours_per_day", 8.0) or 0.0
            )
            * 3600.0,
            start_at=getattr(config, "earliest_on_road", "") or "",
            stops=stops,
        )

    # -- effort ----------------------------------------------------------

    def assess(
        self,
        *,
        config: Any,
        drivers: int = 1,
    ) -> EffortAssessment:
        """Classify this day's driving effort.

        Reported, never enforced — the user's guidance is a preference
        ordering, and only ``drive_hours_hard_max`` actually refuses.
        """
        return assess_effort(config=config, wheel_s=self.wheel_s, drivers=drivers)

    def driver_change_stops(
        self,
        *,
        config: Any,
        drivers: int = 1,
        interval_s: float = 7200.0,
    ) -> list[StopCost]:
        """Stops needed *because* there are multiple drivers.

        A second driver is not just extra hours — they need their own breaks,
        or the relief is worthless.  Callers add these to the stop list so the
        longer day the extra driver makes possible is actually survivable.
        """
        if drivers <= 1:
            return []
        # Below roughly three intervals there is no fatigue problem worth
        # solving: a two-hour day does not need a driver swap, and planning one
        # would add a stop the driver would never actually take.
        if self.wheel_s < interval_s * 3:
            return []

        count = int(self.wheel_s // interval_s)
        if count <= 0:
            return []
        swap = float(getattr(config, "break_duration_min", 15.0) or 15.0) * 60.0
        return [
            StopCost("driver_change", swap, label=f"driver change {i + 1}")
            for i in range(count)
        ]

    # -- push / ease -----------------------------------------------------

    def push(
        self,
        *,
        config: Any,
        wheel_s: float | None = None,
        drivers: int = 1,
    ) -> "DayWindow":
        """Drive further into the day, paying for it out of the stops.

        ⭐ **The window is fixed, so pushing is a redistribution.**  Given
        ``end_at`` and ``start_at`` the window is already spoken for::

            window = wheel_s + stop_s

        Asking for more wheel time therefore *shortens the stops* — there is
        nowhere else for the time to come from.  That is the real cost of
        "push it", and it is exactly what
        :attr:`~src.config.RoadTripPlannerConfig.min_slack_hours` guards.

        Three ceilings, in the order they bind:

        1. ``min_slack_hours`` — you may not squeeze the day below this much
           stop time.  Exceeding it is *reported*, not silently accepted,
           because a day with no breaks is worse than a shorter one.
        2. ``drive_hours_hard_max`` (scaled by drivers) — beyond this the day
           is refused with options.
        3. The window itself — there is only so much of it.

        If the requested ``wheel_s`` cannot be reached without breaching (1),
        this returns the best achievable day rather than the requested one,
        with the shortfall explained in ``notes``.
        """
        if wheel_s is None:
            # No target given: push as far as the stops allow.
            floor_slack = float(
                getattr(config, "min_slack_hours", 0.0) or 0.0
            ) * 3600.0
            wheel_s = self.elapsed_s - floor_slack

        target = float(wheel_s)
        floor_slack = float(getattr(config, "min_slack_hours", 0.0) or 0.0) * 3600.0
        max_wheel = self.elapsed_s - floor_slack

        notes: list[str] = []
        requested = float(wheel_s)
        if requested > max_wheel:
            notes.append(
                f"Asked for {requested / 3600.0:.1f}h driving but can only "
                f"reach {max_wheel / 3600.0:.1f}h — that leaves "
                f"{floor_slack / 3600.0:.1f}h stopped, and going below that "
                f"is worse than stopping short."
            )
            target = max_wheel

        # Rescale the stops down to fit the extra driving.
        remaining = max(0.0, self.elapsed_s - target)
        if self.stop_s > 0:
            scale = remaining / self.stop_s
            squeezed = [
                StopCost(s.kind, s.duration_s * scale, s.label)
                for s in self.stops
            ]
        else:
            squeezed = []

        pushed = DayWindow.derive(
            config=config,
            wheel_s=target,
            start_at=format_hhmm(self.start_at),
            stops=squeezed,
        )
        pushed.notes.extend(notes)
        pushed.notes.extend(self.assess(config=config, drivers=drivers).options)

        assessment = pushed.assess(config=config, drivers=drivers)
        if assessment.note:
            pushed.notes.append(assessment.note)
        if not assessment.is_viable:
            pushed.fits = False
            pushed.options = assessment.options
        return pushed

    def ease(
        self,
        *,
        config: Any,
        extra_stops: list[StopCost] | None = None,
        target_stop_s: float | None = None,
    ) -> "DayWindow":
        """Spread the day's slack over longer stops, or drive less.

        "Take it easy" spends the window's spare capacity on comfort rather
        than on distance:

        * **Room in the window** — the stops get longer.  8h driving with 2h of
          breaks becoming 8h with 3h of breaks inside the same 13h window:
          08:00 → 19:00, which still fits.  The day ends *later* only because
          the extra hour is genuinely spent stopped, not because the guideline
          was pushed.
        * **No room** — the only way to ease off is to **drive less**, per the
          decision that a short day beats a day with no room to spare.

        ``target_stop_s`` says how much stop time to aim for.  Without it the
        stops are stretched to fill everything up to ``latest_end_drive``,
        which is rarely what "take it easy" means — pass it explicitly to keep
        the end time where it was.
        """
        if extra_stops:
            return DayWindow.derive(
                config=config,
                wheel_s=self.wheel_s,
                start_at=format_hhmm(self.start_at),
                stops=self.stops + list(extra_stops),
            )

        guideline = parse_hhmm(getattr(config, "latest_end_drive", "") or "")

        # How much room is left between now and the guideline?
        room = 0.0
        if guideline is not None:
            room = _to_seconds(guideline) - _to_seconds(self.end_at)
            if room < -43200.0:
                room += 86400.0
            room = max(0.0, room)

        # Never absorb more than was asked for, and never past the guideline.
        wanted = room if target_stop_s is None else min(target_stop_s, room)
        if wanted <= self.stop_s:
            # The window is already as relaxed as it allows — ease off the
            # driving instead.
            return DayWindow.derive(
                config=config,
                wheel_s=max(0.0, self.wheel_s - 1800.0),
                start_at=format_hhmm(self.start_at),
                stops=self.stops,
            )

        scale = wanted / self.stop_s if self.stop_s else 1.0
        roomier = [
            StopCost(s.kind, s.duration_s * scale, s.label)
            for s in self.stops
        ]
        return DayWindow.derive(
            config=config,
            wheel_s=self.wheel_s,
            start_at=format_hhmm(self.start_at),
            stops=roomier,
        )

    @classmethod
    def from_place_stop(
        cls,
        *,
        config: Any,
        start_at: str | time,
        place_offset_s: float,
        route_remaining_s: float | None = None,
        stops: list[StopCost] | None = None,
    ) -> "DayWindow":
        """Build a day that ends at a named place.

        Geography supplies the wheel time, so this needs only ``start_at``:

            "Stopping at Disney World"  ->  wheel_s derived from the route
            -> the only thing left to ask is whether the start time works

        ``place_offset_s`` is route-native seconds from the *current cursor* to
        the place.  ``route_remaining_s`` is the total remaining route; when the
        place is short of the destination the day ends early and the remainder
        is left for tomorrow rather than being driven into the night.
        """
        inflation = (
            float(getattr(config, "drive_time_inflation_pct", 100.0) or 100.0)
            / 100.0
        )
        wheel_s = float(place_offset_s) * inflation

        window = cls.derive(
            config=config,
            wheel_s=wheel_s,
            start_at=start_at,
            stops=stops,
        )

        if route_remaining_s is not None and place_offset_s < route_remaining_s:
            short_by = (route_remaining_s - place_offset_s) * inflation
            window.notes.append(
                f"That leaves {(short_by / 3600.0):.1f}h of driving to the "
                f"destination for another day."
            )
        return window

    def push_past(
        self,
        *,
        config: Any,
        route: Any,
        lat: float,
        lon: float,
        beyond_s: float = 0.0,
        drivers: int = 1,
        max_detour_m: float | None = 25_000.0,
    ) -> "DayWindow | None":
        """Drive at least far enough to pass a named place, then stop.

        ⭐ **This is positional, not pace.**  "Push past Atlanta so we're not in
        morning rush hour" is a *floor* on how far the day must reach, not a
        request for more driving — the whole point is to cover a specific piece
        of geography.  The mirror of :meth:`from_place_stop`, which is a
        *ceiling*.

        The required wheel time is the place's offset plus *beyond_s* plus the
        day's stops, so the traveller ends up clear of the place rather than
        stopped at it.

        ``route`` must expose ``offset_of(lat, lon, max_detour_m=...)`` — that
        is :meth:`src.llm.routing.Route.offset_of`.  Returns ``None`` when the
        place cannot be located on the route, because "I could not find Atlanta
        on this route" is a real answer and guessing an offset would silently
        plan the wrong day — a coordinate 500 km off the route snaps to the
        nearest *end*, which reads as a confident, entirely wrong number.
        """
        place_offset = route.offset_of(lat, lon, max_detour_m=max_detour_m)
        if place_offset is None:
            return None

        target = float(place_offset) + float(beyond_s) + self.stop_s
        pushed = self.push(config=config, wheel_s=target, drivers=drivers)
        pushed.notes.append(
            f"Driving past the point {beyond_s / 60.0:.0f} min further than "
            f"the {place_offset / 3600.0:.1f}h mark."
            if beyond_s
            else f"Ending clear of the {place_offset / 3600.0:.1f}h mark."
        )
        return pushed

    # -- reporting -------------------------------------------------------

    def explain(self) -> str:
        """One line a human can act on.  Never just says 'infeasible'."""
        if self.fits:
            stops = f" with {len(self.stops)} stop(s)" if self.stops else ""
            return (
                f"{format_hhmm(self.start_at)}–{format_hhmm(self.end_at)}, "
                f"{self.drive_hours:.1f}h driving{stops}."
            )
        parts = ["That day doesn't fit as specified."]
        parts.extend(f"  - {o}" for o in self.options)
        return "\n".join(parts)

    @property
    def summary(self) -> str:
        return self.explain()


def _coerce_time(
    value: str | time | None,
    fallback: str | None,
    field_name: str,
) -> time | None:
    """Resolve an explicit value, else the config default, else ``None``."""
    if value is None:
        return parse_hhmm(fallback)
    if isinstance(value, time):
        return value
    return parse_hhmm(value)


def _span_s(start: time, end: time) -> float:
    """Seconds from ``start`` to ``end``, wrapping past midnight.

    A day that ends at 00:20 after starting at 23:00 is 80 minutes, not
    -1,380 — the planner is routinely asked about overnight drives.
    """
    a = _to_seconds(start) or 0.0
    b = _to_seconds(end) or 0.0
    span = b - a
    if span < 0:
        span += 86400.0
    return span


def _mitigations(
    window: "DayWindow",
    config: Any,
    guideline: time | None,
) -> list[str]:
    """Concrete ways to make an over-long day fit.

    Ordered cheapest-first — dropping a sit-down meal is a far smaller ask than
    driving less, and the user should see the easy option first.  Each is
    phrased as an offer, because the alternative is refusing a request that
    might be perfectly reasonable.
    """
    options: list[str] = []
    over_s = window.overshoot_min * 60.0

    meals = getattr(config, "meals", None)
    if meals is not None and window.stops:
        sitdown = getattr(meals, "lunch_sitdown_min", 0.0) * 60.0
        if sitdown and sitdown <= over_s:
            fast = getattr(meals, "lunch_fast_min", 0.0)
            saved = (sitdown - fast * 60.0) / 60.0
            options.append(
                f"Make lunch a fast-food stop instead — saves about "
                f"{saved:.0f} minutes."
            )

    for stop in window.stops:
        if stop.kind == "break" and stop.duration_s <= over_s:
            options.append(
                f"Shorten the {stop.label or 'break'} to 5 minutes "
                f"(saves {(stop.duration_s - 300) / 60.0:.0f})."
            )
            break

    drive_cut_h = over_s / 3600.0
    if drive_cut_h >= 0.25:
        reduced = max(0.0, window.wheel_s - over_s)
        options.append(
            f"Drive about {reduced / 3600.0:.1f}h instead and reach the "
            f"stop tomorrow."
        )

    start = getattr(config, "earliest_on_road", "") or ""
    if start and over_s >= 900:
        proposed = _from_seconds(_to_seconds(parse_hhmm(start) or time(8, 0)) - over_s)
        # Don't propose a departure before 05:00.  Shifting a 07:00 start to
        # 03:00 is arithmetically valid and practically useless advice, and it
        # buries the better options (eat earlier, drive less) beneath it.
        if proposed.hour >= 5:
            options.append(
                f"Leave at {format_hhmm(proposed)} instead — "
                f"{over_s / 3600.0:.1f}h earlier on the road."
            )

    if not options:
        options.append(
            "This one genuinely does not fit — the deadline and the distance "
            "can't both be met."
        )
    return options
