"""Where to stop on a drive, ranked against real exits — on demand.

Why this exists
---------------
``road_trip_planner._rank_places_near_day`` ranks hotels, attractions and
restaurants, but it only ever ran at the **overnight boundary** of a
multi-day plan::

    if not self._llm_call or len(days) < 2:
        return  # a one-day plan has no overnight boundary to rank around
    for index, day in enumerate(days[:-1]):
        ...

So a single-day drive ranked nothing.  That is right for *lodging* — you only
need somewhere to sleep if you are not going home — and wrong for the other
two.

The user's correction, which is the reason this module exists:

    A 6 hour drive, leaving at 8:00am, is 4 hours in at 12:00 — lunch time.
    You'll plan a lunch at 12:00 regardless of whether it's a 1 day or a
    12 day drive.

Food and attractions are anchored to **a point in the day**, not to an
overnight.  The distinction that matters is *time of day*, and a one-day trip
has a time of day exactly as much as a twelve-day one.  Gating lunch on an
overnight is a category error: it confuses "where do I sleep" with "where do I
eat", and only the first needs a night.

Hotels are the opposite case, and the user was careful to say so: driving to a
cruise pier and back needs no hotel, driving to one and staying does.  So
lodging is offered at the **arrival point** — the end of the last day, which
for a one-day trip *is* the destination — and offered as advice, never as a
booking.

## On demand, not at plan time
-----------------------------
The existing ranking runs during planning, which costs three LLM calls per
plan.  Doing that for every one-day drive would add ~18 seconds to every plan
to answer a question nobody asked.  Here it runs when the user *asks* — "where
can I eat?" — so the cost is paid only for the question, and a one-day plan is
no slower than a twelve-day one.

## Nothing is invented
---------------------
Every candidate comes from :func:`candidates_for`, which reads the exit
corpus, and the model is only permitted to *order and explain* names it was
handed — ``apply_ranking`` drops any pick not in the candidate list.  The
exclusions the traveller has already given ("no fish") are read once and
applied to every category, so a rejection is honoured rather than stored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

from src.llm.place_ranking import (
    CATEGORY_LABELS,
    apply_ranking,
    build_ranking_prompt,
    candidates_for,
)

logger = logging.getLogger(__name__)

#: Corpus categories, in the order a traveller tends to want them.
#: Plan D1 (step 6): ``restArea`` joins the anchor flow (bathroom breaks
#: are the most common real request); ``lodging`` stays last because it is
#: the only one that is sometimes irrelevant. ``attraction`` and ``park``
#: are deliberately absent — attractions are on-request only (they wreck
#: timing in a default shortlist), parks only when children are in the
#: trip (no restrooms at most playgrounds).
CATEGORIES: tuple[str, ...] = ("food", "restArea", "lodging")

#: Where in the day each category is wanted, as a fraction of the driving day
#: that has elapsed when you would arrive there.
#:
#: ⚠️ These are *anchors for the search*, not scheduled times.  The plugin
#: offers advice at a real exit; it does not decide the traveller stops. A stop
#: only becomes part of the itinerary when the traveller picks it.
#:
#: Lunch at 0.5 of the drive and dinner at 0.85 are the user's own framing:
#: leave at 08:00, drive six hours, and you are four hours in at noon.  The
#: numbers are deliberately coarse — an exit within :data:`ANCHOR_TOLERANCE`
#: either side is accepted, so the exact figure does not have to be right.
ANCHOR_FRACTIONS: dict[str, float] = {
    "food": 0.5,
    "attraction": 0.75,
    # Lodging is anchored to the end of the last day, not to a fraction — see
    # ``anchor_offset_s``.
    "lodging": 1.0,
}

#: How far from the anchor an exit may be and still be "where you'd be".
#: Ninety minutes is generous on purpose: the corpus is sparse, and refusing to
#: offer anything because the nearest food exit was 70 minutes away would make
#: the feature useless exactly when the route has few exits.
ANCHOR_TOLERANCE_S: float = 5400.0

#: Never offer more than this per category.  Past five a list stops being
#: scannable, and every extra name is another chance to be wrong.
MAX_PER_CATEGORY: int = 5


@dataclass(frozen=True)
class CategoryOptions:
    """What one category has to offer, and why it is being offered."""

    category: str
    options: list[dict[str, Any]]
    #: Where in the drive the anchor sits, in seconds from departure. Kept for
    #: the log and for the reply's wording — "around lunchtime", not "at 12:04".
    anchor_offset_s: float
    #: True when the anchor had to fall back to the destination because the
    #: route is shorter than the anchor offset.
    anchored_at_destination: bool = False

    @property
    def heading(self) -> str:
        return {
            "food": "Places to eat",
            "attraction": "Worth a stop",
            "lodging": "Places to stay",
            "restArea": "Rest areas",
            "gas": "Fuel stops",
            "park": "Parks",
        }.get(self.category, "Places")


def anchor_offset_s(
    category: str, total_drive_s: float, last_day_end_offset_s: float
) -> tuple[float, bool]:
    """Where along the route to look for *category*.

    Returns ``(offset_s, anchored_at_destination)``.  ``lodging`` always uses the
    end of the last day, because that is where you would sleep.  The others use
    a fraction of the drive, clamped to the arrival point when the drive is
    shorter than the fraction — a ten-minute hop has no "three quarters of the
    way along" and pretending otherwise would put a restaurant at your
    destination and call it en route.
    """
    if category == "lodging":
        return max(0.0, float(last_day_end_offset_s)), False

    fraction = ANCHOR_FRACTIONS.get(category, 0.5)
    wanted = float(total_drive_s) * fraction
    if wanted >= last_day_end_offset_s:
        return max(0.0, float(last_day_end_offset_s)), True
    return wanted, False


def has_slack_for_attraction(
    total_drive_s: float, daily_cap_hours: float | None
) -> bool:
    """Is there room to stop for a detour without lying about the schedule?

    Only attractions are gated this way, and the reasoning is about honesty
    rather than preference: a six-hour drive against a six-and-a-half-hour cap
    leaves half an hour, which is not an hour at a museum.  Suggesting one
    anyway would mean the plan quietly does not fit, and the traveller finds
    out at the exit.

    ``None`` for the cap means the budget is unknown.  The answer is then True:
    we have no evidence the day is full, and refusing to answer because a fact
    is missing would make the feature useless in exactly the common case.
    """
    if daily_cap_hours is None:
        return True
    return float(total_drive_s) < float(daily_cap_hours) * 3600.0


def build_context(category: str, *, offset_s: float, at_destination: bool) -> str:
    """One line of situational context for the ranking prompt.

    Phrased as where the traveller *would be*, never as what they *should* do.
    The model is ordering names it was given; it is not being asked to invent
    an itinerary or to decide the traveller's day.
    """
    if category == "lodging":
        return "The traveller finishes their drive here and may need a room for the night."
    if at_destination:
        return (
            "The traveller arrives here at the end of the drive, so these are "
            "places at their destination."
        )
    hour = (offset_s / 3600.0)
    when = "around lunchtime" if hour <= 4.5 else "later in the afternoon"
    return (
        f"The traveller passes this point about {hour:.0f}h into the drive, "
        f"{when}."
    )


def rank(
    *,
    category: str,
    exit_,
    llm_call: Any,
    exclude: set[str] | frozenset[str] = frozenset(),
    guidance: Sequence[str] = (),
    offset_s: float = 0.0,
    at_destination: bool = False,
    limit: int = MAX_PER_CATEGORY,
) -> CategoryOptions:
    """Rank one category at one exit.  Never raises.

    Returns an empty ``CategoryOptions`` when there is nothing honest to offer —
    no corpus at this exit, no places in this category, or the model failed.
    Silence is the correct answer far more often than a list, and a one-item
    "shortlist" is worse than nothing because it reads as a recommendation.
    """
    anchor = float(offset_s)
    if exit_ is None:
        return CategoryOptions(category, [], anchor, at_destination)

    try:
        places = candidates_for(exit_, category, exclude=exclude)
    except Exception as exc:  # noqa: BLE001 — advice is never load-bearing
        logger.info("Place lookup unavailable for %s: %s", category, exc)
        return CategoryOptions(category, [], anchor, at_destination)
    if not places:
        return CategoryOptions(category, [], anchor, at_destination)

    keep = list(places)[: max(1, int(limit))]
    if not llm_call:
        # No model available. Offering the corpus order unranked is honest —
        # these are real places at this exit — and better than refusing.
        return CategoryOptions(
            category,
            [dict(p, source="corpus", detour_s=estimate_detour_s(p))
             for p in keep],
            anchor,
            at_destination,
        )

    from src.llm.progress import current_set
    from src.core.progress import ProgressStage

    try:
        current_set(
            ProgressStage.FETCHING,
            detail=CATEGORY_LABELS.get(category, "Ranking places"),
        )
        response = llm_call(
            build_ranking_prompt(
                exit_, category, keep,
                preferences=list(guidance),
                context=build_context(
                    category, offset_s=anchor, at_destination=at_destination),
            ),
            system=(
                f"{CATEGORY_LABELS.get(category, 'Rank places')}. "
                "Use only the names given. Return JSON only."
            ),
        )
    except Exception as exc:  # noqa: BLE001 — advice is never load-bearing
        logger.info("Place ranking unavailable for %s: %s", category, exc)
        return CategoryOptions(category, [], anchor, at_destination)

    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    picks = (RoadTripPlannerSkill._parse_json(response) or {}).get("picks") or []
    chosen = apply_ranking(picks, keep, limit=limit)
    if not chosen:
        return CategoryOptions(category, [], anchor, at_destination)

    return CategoryOptions(
        category,
        [dict(p, source="ranked", detour_s=estimate_detour_s(p, route=None))
         for p in chosen],
        anchor,
        at_destination,
    )


# ---------------------------------------------------------------------------
# Detour costing — the plan §5 cost ladder (rollout step 4)
# ---------------------------------------------------------------------------

#: Surface speed for off-ramp estimates: ~50 km/h. Only used by ladder rungs
#: that have no OSRM answer; rung 1 never approximates.
_SURFACE_SPEED_M_S = 13.9


def estimate_detour_s(place: Any, *, route: Any = None) -> int | None:
    """How much time reaching *place* costs, or ``None`` when not costed.

    The cost ladder (plan §5), cheapest evidence first:

    1. **Reachability** — the precomputed OSRM ramp→place duration shipped
       with the score release (``ExitPlace.reachability_s``, attached by the
       store's LEFT JOIN). Treated as *the* detour cost, as the plan says:
       it is a real drive time from this ramp, not a guess.
    2. **Route projection** — when *route* and the place's coordinates are
       available, the lateral detour metres ×2 (off and back) at
       :data:`_SURFACE_SPEED_M_S`.
    3. **Exit distance** — the place's distance from its exit
       (``distance_m`` / ``distance_mi``) ×2 at the same surface speed.

    ``None`` means **not costed** — never 0. On ``PlanStop.detour_s``,
    ``None`` = unknown and ``0`` = measurably on the way are different
    answers (``trip_plan.py``), and collapsing them would claim every
    unscored venue is free.
    """
    scored = getattr(place, "reachability_s", None)
    if scored is not None:
        return int(scored)

    lat = getattr(place, "lat", None)
    lon = getattr(place, "lon", None)
    if route is not None and lat is not None and lon is not None:
        primitive = getattr(route, "_project_onto_route", None)
        try:
            match = primitive(lat, lon) if callable(primitive) else None
        except Exception:  # noqa: BLE001 — projection failure = next rung
            match = None
        if match is not None:
            detour_m = float(match[2])
            return int(round(detour_m * 2.0 / _SURFACE_SPEED_M_S))

    distance_m = getattr(place, "distance_m", None)
    if distance_m is not None:
        return int(round(float(distance_m) * 2.0 / _SURFACE_SPEED_M_S))
    distance_mi = getattr(place, "distance_mi", None)
    if distance_mi is not None:
        metres = float(distance_mi) * 1609.344
        return int(round(metres * 2.0 / _SURFACE_SPEED_M_S))
    return None