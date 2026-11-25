"""
Road Trip Planner — composite skill for road trip planning.

This is a **composite skill** — it coordinates multiple atomic skills
(calendar, todo, web search) to plan a road trip with stops, rest breaks,
gas stations, and overnight stays.

Unlike atomic skills, composite skills:
- Orchestrate multiple underlying skills in a single tool call
- May use the LLM internally for analysis and suggestion
- Can be called by the LLM (via tool-calling) or by an orchestrator
  (e.g., VacationPlanner spawning it for drive-to-port)
"""

from __future__ import annotations

import json
import logging
import math
import re
import uuid
from typing import Any, Callable

from src.core.contracts import ActionCatalogEntry, SkillSchema
from src.core.progress import ProgressStage, current_set
from src.config import RoadTripPlannerConfig
from src.plugins.skills.base import SkillPlugin
# Region table + token/scoping helpers live in llm.regions — one copy for
# query parsing (here) and preference scoping (trip_memory). The aliases keep
# every existing call site and the tests that import the old private names
# working unchanged.
from src.llm.regions import (
    ABBREV_BY_NAME as _ABBREV_BY_NAME,
    NOT_A_REGION_ABBREV as _NOT_A_REGION_ABBREV,
    STATE_ABBREV as _STATE_ABBREV,
    abbrevs_for as _abbrevs_for,
    region_tokens as _wanted_regions,
)

logger = logging.getLogger(__name__)

_COORDINATE_QUERY_RE = re.compile(
    r"\bcoordinates?\s*[:=]?\s*"
    r"(?P<lat>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*"
    r"(?P<lon>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)

# :attr:`Place.kind` values that are not a settlement.  These come from the
# provider's own classification as mapped by ``NominatimProvider._classify``,
# where a ``residential`` way becomes ``address`` and a secondary highway
# becomes ``road`` -- so the guard checks OUR coarse kinds, not the provider's
# vocabulary.  A query that reads as a town resolving to one of these is the
# wrong result.
# ⚠️ "unknown" is deliberately NOT in this set.  The Open-Meteo failover
# never sets ``kind``, so every one of its results is "unknown" — including
# good ones.  Rejecting it would disable the failover provider outright.  Only
# positively-identified non-settlements belong here.
_NOT_A_TOWN = {"address", "road", "house", "building"}


def _plausible_match(query: str, place: Any) -> bool:
    """Is *place* plausibly what *query* asked for?

    Built from three signals measured on the real captured responses, weakest
    first.  The motivating failure is in
    ``tests/fixtures/providers/nominatim_search_city_wrong_country.json``:

    ==================  ====================  ==========================
    asked for           Nominatim returned    verdict
    ==================  ====================  ==========================
    ``Savannah GA``     ``Savannah Gate,        ✗ wrong country,
                         Oakville, Ontario``      wrong kind, 12x
                                               less important
    ``Savannah``        ``Savannah, Chatham,    ✓
                         Georgia, United States``
    ==================  ====================  ==========================

    ⚠️ A substring test is **not** enough.  "Savannah Gate" *contains*
    "Savannah", so the obvious name check passes and the plan routes to
    Canada — which is exactly what happened before these signals were added.

    The three checks, in order:

    1. **Region agreement.**  If the query names a state/province and the
       result's ``address.state`` names a *different* one, the result is not
       what was asked for.  This is the decisive check and the only one that
       would have caught the real bug outright.
    2. **Kind agreement.**  Asking for a town must not resolve to a
       residential street.  Nominatim's ``type`` distinguishes these well.
    3. **Importance floor.**  A city scores ~0.63 importance; a residential
       street ~0.05.  A very low score on a place that should be significant
       means we are looking at the wrong thing.

    Each check only fires on positive evidence of a mismatch, so a bare
    ``"Savannah"`` with no region to compare still passes.  This remains a
    guard, not a validator: it cannot choose between two same-named cities in
    different states, and does not try to.
    """
    display = (getattr(place, "display_name", "") or "").lower()
    kind = (getattr(place, "kind", "") or "").lower()
    importance = getattr(place, "importance", None)
    address = getattr(place, "address", None) or {}

    # -- 1. Region agreement -------------------------------------------------
    want_region = _wanted_regions(query)
    got_region = _region_of(address)
    if want_region and got_region and not (want_region & got_region):
        return False

    # -- 2. Kind agreement ---------------------------------------------------
    # Only when the query reads as a settlement: asking for a specific address
    # and getting an ``address`` kind is the CORRECT answer, not a mismatch.
    if kind in _NOT_A_TOWN and _asked_for_settlement(query):
        return False

    # -- 3. Importance floor -------------------------------------------------
    # Only applied when we are confident we were asked for a significant
    # place: a named city, not a specific address or business.
    if (
        isinstance(importance, (int, float))
        and importance < 0.2
        and _asked_for_settlement(query)
    ):
        return False

    return True


def _region_of(address: dict[str, Any]) -> set[str]:
    """Region names present in a Nominatim ``address`` block."""
    out: set[str] = set()
    for key in ("state", "region", "province"):
        value = address.get(key)
        if isinstance(value, str) and value.strip():
            out.add(value.strip().lower())
            # "Georgia" should also satisfy a query for "ga".
            out |= _abbrevs_for(value.strip().lower())
    return out


def _asked_for_settlement(query: str) -> bool:
    """Does *query* look like a town/city rather than a specific address?

    Used only to decide whether the importance floor applies.  A house number
    or a business name is allowed to resolve to something unimportant, because
    that is exactly what it should do.
    """
    text = (query or "").lower()
    # A leading house number means a street address was asked for.
    if re.match(r"^\s*\d+\s+\w", text):
        return False
    tokens = re.findall(r"[a-z]+", text)
    return len(tokens) <= 3


def _strip_region(query: str) -> str:
    """*query* with a trailing state/province token removed.

    Only the **last** token is considered, and only when it is recognisably a
    region — a two-letter code or a spelled-out state/province/country.  That
    keeps ``"123 Main St"``, ``"Savannah GA"`` → ``"Savannah"``, and leaves
    ``"Washington"`` alone (a place name, not a region).

    ⚠️ A two-letter token is **not** automatically a region: ``St``, ``Rd``,
    ``Ave`` and the compass points are all two letters, and stripping one turns
    a street address into a different street address.  They are excluded
    explicitly — the asymmetry is deliberate, because failing to strip a region
    only costs one extra retry, while wrongly stripping one corrupts the query.

    Used only as a *retry*: the stripped query widens the search, and the
    resulting candidate is still checked against the original query, so
    widening never means forgetting what was asked for.
    """
    text = re.sub(r"\s+", " ", (query or "").strip())
    if not text:
        return ""
    parts = text.rsplit(" ", 1)
    if len(parts) != 2:
        return text
    head, last = parts
    token = last.strip().strip(",.").lower()
    if not head:
        return text
    if token in _NOT_A_REGION_ABBREV:
        return text
    if len(token) == 2 and token.isalpha():
        return head
    if token in _ABBREV_BY_NAME:
        return head
    return text


def _parse_duration_min(text: Any) -> float:
    """``"30 minutes"`` / ``"1 h 30"`` / ``"45 min"`` -> minutes.

    Total, never raising: a duration we cannot read contributes **0**, not a
    guess.  Over-reading it would inflate a day's elapsed time with a stop whose
    length we invented; under-reading only makes the day look shorter, and the
    raw text is still shown beside the number.
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(h|hr|hour|m|min|minute)?", str(text or "").lower())
    if not match:
        return 0.0
    try:
        value = float(match.group(1))
    except ValueError:
        return 0.0
    unit = (match.group(2) or "min")
    return value * 60.0 if unit.startswith("h") else value


# ⚠️ ``_format_elapsed`` used to live here and produced ``"4 h 59 m"``. It was
# removed on 2026-10-04: its only caller was the narrative-merge step, and its
# spaced format disagreed with ``routing.format_hours``'s ``"4h 59m"`` — so a
# plan's elapsed time changed presentation depending on whether the LLM had
# contributed. Elapsed now comes from ``format_hours(day.drive_s() + day.stop_s())``,
# one formatter, computed from the stops actually present.


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km between two ``(lat, lon)`` pairs."""
    from math import asin, cos, radians, sin, sqrt

    lat1, lon1 = a
    lat2, lon2 = b
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    h = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    )
    return 2 * 6371.0088 * asin(sqrt(h))


def _trip_id_for(origin: str, destination: str) -> str:
    """A stable identifier for *the trip*, derived from its endpoints.

    ⚠️ This was a random ``uuid4`` per plan, which quietly made persistence
    useless: every re-plan minted a new ``trip_id``, so ``latest_for_trip()``
    could never find a trip's earlier plans and "the trip we took in June 2025"
    was not a question the store could answer.

    Deriving it from the normalised endpoints instead means re-planning the same
    route *updates* one trip rather than forking a new one.  ``plan_id`` stays
    random, so each re-plan is still its own document and revision.

    Normalisation is what makes this stable in the way a person expects:
    ``"baltimore md"``, ``"Baltimore, Maryland"`` and ``" BALTIMORE  MD "`` are
    one trip, not three.
    """
    import hashlib

    def norm(value: Any) -> str:
        # Keep letters and digits, collapse everything else to a single space.
        # "Baltimore, MD" and "Baltimore MD" must land on the same string, or
        # the user gets two trips for one journey.
        cleaned = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()
        return re.sub(r"\s+", " ", cleaned)

    key = f"{norm(origin)}|{norm(destination)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


#: The intent catalog: every action this skill dispatches, with the phrasings
#: a traveller actually types.  Single source of truth for (a) the action
#: enum and description the model sees in the tool schema, (b) the sticky-mode
#: extraction prompt, and (c) follow-up eligibility — ``_FOLLOWUP_ACTIONS`` is
#: derived from it below, so the prompt and the clamp cannot drift.
#:
#: ``followup_eligible`` marks what a *mid-conversation* message may request
#: against the active trip: the re-cut (``plan``) and the edits a traveller
#: makes while the plan is on screen.  View and archive actions are handled
#: by the view path or the first-message path, never by follow-up extraction,
#: so they are not eligible and are filtered out of the follow-up prompt.
ACTION_CATALOG: tuple[ActionCatalogEntry, ...] = (
    ActionCatalogEntry(
        "estimate_eta",
        "measure driving time between two locations without creating or changing a trip plan",
        examples=("how long is the drive from home to the airport",),
    ),
    ActionCatalogEntry(
        "plan",
        "create a new full road trip plan, or re-cut the active plan with "
        "changed parameters (more days, a different daily driving cap, a "
        "new start time, or a user-requested route through a named place)",
        examples=(
            "plan a trip from Baltimore to Raleigh",
            "go through Sarnia, ON",
            "make it 3 days",
            "extend the driving day on day 2",
            "change the plan to 6.5 hours a day",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "add_stop",
        "add a stop to the active plan",
        examples=(
            "add a stop at the top of the pass",
            "stop for lunch in Wilmington",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "reduce_day_driving",
        "reduce driving time on one calendar date by a stated amount",
        examples=("drive 3 hours less on November 6",),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "increase_day_driving",
        "increase driving time on one selected day (date or ordinal) by a stated amount",
        examples=("drive 1 hour longer on the third day",),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "move_overnight",
        "move one overnight boundary to a named location or calendar date",
        examples=("move the first night to Findlay, Ohio",),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "move_stop_time",
        "move one existing meal or rest stop by a stated amount or to a real nearby route location",
        examples=(
            "move lunch 30 minutes later on November 7",
            "move the second break on day 1 20 minutes earlier",
            "move that break to the Love's on the route",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "remove_stop",
        "drop a place the user no longer wants (e.g. a place that has "
        "closed) and remember not to suggest it again",
        examples=("remove the Wilmington break", "skip that rest area"),
        followup_eligible=True,
    ),
    ActionCatalogEntry("get_plan", "retrieve the current plan"),
    ActionCatalogEntry(
        "suggest_attractions",
        "offer real attractions near the active route without changing the itinerary",
        examples=("show attractions along the way", "what can we see on this route"),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "get_table",
        "render the plan as a day-by-day table with dates, times, and "
        "per-day mileage",
    ),
    ActionCatalogEntry("create_todos", "create booking todos for the plan"),
    ActionCatalogEntry("list_plans", "list saved plans, newest first"),
    ActionCatalogEntry("load_plan", "make a saved plan the current one"),
    ActionCatalogEntry(
        "active_plan", "report which plan is current and when it was last used"),
    ActionCatalogEntry("archive_plan", "snapshot a plan as a revision"),
    ActionCatalogEntry("revisions", "list a plan's archived revisions"),
    ActionCatalogEntry(
        "suggest_meal_venues",
        "offer real restaurant alternatives for one meal in the active trip without changing the plan",
        examples=(
            "what else is around for dinner on the first day",
            "suggest something else for lunch on November 7",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "choose_meal_venue",
        "replace one planned meal venue with the real venue the user selected",
        examples=("the second one", "let's do that restaurant"),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "remember_meal_dislike",
        "remember that a named venue is disliked globally or for one meal type across future trips",
        examples=(
            "I don't like Clean Juice for dinner",
            "never suggest that McDonald's again",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "remember_meal_like",
        "remember that a named venue is preferred, so it bubbles up future suggestions "
        "(it is a nudge, never a guarantee — a worse detour still loses)",
        examples=(
            "I love Texas Roadhouse",
            "remember we always stop at Panera for breakfast",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "remember_cuisine",
        "remember that a whole CUISINE class is liked or disliked across future "
        "trips — for a food class ('no seafood', 'we always get thai'), NOT for "
        "a named restaurant",
        examples=(
            "I don't like seafood",
            "remember we love thai food",
            "no pizza for dinner",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "suggest_stay",
        "offer real hotels near where a day ends and ask the user to choose "
        "one",
        examples=(
            "find a hotel for the second night near Scranton",
            "where should we stay overnight",
        ),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "choose_stay",
        "record the hotel the user picked (or a hotel they name themselves)",
        examples=("the second one", "let's do the Marriott"),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "choose_scope",
        "record how long a rejected place should be avoided — 'scope:day', "
        "'scope:trip' or 'scope:all'",
        examples=("just for that day", "for the whole trip"),
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "choose_calendar",
        "record the answer to the 'add this trip to your calendar?' question",
        followup_eligible=True,
    ),
    ActionCatalogEntry(
        "choose_graduation",
        "record the answer to the 'save this frequently-seen venue OR cuisine "
        "class as a travel preference?' question",
        examples=("yes", "no thanks", "not now"),
        followup_eligible=True,
    ),
)

#: Actions a follow-up message may legitimately request, derived from
#: ACTION_CATALOG.  A follow-up is about *changing* the active trip, so
#: ``plan`` (a re-cut) is the default; the rest are the edits a traveller
#: makes mid-conversation.  Deriving this from the catalog is what keeps
#: ``suggest_stay`` eligible — it was missing from the old hand-written set,
#: so "find a hotel near Scranton" was extracted correctly and then clamped
#: back to a full replan.
_FOLLOWUP_ACTIONS = frozenset(
    entry.name for entry in ACTION_CATALOG if entry.followup_eligible
)


def _add_days(iso_date: str, days: int = 1) -> str:
    """Return *iso_date* advanced by *days*, or ``""`` when unusable.

    Deliberately total: a missing or unparseable date yields ``""`` rather
    than raising, because a plan with blank day-2 dates is still a useful
    plan and must not fail over a cosmetic field.  Callers treat an empty
    result as "dates unknown", which the LLM narrative can still fill in.
    """
    if not iso_date:
        return ""
    try:
        from datetime import date, timedelta

        parsed = date.fromisoformat(iso_date[:10])
    except (ValueError, TypeError):
        return ""
    return (parsed + timedelta(days=days)).isoformat()


#: Option ids for the rejection-scope question ("how long should I remember
#: that?"). Opaque and stable — the host sends one back and it must not be
#: re-derived from a button position, or a reordered list would apply the
#: answer to the wrong place.
#:
#: Module-level, not class-body. A bare name inside a method does **not**
#: resolve to a class attribute: ``SCOPE_DAY`` raised ``NameError`` (not
#: ``AttributeError``) from inside the very method that used it, which sent the
#: fix looking in the wrong place. Keep these beside the other constants.
SCOPE_DAY = "scope:day"
SCOPE_TRIP = "scope:trip"
SCOPE_ALL = "scope:all"

#: Picker ``kind`` for "Do you want this added to your calendar?", and the
#: opaque ids its two buttons send back. Kept beside the scope ids for the
#: same reason: the host sends an id, and re-deriving one from a button's
#: position would answer a different question than the one on screen.
CALENDAR_KIND = "calendar_add"
CAL_YES = "cal:yes"
CAL_NO = "cal:no"

#: Picker ``kind`` for "you already have a plan for this route", and the ids
#: its two buttons send back. Same contract as the calendar ids: the host
#: sends an id, and a button's meaning must not be re-derived from its
#: position — "Load saved plan" and "Plan fresh" are not interchangeable.
PRIOR_PLAN_KIND = "prior_plan"
PRIOR_LOAD = "prior:load"
PRIOR_FRESH = "prior:fresh"

#: Keys the calendar link lives under in ``TripPlan.model_extra``.
#:
#: On the plan rather than on the skill, because a plan is what survives a
#: restart and what a re-cut replaces — a link held only in memory would
#: orphan the event the first time the traveller said "make it 3 days".
_CAL_EVENT_ID = "calendar_event_id"
_CAL_ASKED = "calendar_asked"
_CAL_START = "calendar_start"
_CAL_END = "calendar_end"
_CAL_TZ = "calendar_tz"

#: Picker ``kind`` for "save this frequently-seen venue as a preference?", and
#: the ids its two buttons send. Same contract as the calendar ids — the
#: question rides the plan reply as plain text *and* as buttons, because a
#: chat channel cannot draw a picker and must still be able to answer.
GRADUATION_KIND = "graduation"
GRAD_YES = "grad:yes"
GRAD_NO = "grad:no"


def calendar_answer(text: str, pending: dict[str, Any] | None) -> bool | None:
    """Map an answer to the calendar question to a bool, or ``None``.

    Three shapes arrive here and all three must resolve the same way: the
    opaque id a picker click sends, the label the button showed, and the
    traveller's own typed words. Word-boundary matching only — "no" inside
    *knows* and "yes" inside *yesterday* are exactly the reads that would
    answer a question nobody asked.
    """
    from src.ui.choice_picker import label_to_ref

    raw = str(text or "").strip()
    if not raw:
        return None
    ref = label_to_ref(pending or {}, raw)
    if ref in (CAL_YES, CAL_NO):
        return ref == CAL_YES
    if raw in (CAL_YES, CAL_NO):
        return raw == CAL_YES

    words = set(re.findall(r"[a-z']+", raw.casefold()))
    if not words:
        return None
    # "no" first: "no thanks" and "not now" must not be read as assent
    # because they also contain a word from the yes list. A generic "don't"
    # is not a calendar answer: it can belong to an unrelated request such as
    # "I don't like this restaurant" while the picker is still pending.
    if words & {"no", "nope", "nah", "not", "never", "skip", "negative"}:
        return False
    if re.search(
        r"\b(?:don't|dont|do not)\s+(?:add|put|save|sync|include)\b"
        r"|\b(?:don't|dont|do not)\s+want\b.*\bcalendar\b",
        raw,
        re.IGNORECASE,
    ):
        return False
    if words & {"yes", "yeah", "yep", "yup", "sure", "ok", "okay",
            "add", "do"}:
        return True
    return None


def prior_plan_answer(text: str, pending: dict[str, Any] | None) -> str | None:
    """Map an answer to the saved-plan question to an id, or ``None``.

    Same three shapes as :func:`calendar_answer` — the id a click sends, the
    label the button showed, and the words the traveller typed — resolved the
    same way so the mouse and the keyboard cannot disagree.

    ⚠️ **Refusal first.** "no, load it anyway" and "don't start over" must not
    be read as assent to the option they reject, so the fresh/negation words
    are tested before the load words, exactly as the calendar question tests
    "no" before "yes".
    """
    from src.ui.choice_picker import label_to_ref

    raw = str(text or "").strip()
    if not raw:
        return None
    ref = label_to_ref(pending or {}, raw)
    if ref in (PRIOR_LOAD, PRIOR_FRESH):
        return ref
    if raw in (PRIOR_LOAD, PRIOR_FRESH):
        return raw

    words = set(re.findall(r"[a-z']+", raw.casefold()))
    if not words:
        return None
    if words & {"fresh", "new", "no", "nope", "nah", "not", "never",
                "skip", "start", "over", "rebuild", "neither"}:
        return PRIOR_FRESH
    if words & {"load", "restore", "reload", "yes", "yeah", "yep", "yup",
                "sure", "ok", "okay", "saved", "existing", "old", "use"}:
        return PRIOR_LOAD
    return None


def graduation_answer(text: str, pending: dict[str, Any] | None) -> bool | None:
    """Map an answer to the graduation question to a bool, or ``None``.

    Same three shapes as :func:`calendar_answer` (button id, button label,
    typed words), resolved the same way so mouse and keyboard cannot
    disagree.

    ⚠️ **Refusal first**, and deliberately *narrower than the calendar's*.
    "not now" and "no thanks" are refusals of THIS question — but a bare
    "don't" is not taken either way here: while a graduation question is on
    screen the traveller may equally be typing "I don't like Chili's", which
    is a *stated dislike* — a stronger, different answer the rejection path
    should capture, not this Yes/No. So ``None`` falls through to normal
    dispatch rather than swallowing the sentence.
    """
    from src.ui.choice_picker import label_to_ref

    raw = str(text or "").strip()
    if not raw:
        return None
    ref = label_to_ref(pending or {}, raw)
    if ref in (GRAD_YES, GRAD_NO):
        return ref == GRAD_YES
    if raw in (GRAD_YES, GRAD_NO):
        return raw == GRAD_YES

    words = set(re.findall(r"[a-z']+", raw.casefold()))
    if not words:
        return None
    # Refusal before assent: "no thanks" and "not now" must not be read as
    # assent. A bare "don't" is deliberately NOT in this set — it is kept
    # out so "I don't like Chili's" falls through as None to the rejection
    # path, which records a stated dislike (stronger than a No). Only
    # "don't" aimed at the *save* act itself is a refusal of this question.
    if words & {"no", "nope", "nah", "not", "never", "skip", "later",
                "negative"}:
        return False
    if re.search(
        r"\b(?:don't|dont|do not)\s+(?:save|remember|keep|add|record)\b",
        raw,
        re.IGNORECASE,
    ):
        return False
    if words & {"yes", "yeah", "yep", "yup", "sure", "ok", "okay",
                "save", "remember", "keep", "do"}:
        return True
    return None


#: A *departure* cue followed by a clock time: "leave at 9:30", "depart at
#: 07:00", "start at 9:30". The cue is required on purpose — an unconstrained
#: scan would read "arrive by 17:00" as a departure and move the whole day
#: the wrong way, which is the deadline-vs-span bug in a new costume.
_DEPART_CUE = re.compile(
    r"\b(?:leave|leaving|depart(?:ing|ure)?|start(?:ing)?|off)\s+"
    r"(?:at\s+|the trip at\s+)?(\d{1,2}[:.]\d{2})\b",
    re.IGNORECASE,
)


def stated_start_at(query: str) -> str:
    """The departure time *query* states, normalised to ``""HH:MM""``, or ``""``.

    Read from the traveller's own words rather than left to the extractor.
    *"leave at 9:30 instead of 8:00"* is an instruction about the clock, and a
    model that returns nothing would re-cut the plan at the old time — leaving
    the table, and the calendar event built from it, contradicting what the
    user just said.

    Returns ``""`` unless a departure cue carries the time, so a deadline or an
    arrival ("be there by 17:00") can never be mistaken for a time to leave.
    """
    match = _DEPART_CUE.search(str(query or ""))
    if not match:
        return ""
    try:
        from src.llm.day_window import parse_hhmm
    except Exception:  # noqa: BLE001 — no parser, no claim
        return ""
    parsed = parse_hhmm(match.group(1).replace(".", ":"))
    if parsed is None:
        return ""
    return f"{parsed.hour:02d}:{parsed.minute:02d}"


def _iso_date(value: Any) -> str:
    """*value* as ``YYYY-MM-DD``, or ``""`` when it is not a date.

    Dates reach the planner from an extraction model and from the traveller's
    own words, so both ``"next week"`` and ``"2026-13-45"`` have to arrive as
    *"no date given"* rather than as a plan dated nothing. Used wherever a
    date is about to be **applied** to a plan, so the offer's promise and the
    load's behaviour cannot disagree.
    """
    from datetime import date as _date

    candidate = str(value or "").strip()[:10]
    if not candidate:
        return ""
    try:
        _date.fromisoformat(candidate)
    except ValueError:
        return ""
    return candidate


#: Phrases that ask to **start** a trip rather than edit the one on screen.
#:
#: Read by :meth:`RoadTripPlannerSkill._starts_a_trip`. Kept separate from
#: ``_mentions_a_change``'s cues because the two answer opposite questions —
#: a message can be neither (a view, a hesitation) or, awkwardly, both
#: ("plan a trip from Baltimore to Savannah", where ``"Balti**more to**"``
#: trips the ``"more "`` change cue). Creation phrasing only: *"plan the
#: trip"* is absent on purpose, because "plan the trip again" asks for a
#: re-cut, which is an edit.
_NEW_TRIP_CUES: tuple[str, ...] = (
    "plan a trip", "plan a road trip", "plan a route", "plan a drive",
    "plan a vacation", "plan a holiday", "plan a getaway",
    "plan us a", "plan me a", "plan us the", "plan me the",
    "new trip", "fresh trip", "another trip", "start a trip",
)


class RoadTripPlannerSkill(SkillPlugin):
    """Plan a road trip with route, stops, hotels, and timing.

    Coordinates calendar_ops, todo_ops, and web_search skills to create
    a comprehensive road trip plan.

    Parameters
    ----------
    llm_call:
        Callable ``(prompt, system=...) -> str`` for LLM analysis.
    config:
        Optional :class:`~src.config.RoadTripPlannerConfig`.  When omitted the
        dataclass defaults apply, so the skill stays constructible in tests
        without a config file.
    """

    name = "road_trip_planner"
    description = (
        "Plan a road trip with route, rest stops, gas stations, meal stops, "
        "and overnight stays. Use when the user wants to plan a drive."
    )

    # Opt into plugin mode.  A trip is exactly the kind of multi-turn thing a
    # stateless classifier cannot route: once the plan exists, the follow-ups
    # are "6.5 hours a day", "add a stop at the pass", "the Marriott instead" —
    # none of which name a skill the classifier can match on.
    WANTS_PLUGIN_MODE = True

    #: Words that mean the message is about *this trip*.  A contentless
    #: message ("yes", "ok", "hmm") also counts: it can only sensibly be an
    #: answer to something the trip asked, so keeping it here is what lets the
    #: pending-choice and ask-the-question paths answer it.
    #:
    #: ⚠️ This is an **optimisation, not the contract**.  An unrecognised
    #: phrasing falls through to the action classifier as a tiebreaker, so a
    #: missing cue costs a few seconds and cannot misroute.
    _OWNED_CUES: frozenset[str] = frozenset({
        "trip", "drive", "driving", "drive hours", "route", "road", "highway",
        "interstate", "stop", "stops", "break", "rest", "hotel", "motel",
        "inn", "stay", "staying", "overnight", "night", "arrive", "arrival",
        "depart", "departure", "leave", "leaving", "miles", "hours", "hour",
        "morning", "afternoon", "evening", "itinerary", "plan", "leg",
        "detour", "scenic", "gas", "fuel", "lunch", "dinner", "breakfast",
        "meal", "eat", "food", "restaurant", "pass", "traffic", "toll",
        "schedule", "pace", "slower", "faster", "split",
        # "day"/"days" on their own: "make it 3 days instead" is a re-cut of
        # the existing itinerary, and a trip is measured in days.
        "day", "days", "day trip", "drive time",
        # ⚠️ Added 2026-10-04.  The summary reply ends with *"Ask for the
        # **details** to see every stop"* — so "details" is a word this plugin
        # itself puts in front of the user.  It was missing from the cues, so
        # "can I see details" was declined, sent to the classifier, which
        # returned ``skills=()``, and the mode was cleared.  A plugin that
        # advertises a word must recognise it.
        "details", "detail", "exits", "exit", "expand", "expanded",
        # ⚠️ Added 2026-10-04 at the user's request.  Each names a *view* of
        # the trip.  Without these the message is declined, sent to the
        # classifier, and the mode is cleared — for a question only this
        # plugin can answer, because only it knows what is on screen.
        "hotel", "hotels", "motel", "motels", "lodging", "inn", "inns",
        "restaurant", "restaurants", "attraction", "attractions",
        "venue", "venues", "sights", "sightseeing", "activities",
        # ⚠️ Added 2026-10-04.  "experiences" / "stuff to do" were both
        # missing: measured, "what experiences" owned nothing and read as no
        # view at all, so it fell out of plugin mode.  A user planning a
        # holiday says "experiences" as often as "attractions" — the corpus
        # vocabulary and the user's vocabulary are not the same list.
        "experience", "experiences", "experiential",
    })

    #: Multi-word cues, matched against the whole message rather than its word
    #: set.  A phrase is here only when its words are *individually* too
    #: generic to own a message: "things to do" cannot be a word-set cue
    #: because "things", "to" and "do" each open unrelated sentences
    #: ("do I have a recipe...").
    _OWNED_PHRASES: frozenset[str] = frozenset({
        "things to do", "what to do", "anything to do", "what else",
        "anything else", "stuff to do", "stuff to see", "things to see",
        "anything to see", "what to see", "what experiences",
        "any experiences", "good experiences", "experiences",
        "where to stay", "where we stay", "somewhere to stay",
        "where to eat", "somewhere to eat", "somewhere to stop",
        "on the way", "along the way", "places to go", "anything else to do",
        "see the stops", "see the hotels", "see the details",
    })

    #: Requests to *see* the plan rather than to change it.  These are a
    #: distinct intent from :meth:`_mentions_a_change` and must be handled
    #: separately: "show me the stops" names nothing to edit, so the change
    #: path would answer "I could not tell what to change" — refusing a
    #: request the plugin can satisfy in one render.
    _VIEW_CUES: frozenset[str] = frozenset({
        "details", "detail", "exits", "expand", "expanded", "elaborate",
        "itinerary", "schedule", "stops", "stop", "break", "breaks", "rest",
        # ⚠️ Added 2026-10-04 at the user's request: "make sure I can also ask
        # for the stops, hotels, restaurants, attractions, venues".  Each of
        # these is a *view* of the trip, so each must hold the mode open --
        # previously they fell through to the classifier, which has no idea
        # what is on screen.
        "hotel", "hotels", "motel", "motels", "lodging", "place", "places",
        "stay", "stays", "restaurant", "restaurants", "food", "eat",
        "attraction", "attractions", "venue", "venues", "sights",
        # ⚠️ NO bare "see" here, and the bare "do" that preceded it — both were
        # tried and both are wrong.  "see" matches *"do you see what I mean"*,
        # and "do" matches *"do I have a recipe for smoked chicken"*: an aside
        # about something else, which this plugin would then try to answer with
        # an itinerary.  A word that also opens an unrelated question is not a
        # view cue.  The unambiguous multi-word forms below do the job.
        "things to do", "to do in", "activities", "sightseeing",
        "anything to do", "anything else", "what else",
        "stuff to do", "stuff to see", "anything to see", "what to see",
        "things to see", "what experiences", "any experiences",
        "good experiences",
        # Bare singulars are safe here, unlike "do"/"see": "experience" and
        # "experiential" do not open any unrelated question a person would
        # send while a trip is open.
        "experience", "experiences", "experiential",
        # Plan D1 (step 6): rest-area and fuel view requests must hold the
        # mode open, same reasoning as "hotel" above.
        "restroom", "restrooms", "bathroom", "bathrooms", "toilet", "toilets",
        "rest area", "rest areas", "rest stop", "rest stops",
        "gas", "fuel", "refuel",
    })

    #: Verbs that *edit* the trip.  A view request carrying one of these is a
    #: change wearing a question's clothes — "add more days" is not a request
    #: to see the itinerary — so the edit path must win.
    #:
    #: The multi-word lodging forms ("find a hotel", "hotel near") exist
    #: because "hotel" alone is a *view* cue and "find" alone is far too
    #: broad.  A hotel the plan does not yet contain is an edit wearing a
    #: view's clothes: "find a hotel near Scranton" asks for suggest_stay,
    #: not for the lodging column of the table already on screen.
    _EDIT_CUES: frozenset[str] = frozenset({
        "add", "remove", "delete", "drop", "skip", "change", "swap", "move",
        "shorten", "lengthen", "reduce", "increase", "cap", "limit",
        "instead", "reschedule", "extend", "start", "book", "make",
        "find a hotel", "find a motel", "find hotels", "find lodging",
        "book a hotel", "book a room", "hotel near", "hotels near",
    })

    #: What the DEFAULT overnight shortlist may suggest (plan D1, step 6):
    #: food and lodging only. Attractions are on-request (view path) — they
    #: clutter route timing when auto-suggested — and rest areas are an
    #: anchor/on-request category, not an overnight one.
    _OVERNIGHT_SUGGEST_CATEGORIES: tuple[str, ...] = ("food", "lodging")

    #: What a view request is *about*, mapped to the vocabulary the corpus and
    #: the renderer actually use.  ``None`` means "not a category question" —
    #: the caller shows the whole table instead.
    _VIEW_CATEGORIES: tuple[tuple[str, frozenset[str]], ...] = (
        ("lodging", frozenset({
            "hotel", "hotels", "motel", "motels", "lodging", "inn", "inns",
            "where to stay", "place to sleep", "overnight", "stay",
        })),
        ("food", frozenset({
            "restaurant", "restaurants", "food", "eat", "eating", "meal",
            "meals", "lunch", "dinner", "breakfast", "diner", "cafe", "coffee",
        })),
        ("attraction", frozenset({
            "attraction", "attractions", "venue", "venues", "sights",
            "sightseeing", "things to do", "anything to do", "activities",
            "to do in", "what else", "anything else", "places to go",
            # "things to see" and "experiences" are attraction requests in
            # ordinary English.  Neither is in the corpus vocabulary, and a
            # view the user cannot express in our words is a view they cannot
            # reach.
            "things to see", "stuff to see", "anything to see", "what to see",
            "experience", "experiences", "experiential",
            "stuff to do", "what experiences",
        })),
        # "stops" is the umbrella word for every stop on the plan, which is
        # what the table's Notes column already renders.
        ("stops", frozenset({"stop", "stops", "stopping", "break", "breaks"})),
        # Plan D1 (step 6): rest areas and fuel are on-request first-class
        # categories — asked for explicitly, never auto-suggested.
        ("restArea", frozenset({
            "rest area", "rest areas", "rest stop", "rest stops",
            "restroom", "restrooms", "bathroom", "bathrooms", "toilet",
            "toilets", "loo",
        })),
        ("gas", frozenset({
            "gas", "fuel", "petrol", "gas station", "gas stations",
            "fill up", "fuel up", "refuel", "refuelling", "refueling",
        })),
    )

    #: Replies to a question the trip itself asked.  These must stay with the
    #: plugin: the classifier has no idea what "yes" refers to.
    _AFFIRMATIVE: frozenset[str] = frozenset({
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "k", "affirmative",
        "correct", "right", "exactly", "perfect", "good", "fine", "sounds good",
        "go ahead", "do it", "please", "thanks",
    })

    #: Contentless hesitation.  Not an instruction, so it must NOT trigger a
    #: replan — it falls through to `_mentions_a_change`, which asks what to
    #: change.  (An earlier draft had "hmm" in the *change* list and it
    #: replanned trips nobody asked to change.)
    _HESITATION: frozenset[str] = frozenset({
        "hmm", "hm", "uh", "um", "wait", "actually", "hold on", "let me think",
    })

    #: Bare references to something already on screen: "the Marriott", "the
    #: one at exit 51", "number 2", "that one".  Kept separate from
    #: ``_OWNED_CUES`` because these have no trip vocabulary in them at all —
    #: they work only by being short *and* free of any other domain's words.
    _BARE_REFERENCES: frozenset[str] = frozenset({
        "the marriott", "marriott", "hotel", "the hotel", "that one", "this one",
        "the first one", "the second one", "the third one", "number one",
        "number two", "number 1", "number 2", "option one", "option two",
        "the first", "the second", "the third", "either", "both", "neither",
    })

    def owns_message(self, query: str) -> bool:
        """Is this message about the trip we are planning?

        Cheap and local — no LLM, no network — because it runs before the
        decision to spend a classifier call.

        Returns ``True`` for trip vocabulary, for contentless replies (which
        can only be answers to something this skill asked), and for bare
        references to something already on screen.  Everything else
        (``"do I have a recipe for smoked chicken"``, ``"who is my dentist"``)
        returns ``False`` and is re-dispatched.

        ⚠️ A bare-reference whitelist, **not** a length heuristic.  An earlier
        draft accepted any message of four words or fewer, which swallowed
        *"who is my dentist"* and *"forward that to Darlene"* — short, and
        unambiguously about something else.  Breadth here is not free: it
        delays a correct answer by a classifier call and shows the user the
        wrong plugin's error first.
        """
        if not query or not query.strip():
            return True  # empty is not a request to switch topics
        # An answer to the calendar question is being given *now*, and "no"
        # has no trip vocabulary in it at all — declined, it would fall to the
        # classifier as a tiebreaker and strand a question with two buttons
        # under it.
        if self._is_pending_calendar_answer(query):
            return True
        low = query.strip().lower().rstrip("?.!")
        if low in self._HESITATION:
            return True
        if low in self._AFFIRMATIVE:
            return True
        if low in self._BARE_REFERENCES:
            return True
        # ⚠️ Multi-word cues are checked on the raw text, not the word set.
        # ``_OWNED_CUES`` is a word set, so a phrase like "things to do" could
        # never match it — the words "things" and "to" are both generic, and
        # "do" alone is far too broad (it matches "do I have a recipe...").
        # Checking phrases separately keeps the word set tight without losing
        # the natural phrasings people actually use.
        if any(phrase in low for phrase in self._OWNED_PHRASES):
            return True
        words = set(re.findall(r"[a-z']+", low))
        if words & self._OWNED_CUES:
            return True
        # Single-word *phrases* from the view set (e.g. "experiences") are
        # matched on word boundaries too, so a cue can never fire as a
        # substring — the "eat" in "weather" bug again.
        return self._has_cue(low, self._OWNED_CUES)

    #: Concrete subjects that belong to another part of the assistant.  Naming
    #: one is what makes a message *clearly* off-topic rather than merely
    #: unrecognised — the distinction decides whether the user gets a re-dispatch
    #: (somewhere useful) or an in-plugin prompt to clarify.
    #:
    #: Kept deliberately short, and that is a judgement not an oversight.  An
    #: earlier draft listed **weather** here, and *"what is the weather like"*
    #: -- asked mid-trip, as an aside rather than a topic change -- was refused
    #: instead of answered.  A word only belongs in this list if hearing it
    #: makes "the user has moved on" near-certain.  Weather, news, stocks and
    #: music are all things a person might ask *while* planning a drive.
    _OFF_TOPIC_SUBJECTS: frozenset[str] = frozenset({
        "recipe", "recipes", "email", "emails", "inbox", "calendar",
        "dentist", "groceries", "grocery", "password", "appointment",
        "prescription", "refill",
    })

    def _is_clearly_off_topic(self, query: str) -> bool:
        """Does this message name a concrete subject that is not the trip?

        Narrower than :meth:`owns_message`, on purpose.  ``owns_message``
        answers "should this go to the trip plugin at all?"; this answers "is
        the user plainly asking about something else?" — and only the second
        justifies refusing the message outright.

        Anything not clearly off-topic falls through to the ask, which names the
        active trip and offers examples.  That is the better failure: a user who
        asked something unrelated is told what the trip is and can redirect,
        rather than being told they are off-topic when they may not be.
        """
        if not query or not query.strip():
            return False
        words = set(re.findall(r"[a-z']+", query.strip().lower()))
        return bool(words & self._OFF_TOPIC_SUBJECTS)

    def __init__(
        self,
        llm_call: Callable[..., str] | None = None,
        config: "RoadTripPlannerConfig | None" = None,
        routing_service: Any = None,
        geocoding_service: Any = None,
        plan_store: Any = None,
        exit_store: Any = None,
        wiki_store: Any = None,
        calendar_store: Any = None,
    ) -> None:
        self._llm_call = llm_call
        self._config = config or RoadTripPlannerConfig()
        # Dependency-injection seams for the ground-truth services.  When left
        # as None they are built from config on first use.  Tests inject
        # stubs here rather than monkeypatching module globals, which keeps the
        # offline guarantee honest: a test can never accidentally reach the
        # network through this skill.
        self._routing_service = routing_service
        self._geocoding_service = geocoding_service
        # Same seam, for the plan store.  Without it a plan lives only for the
        # life of this process; the skill is a singleton, so ``_current_plan``
        # survives between queries but dies with the app.
        self._plan_store = plan_store
        # And for the exit corpus, which powers the overnight proposals.
        # Optional by design: the trip plans perfectly well without it.
        self._exit_store = exit_store
        # And for the wiki, where this trip's own page lives.
        #
        # ⚠️ The wiki — not ``memory.json`` — is where trip content belongs.
        # Shared memory is a flat key/value bag with no notion of a second
        # trip, so a second trip silently overwrites the first; the wiki gives
        # every trip a page keyed on its ``plan_id``. Optional, like the exit
        # corpus: a missing wiki means no trip page, not a failed trip.
        self._wiki_store = wiki_store
        # And for the calendar, where the trip itself lands when the traveller
        # says yes to "Do you want this added to your calendar?".
        #
        # ⚠️ **Injected, never built on demand.** With no store there is no
        # question: offering the event and then failing on "Yes" is worse than
        # saying nothing, and a test that injects nothing must not find a
        # picker waiting after an ordinary plan.
        self._calendar_store = calendar_store

        # Both halves of the current plan.  ``_current_plan`` is the dict the
        # LLM reconcile path and the existing actions consume; ``_current_trip_plan``
        # is the same trip as a :class:`TripPlan`, which is what ``get_table``
        # renders and what gets persisted.  They are built together in one place
        # so they cannot describe different trips.
        #
        # ⚠️ These two lines were **dead code** until now. They sat after the
        # ``return`` of ``_wiki()`` — a method inserted into the middle of
        # ``__init__`` — so a freshly constructed skill had neither attribute
        # until a plan happened to be built. It went unnoticed because the only
        # reads happened *after* an assignment: ``_restore_current_plan`` and
        # every action guard on truthiness, and ``getattr`` hid the rest.
        # Anything that must answer "is there an active plan?" before one has
        # been created now gets ``AttributeError`` instead of ``None``.
        self._current_plan: dict[str, Any] = {}
        self._current_trip_plan: Any = None
        # The overnight offer the traveller is currently answering, so the reply
        # is read against the list they were shown rather than a freshly
        # computed one that may have scrolled to a different day.
        self._pending_choice: dict[str, Any] | None = None
        self._pending_drive_increase: dict[str, str] | None = None
        self._pending_stop_move: dict[str, Any] | None = None
        # The plan this session *deliberately* took on — created by ``plan`` or
        # chosen with ``load_plan``.  Deliberately distinct from
        # ``_current_trip_plan``, which a restart silently restores: a restored
        # plan has not been shown to anyone yet, so offering it back is still a
        # question worth asking.  A plan the traveller just built or just picked
        # is not.
        self._session_plan_id: str | None = None

    def _wiki(self) -> Any:
        """Return the wiki store, or ``None`` when there is not one.

        Never raises. The wiki is a nice-to-have record of a trip; the trip
        itself must plan and render without it, exactly as a missing exit
        corpus does.
        """
        if self._wiki_store is None:
            try:
                from src.config import AppConfig
                from src.wiki.store import WikiStore

                # ⚠️ ``wiki_root`` sits directly on ``AppConfig`` — it is read
                # from the ``storage:`` *section of the YAML*, but it is not
                # nested under a ``.storage`` attribute. Written as
                # ``AppConfig.from_file().storage.wiki_root`` this raised
                # AttributeError on every call, the ``except`` swallowed it,
                # and the trip page was never written — with only an ``info``
                # line to say so.
                root = AppConfig.from_file().wiki_root
                self._wiki_store = WikiStore(root)
            except Exception as exc:  # noqa: BLE001 — optional by design
                logger.warning("Trip wiki unavailable: %s", exc)
                return None
        return self._wiki_store

    def _routing(self) -> Any:
        """Return the routing service, building it from config on demand."""
        if self._routing_service is None:
            from src.config import AppConfig
            from src.llm.routing import get_service

            self._routing_service = get_service(AppConfig.from_file().routing)
        return self._routing_service

    def _geocoding(self) -> Any:
        """Return the geocoding service, building it from config on demand."""
        if self._geocoding_service is None:
            from src.config import AppConfig
            from src.llm.geocoding import get_service

            self._geocoding_service = get_service(AppConfig.from_file().geocoding)
        return self._geocoding_service

    @staticmethod
    def _locality_label(place: Any) -> str:
        address = getattr(place, "address", None) or {}
        locality = next((
            str(address.get(key) or "").strip()
            for key in (
                "city", "town", "village", "municipality", "township",
                "hamlet", "suburb",
            )
            if address.get(key)
        ), "")
        if not locality:
            return ""
        state = str(address.get("state") or "").strip()
        state_abbrev = _ABBREV_BY_NAME.get(state.casefold(), state)
        if len(state_abbrev) == 2:
            state_abbrev = state_abbrev.upper()
        return f"{locality}, {state_abbrev}" if state_abbrev else locality

    def _boundary_location_label(
        self, route: Any, offset_s: float, *, origin: str
    ) -> str:
        """Describe a measured route point without changing its position."""
        point = route.point_at(offset_s)
        try:
            reverse = getattr(self._geocoding(), "reverse", None)
        except Exception as exc:  # noqa: BLE001 — labels never block a plan
            logger.info("Boundary geocoder unavailable: %s", exc)
            reverse = None
        primary = None
        if callable(reverse):
            try:
                primary = reverse(point.lat, point.lon)
            except Exception as exc:  # noqa: BLE001 — labels never block a plan
                logger.info("Boundary reverse lookup unavailable: %s", exc)
        locality = self._locality_label(primary) if primary is not None else ""
        if locality:
            return locality

        distance_m = float(route.distance_at(offset_s))
        before_labels: list[str] = []
        after_labels: list[str] = []
        if callable(reverse):
            total_m = float(route.total_distance_m)
            for delta_m in (25_000.0, 50_000.0):
                if distance_m > delta_m:
                    nearby = route.point_at_distance(distance_m - delta_m)
                    try:
                        label = self._locality_label(
                            reverse(nearby.lat, nearby.lon)
                        )
                        if label:
                            before_labels.append(label)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Nearby reverse lookup unavailable: %s", exc)
                if distance_m + delta_m < total_m:
                    nearby = route.point_at_distance(distance_m + delta_m)
                    try:
                        label = self._locality_label(
                            reverse(nearby.lat, nearby.lon)
                        )
                        if label:
                            after_labels.append(label)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Nearby reverse lookup unavailable: %s", exc)
                for before in before_labels:
                    for after in after_labels:
                        if before.casefold() != after.casefold():
                            return f"Between {before} and {after}"

        address = getattr(primary, "address", None) or {}
        county = str(address.get("county") or address.get("city_district") or "").strip()
        state = str(address.get("state") or "").strip()
        state_abbrev = _ABBREV_BY_NAME.get(state.casefold(), state)
        if len(state_abbrev) == 2:
            state_abbrev = state_abbrev.upper()
        region = f"{county}, {state_abbrev}" if county and state_abbrev else county or state_abbrev
        road = str(
            getattr(point, "snapped_name", "") or getattr(point, "name", "") or ""
        ).strip()
        route_miles = distance_m / 1609.344
        if region and road:
            return f"{region} ({road}, {route_miles:.0f} mi from {origin})"
        if region:
            return f"{region} ({route_miles:.0f} mi from {origin})"
        if road:
            return f"Near {road} ({route_miles:.0f} mi from {origin})"
        return f"About {route_miles:.0f} mi from {origin}"

    def _refresh_boundary_labels(self, trip_plan: Any) -> None:
        """Refresh both labels for every shared internal day boundary."""
        days = list(getattr(trip_plan, "days", None) or [])
        route = getattr(trip_plan, "route", None)
        for day in days:
            day.start_label = ""
            day.end_label = ""
        if route is None or len(days) < 2:
            return
        for day, next_day in zip(days, days[1:]):
            if abs(day.end_offset_s - next_day.start_offset_s) > 60.0:
                continue
            explicit = next((
                stop.label.strip()
                for stop in day.stops
                if getattr(getattr(stop, "kind", None), "value", "") == "overnight"
                and getattr(getattr(stop, "status", None), "value", "") != "skipped"
                and stop.label.strip()
            ), "")
            label = explicit or self._boundary_location_label(
                route,
                day.end_offset_s,
                origin=str(getattr(trip_plan, "route_origin", "") or "start"),
            )
            day.end_label = label
            next_day.start_label = label

    def _store(self) -> Any:
        """Return the plan store, building it from config on demand.

        Same lazy pattern as :meth:`_routing`, and for the same reason: the
        store opens a SQLite connection, and ``AppConfig.from_file()`` re-reads
        and re-prints ``app.yaml`` every call.  The module-global ``get_store()``
        caches both.
        """
        if self._plan_store is None:
            from src.llm.trip_plan import get_store

            self._plan_store = get_store()
        return self._plan_store

    def _exits(self) -> Any:
        """Return the exit corpus store, or ``None`` when it is not imported.

        Same lazy DI seam as the routing and plan stores, and the same
        discipline: **a missing corpus is not an error**. It means the
        road-trip data was never imported on this machine, so there is nothing
        to propose and the caller carries on driving. The plugin must not
        refuse to plan a trip because an optional dataset happens to be absent.
        """
        if self._exit_store is None:
            # The OpenInterstate corpus (plan step 3 cutover). The legacy
            # legacy crawl store is no longer read by the planner; any
            # failure here degrades to "no corpus" exactly as a missing
            # import always has.
            try:
                from src.llm.exits import get_interstate_store as get_exit_store

                self._exit_store = get_exit_store()
            except Exception as exc:  # noqa: BLE001 — corpus is optional detail
                logger.info("Interstate exit store unavailable: %s", exc)
                self._exit_store = None
        return self._exit_store

    def _save_current_plan(self, *, bump_revision: bool = False) -> Any:
        """Write the current :class:`TripPlan` to the store.

        Best-effort by design: a plan that cannot be saved (a read-only disk, a
        store seam left ``None`` in a test) is still a perfectly good plan to
        render for this session.  Failing the *plan* because the *archive* could
        not be written would trade a working answer for a confusing one.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is None:
            return None
        try:
            self._store().save_plan(trip_plan, bump_revision=bump_revision)
        except Exception as exc:  # noqa: BLE001 — persistence is not the answer
            logger.info("Could not save trip plan: %s", exc)
            return None
        return trip_plan

    def _restore_current_plan(self) -> Any:
        """Reload a plan when none is active, e.g. after a restart.

        The skill is a singleton, so ``_current_trip_plan`` is normally already
        set — this only does anything in a *new* process, which is precisely
        the case that used to lose the plan.

        The dict form is rebuilt from the ``TripPlan`` rather than stored
        separately, because two serialisations of one plan are two things that
        can disagree, and the dict is what the actions and the summary read.

        ⚠️ **Which** plan is restored matters. With several trips saved,
        "most recently updated" is a guess, and acting on a guess means editing
        the wrong trip — so the choice is stated in the log rather than made
        quietly, and :meth:`_active_plan_id` lets a caller ask.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is not None:
            return trip_plan
        try:
            store = self._store()
            candidates = store.list_plans(limit=1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read saved trip plans: %s", exc)
            return None
        if not candidates:
            return None
        trip_plan = candidates[0]
        self._current_trip_plan = trip_plan
        self._current_plan = self._plan_dict_from(trip_plan)
        logger.info(
            "Restored trip plan %s (%s) from the store as the active plan. "
            "If that is not the trip you meant, call load_plan with the "
            "plan_id you want.",
            trip_plan.plan_id, trip_plan.name,
        )
        return trip_plan

    @staticmethod
    def _plan_dict_from(trip_plan: Any) -> dict[str, Any]:
        """Project a stored :class:`TripPlan` back into the plan dict shape.

        Only the fields the actions and summary actually read, so a stored plan
        can answer ``get_plan`` without inventing fields nobody asked for.
        """
        days: list[dict[str, Any]] = []
        for day in getattr(trip_plan, "days", None) or []:
            stops = []
            for stop in getattr(day, "stops", None) or []:
                stops.append({
                    "type": getattr(getattr(stop, "kind", None), "value", "stop"),
                    "name": getattr(stop, "label", "") or "",
                    "source": getattr(stop, "source", "") or "",
                    "duration_min": int(round(
                        float(getattr(stop, "dwell_s", 0) or 0) / 60.0)),
                    "exit_ref": getattr(stop, "exit_ref", "") or "",
                    "exit_url": getattr(stop, "exit_url", "") or "",
                })
            days.append({
                "day": int(getattr(day, "day_index", 0)) + 1,
                "date": getattr(day, "date", "") or "",
                "start_label": getattr(day, "start_label", "") or "",
                "end_label": getattr(day, "end_label", "") or "",
                "depart_at": getattr(day, "depart_at", "") or "",
                "arrive_at": getattr(day, "arrive_at", "") or "",
                "driving_hours": round(
                    float(getattr(day, "drive_s", lambda: 0.0)()) / 3600.0, 2),
                "stops": stops,
                "notes": getattr(day, "notes", "") or "",
            })
        return {
            "source": "routing_service",
            "name": getattr(trip_plan, "name", "") or "",
            "origin": getattr(trip_plan, "route_origin", "") or "",
            "destination": getattr(trip_plan, "route_destination", "") or "",
            "via_points": list(
                getattr(trip_plan, "model_extra", {}).get("via_points", [])
            ),
            "total_distance_miles": round(
                float(getattr(getattr(trip_plan, "route", None),
                              "total_distance_m", 0.0) or 0.0) / 1609.344, 1),
            "total_driving_hours": round(
                sum(float(d.get("driving_hours") or 0.0) for d in days), 2),
            "days": days,
            "hotel_suggestions": [],
        }

    # -- SkillPlugin interface ----------------------------------------------

    def get_action_catalog(self) -> list[ActionCatalogEntry]:
        """The declared intent catalog — see ACTION_CATALOG."""
        return list(ACTION_CATALOG)

    def get_tool_schema(self) -> SkillSchema:
        # The action enum and its description are generated from
        # ACTION_CATALOG so the model's view, the extraction prompt and the
        # follow-up clamp all describe the same set of actions.  A hand-written
        # enum is how suggest_stay worked when routed by keyword and stayed
        # invisible to the model for months (see tests/test_road_trip_tool_schema.py).
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [entry.name for entry in ACTION_CATALOG],
                        "description": " ".join(
                            f"{entry.name}: {entry.description}."
                            for entry in ACTION_CATALOG
                        ),
                    },
                    "origin": {
                        "type": "string",
                        "description": "Starting city/location",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Ending city/location",
                    },
                    "via_points": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Ordered cities or locations the route must pass "
                            "through, when the user explicitly requests them "
                            "(e.g. [\"Sarnia, ON\"]). Do not infer these from "
                            "the departure time, season, or a preferred border "
                            "crossing."
                        ),
                    },
                    "travel_date": {
                        "type": "string",
                        "description": "ISO date of travel start",
                    },
                    "start_at": {
                        "type": "string",
                        "description": (
                            "Departure time for the first day, 'HH:MM' local "
                            "(e.g. '09:30'). Pass it only when the user states "
                            "one — 'leave at 9:30 instead of 8:00'. Omit to "
                            "keep the configured earliest departure."
                        ),
                    },
                    "return_date": {
                        "type": "string",
                        "description": "ISO date of return (for round trips)",
                    },
                    "max_drive_hours_per_day": {
                        "type": "number",
                        "description": (
                            "Maximum driving hours per day "
                            f"(default: {self._config.max_drive_hours_per_day:g})"
                        ),
                    },
                    "max_driving_days": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of driving days for the measured route",
                    },
                    "hotel_type": {
                        "type": "string",
                        "enum": ["budget", "mid-range", "luxury"],
                        "description": (
                            "Preferred hotel type "
                            f"(default: {self._config.default_hotel_type})"
                        ),
                    },
                    "local_currency": {
                        "type": "string",
                        "description": (
                            "ISO 4217 code for the destination's currency, "
                            "e.g. 'EUR'. When given, hotel costs are "
                            "converted into it using published reference "
                            "rates. Omit to leave costs in the home currency."
                        ),
                    },
                    "food_preferences": {
                        "type": "string",
                        "description": "Food preferences (e.g. 'family-friendly', 'vegetarian')",
                    },
                    "preferences": {
                        "type": "object",
                        "description": "Additional preferences",
                        "properties": {
                            "avoid_highways": {"type": "boolean"},
                            "scenic_route": {"type": "boolean"},
                            "pet_friendly": {"type": "boolean"},
                        },
                    },
                    "day": {
                        "type": "integer",
                        "description": "Day number, for add_stop / remove_stop",
                    },
                    "day_date": {
                        "type": "string",
                        "description": "Calendar date of a driving day, preferably ISO format",
                    },
                    "hours_less": {
                        "type": "number",
                        "minimum": 0,
                        "description": "Driving hours to reduce on the specified date",
                    },
                    "hours_more": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Driving hours to add to the specified date",
                    },
                    "shift_minutes": {
                        "type": "number",
                        "description": "Signed route-time shift for an existing meal or rest stop; positive is later, negative is earlier",
                    },
                    "stop_kind": {
                        "type": "string",
                        "enum": ["meal", "rest"],
                        "description": "Kind of existing stop to move",
                    },
                    "stop_id": {
                        "type": "string",
                        "description": "Exact active-plan stop id to move when already resolved",
                    },
                    "night_number": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "One-based overnight number, e.g. first night = 1",
                    },
                    "location": {
                        "type": "string",
                        "description": "Named location for an overnight boundary",
                    },
                    "stop_type": {
                        "type": "string",
                        "description": "Stop category, e.g. food, gas, lodging",
                    },
                    "meal": {
                        "type": "string",
                        "enum": ["breakfast", "lunch", "dinner", "snack"],
                        "description": "Meal context for meal alternatives or a meal-scoped venue preference",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["chain", "venue"],
                        "description": (
                            "For remember_meal_dislike / remember_meal_like: "
                            "'chain' matches every branch of a brand (the "
                            "default, and what a whole-brand statement means: "
                            "'no Starbucks'); 'venue' matches one specific "
                            "location only ('that McDonald's at exit 42' must "
                            "not blacklist every McDonald's)."
                        ),
                    },
                    "cuisine": {
                        "type": "string",
                        "description": (
                            "For remember_cuisine: the food class, e.g. "
                            "'seafood', 'thai', 'bbq'. A CLASS of food, not a "
                            "restaurant name — named venues go through "
                            "remember_meal_like/dislike instead."
                        ),
                    },
                    "polarity": {
                        "type": "string",
                        "enum": ["like", "dislike"],
                        "description": (
                            "For remember_cuisine: 'dislike' (never offer it) "
                            "or 'like' (nudge it up). Defaults to 'dislike'."
                        ),
                    },
                    "regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Region scope for remember_* preferences "
                            "(e.g. [\"ON\"], [\"Ontario\"], [\"PA\"]). The "
                            "preference then applies ONLY in those regions. "
                            "Omit for everywhere — which is what an "
                            "un-scoped statement means."
                        ),
                    },
                    "name": {
                        "type": "string",
                        "description": "Stop name, for add_stop / remove_stop",
                    },
                    "reason": {
                        "type": "string",
                        "description": (
                            "Why the user rejected a place, in their own "
                            "words, for remove_stop. Pass their sentence "
                            "verbatim — 'it's closed' makes the rejection "
                            "permanent without asking how long to remember "
                            "it. Omit it and the user will be asked."
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["day", "trip", "all"],
                        "description": (
                            "For remove_stop: how long to avoid the place. "
                            "'day' = just today, 'trip' = this trip only, "
                            "'all' = never suggest it again. Omit to let the "
                            "user be asked."
                        ),
                    },
                    "remember": {
                        "type": "boolean",
                        "description": (
                            "For remove_stop: false means 'not this time' — "
                            "remove it and record nothing. Default true."
                        ),
                    },
                    "choice": {
                        "type": "string",
                        "description": (
                            "The user's answer, for choose_stay, "
                            "choose_meal_venue, choose_scope and choose_calendar: a hotel "
                            "ref/name, one of 'scope:day', 'scope:trip', "
                            "'scope:all', or a plain yes/no. Pass what the "
                            "user said; the option ids and the plain words "
                            "('just today', 'all trips', 'yes') both work."
                        ),
                    },
                    "plan_id": {
                        "type": "string",
                        "description": "Plan identifier, for load/archive/revisions",
                    },
                    "label": {
                        "type": "string",
                        "description": (
                            "Optional label for an archived revision, e.g. "
                            "'the trip we actually took on 15 June 2025'"
                        ),
                    },
                },
                "required": ["action"],
            },
        )

    def _action_handlers(self) -> dict[str, Any]:
        """Every action name this skill dispatches, mapped to its handler.

        ⚠️ Extracted from a local in ``execute`` so it can be **compared
        against the tool schema in a test**. It was a dict literal buried in
        the method body, which is why the schema drifted: ``suggest_stay``,
        ``choose_stay``, ``choose_scope`` and ``active_plan`` all worked when
        routed by keyword and were invisible to the model, because the enum the
        model reads was never checked against this list.

        Keep the two in step — ``tests/test_road_trip_tool_schema.py`` fails if
        either side gains an action the other lacks.
        """
        return {
            "estimate_eta": self._estimate_eta,
            "plan": self._plan_trip,
            "add_stop": self._add_stop,
            "reduce_day_driving": self._reduce_day_driving,
            "increase_day_driving": self._increase_day_driving,
            "move_overnight": self._move_overnight,
            "move_stop_time": self._move_stop_time,
            "remove_stop": self._remove_stop,
            "get_plan": self._get_plan,
            "suggest_attractions": self._suggest_attractions,
            "get_table": self._get_table,
            "create_todos": self._create_todos,
            "list_plans": self._list_plans,
            "load_plan": self._load_plan,
            "active_plan": self._active_plan,
            "archive_plan": self._archive_plan,
            "revisions": self._revisions,
            "suggest_stay": self._suggest_stay,
            "choose_stay": self._choose_stay,
            "suggest_meal_venues": self._suggest_meal_venues,
            "choose_meal_venue": self._choose_meal_venue,
            "remember_meal_dislike": self._remember_meal_dislike,
            "remember_meal_like": self._remember_meal_like,
            "remember_cuisine": self._remember_cuisine,
            "choose_scope": self._choose_scope,
            "choose_calendar": self._choose_calendar,
            "choose_graduation": self._choose_graduation,
        }

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a road trip planning action.

        Before dispatch: the OpenInterstate bootstrap gate (plan §8.1/D6).
        When the corpus is missing (or still importing for the first time),
        ``plan`` returns the setup instructions verbatim instead of a
        fake-empty plan; ``estimate_eta`` and the persisted-plan actions are
        deliberately NOT gated — they never needed the corpus. A stale-data
        advisory, when due, is prepended to the first successful output of
        the session, once.
        """
        try:
            from src.llm.openinterstate_bootstrap import execute_gate

            blocker, advisory = execute_gate(action)
        except Exception:  # noqa: BLE001 — gate is never load-bearing
            logger.exception("OpenInterstate bootstrap gate failed")
            blocker, advisory = None, None
        if blocker:
            return {"success": False, "output": blocker, "data": None}
        dispatch = self._action_handlers()
        handler = dispatch.get(action)
        if handler is None:
            return {
                "success": False,
                "output": f"Unknown action: {action!r}. Available: {', '.join(sorted(dispatch))}",
                "data": None,
            }
        try:
            result = handler(**kwargs)
        except Exception as exc:
            # ⚠️ Logged at ERROR with the traceback.  This catch returns
            # ``success: False`` rather than raising, so an exception here is
            # invisible upstream — it arrives as "no verbatim reply" with no
            # indication that anything went wrong at all.  Observed live
            # 2026-10-04; ``logger.exception`` is what makes the traceback
            # reachable instead of inferred.
            logger.exception(
                "Road trip planner action %r failed. kwargs=%s", action,
                {k: v for k, v in kwargs.items() if not callable(v)},
            )
            return {"success": False, "output": str(exc), "data": None}
        if (
            advisory
            and isinstance(result, dict)
            and result.get("success")
            and result.get("output")
        ):
            result = {
                **result,
                "output": f"{advisory}\n\n{result['output']}",
            }
        return result

    # -- Actions -----------------------------------------------------------

    def _estimate_eta(
        self,
        origin: str = "",
        destination: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Measure one route without creating or persisting a trip plan."""
        if not origin or not destination:
            return {
                "success": False,
                "output": "Both origin and destination are required.",
                "data": None,
            }

        start_place = self._resolve_endpoint(origin)
        end_place = self._resolve_endpoint(destination)
        route = self._routing().route(
            (start_place.lat, start_place.lon),
            (end_place.lat, end_place.lon),
        )
        duration_minutes = max(1, round(float(route.total_duration_s) / 60))
        hours, minutes = divmod(duration_minutes, 60)
        duration_text = (
            f"{hours} hour{'s' if hours != 1 else ''} "
            f"and {minutes} minute{'s' if minutes != 1 else ''}"
            if hours
            else f"{minutes} minute{'s' if minutes != 1 else ''}"
        )
        start_label = str(getattr(start_place, "display_name", origin))
        end_label = str(getattr(end_place, "display_name", destination))
        return {
            "success": True,
            "output": (
                f"The measured drive from {start_label} to {end_label} is "
                f"about {duration_text}. This estimate does not include live traffic."
            ),
            "data": {
                "origin": start_label,
                "destination": end_label,
                "duration_minutes": duration_minutes,
                "source": "measured_route",
            },
        }

    def _plan_trip(
        self,
        origin: str = "",
        destination: str = "",
        travel_date: str = "",
        return_date: str = "",
        start_at: str = "",
        max_drive_hours_per_day: float | None = None,
        max_driving_days: int | None = None,
        via_points: list[str] | None = None,
        hotel_type: str | None = None,
        food_preferences: str = "",
        preferences: dict | None = None,
        local_currency: str = "",
        _allow_prior_offer: bool = True,
        **_: Any,
    ) -> dict[str, Any]:
        """Create a full road trip plan.

        ``_allow_prior_offer`` is set by :meth:`execute_from_query`, never by
        the extractor — it is not in the tool schema, so a model cannot emit
        it.  ``False`` means "this message is editing the trip already on
        screen", which is the one case where asking *would you rather load
        your saved plan?* is an interruption rather than a courtesy.
        """
        if not origin or not destination:
            return {
                "success": False,
                "output": "Both origin and destination are required.",
                "data": None,
            }

        if isinstance(via_points, str):
            via_points = [via_points]
        via_points = [
            point.strip() for point in (via_points or [])
            if isinstance(point, str) and point.strip()
        ]

        # ── A plan for this route may already exist ────────────────────────
        # Checked before anything expensive: the routing call and the ranking
        # calls are wasted work if the traveller was going to load last
        # year's plan anyway.  Offered, never auto-loaded — silently
        # substituting a saved itinerary for the one they asked for would
        # take the decision out of their hands, and a stale plan is exactly
        # the thing they may be trying to get away from.
        if _allow_prior_offer:
            offer = self._offer_prior_plan(
                origin,
                destination,
                plan_params={
                    "origin": origin,
                    "destination": destination,
                    "travel_date": travel_date,
                    "return_date": return_date,
                    "start_at": start_at,
                    "max_drive_hours_per_day": max_drive_hours_per_day,
                    "max_driving_days": max_driving_days,
                    "via_points": list(via_points),
                    "hotel_type": hotel_type,
                    "food_preferences": food_preferences,
                    "preferences": preferences,
                    "local_currency": local_currency,
                },
            )
            if offer is not None:
                return offer
        # Not offered — so a question left over from an earlier attempt must
        # not survive into a plan that is actually being built.
        self._drop_prior_plan_offer()

        current_set(
            ProgressStage.ROUTING, detail=f"{origin} → {destination}"
        )

        # An explicit ``None`` means "caller did not choose", so the
        # configured default applies.  A real value always wins — including 0,
        # which is a (bad but deliberate) choice the caller should be able to
        # make.  Hence the sentinel rather than a bare ``or``.
        daily_cap_explicit = max_drive_hours_per_day is not None
        if max_drive_hours_per_day is None:
            max_drive_hours_per_day = self._config.max_drive_hours_per_day
        if max_driving_days is not None and max_driving_days < 1:
            return {
                "success": False,
                "output": "The maximum number of driving days must be at least 1.",
                "data": None,
            }
        if not hotel_type:
            hotel_type = self._config.default_hotel_type
        if not local_currency:
            local_currency = self._config.default_local_currency

        # Prefer measured ground truth over an invented estimate.  Computed once
        # and reused, because it is the one genuinely expensive call in this
        # path (a cached route lookup plus two geocodes).
        computed = self._build_computed_plan(
            origin, destination, travel_date, max_drive_hours_per_day,
            start_at=start_at,
            via_points=via_points,
            max_driving_days=max_driving_days,
            daily_cap_explicit=daily_cap_explicit,
        )

        if computed and computed.get("constraint_error"):
            return {
                "success": False,
                "output": str(computed["constraint_error"]),
                "data": None,
            }

        if max_driving_days is not None and computed is None:
            return {
                "success": False,
                "output": (
                    "I could not verify the route, so I cannot confirm that it "
                    f"fits within {max_driving_days} driving days."
                ),
                "data": None,
            }

        if via_points and not computed:
            return {
                "success": False,
                "output": (
                    "I could not verify a route through "
                    f"{', '.join(via_points)}. The trip was not replanned; "
                    "please check the location or try another route point."
                ),
                "data": None,
            }

        # ``require_llm`` is about the QUALITY of the answer, not availability.
        # The no-LLM fallback used to be the empty template -- structurally
        # valid, with 0 miles and 0 driving hours, which reads as "done" in a
        # long summary.  A *computed* plan is measured and needs no LLM at all,
        # so it is exempt; only the placeholder is refused.
        if self._config.require_llm and not self._llm_call and not computed:
            return {
                "success": False,
                "output": (
                    "Road trip planning requires either the LLM (which is "
                    "unavailable; capabilities_plugins.road_trip_planner."
                    "require_llm is true) or a working routing service "
                    "(which could not resolve and route this trip). "
                    "Refusing to return a placeholder plan with no distance, "
                    "driving time, or hotels."
                ),
                "data": None,
            }

        # Prefer measured ground truth over an invented estimate.  The LLM is
        # still asked for the parts that are genuinely judgement -- hotels,
        # meals, attractions -- but its opinion about distance is discarded,
        # so what it says about how far it is cannot become how far it is.
        #
        # The measured facts are passed IN, so the narrative can be *told* the
        # schedule instead of inventing one.  Otherwise it is asked to "estimate
        # driving distance and time for each day" while a measured answer
        # already exists — and then its estimate is thrown away, which is waste
        # as well as an opportunity for a confident contradiction.
        if self._llm_call:
            current_set(
                ProgressStage.WRITING, detail="building your itinerary"
            )
            narrative = self._generate_plan_with_llm(
                origin, destination, travel_date, return_date,
                max_drive_hours_per_day, hotel_type, food_preferences,
                preferences,
                measured=computed,
            )
            plan = (
                self._reconcile_with_narrative(computed, narrative)
                if computed
                else narrative
            )
        elif computed:
            plan = computed
        else:
            plan = self._generate_simple_plan(
                origin, destination, travel_date, max_drive_hours_per_day,
            )

        # ── Advice from the exit corpus ───────────────────────────────
        # Three narrow ranking calls, each with its own progress label. Every
        # name they return already exists in ``data/interstates.db``, so the model
        # can only reorder — see ``_rank_places_near_day``.
        #
        # ⚠️ Never let advice failures break the plan. The schedule is already
        # correct and rendered; a missing suggestion is a smaller problem than
        # a failed trip.
        try:
            self._rank_places_near_day(plan.get("days") or [])
        except Exception as exc:  # noqa: BLE001
            logger.info("Place ranking skipped: %s", exc)

        # Convert any costed items into the trip's local currency using the
        # currency skill's public API — a direct call, so this costs no LLM
        # time and the figures are real rates rather than model guesses.
        if local_currency:
            current_set(
                ProgressStage.FETCHING, detail="converting to local currency"
            )
        plan = self._localise_costs(plan, local_currency)

        self._current_plan = plan

        # ── This trip's own wiki page ───────────────────────────────────
        # ⚠️ Deliberately the *wiki*, not shared memory. ``memory.json`` merges
        # into one dict and replaces ``memory.md`` wholesale, so a second trip
        # overwrites the first — and a stale itinerary then reaches the
        # calculator, email and wiki. Here it is keyed on ``plan_id``, so two
        # trips coexist and neither pollutes the main system.
        #
        # Written from the plan's own measured fields. No LLM, because this is
        # a record of what was decided, not prose about it.
        try:
            self._record_trip_page(plan, origin=origin, destination=destination)
        except Exception as exc:  # noqa: BLE001 — a record is not the trip
            # ⚠️ ``warning``, not ``info``. This call was originally wired with
            # the wrong keyword and the resulting ``TypeError`` vanished into
            # an ``info`` log — the trip planned fine, the page silently never
            # appeared, and nothing looked broken. A swallowed exception that
            # returns success is the worst failure mode available.
            logger.warning("Could not record the trip page: %s", exc)

        # ── The reply is rendered, not written ───────────────────────────
        # ⚠️ This used to be prose composed here and handed to the model to
        # rephrase. That handed the itinerary's wording to the same small
        # model that had already invented a 3-hour National Mall stop, and a
        # reply that reads well is exactly what makes a wrong number survive
        # review. The user asked for this to be code-rendered.
        #
        # So the text below is produced by ``plan_render`` from the
        # ``TripPlan`` — the same function the table action uses. There is no
        # second place where a time or a stop is written by hand, and no LLM in
        # the path between the route and the sentence describing it.
        reply = self._render_reply(plan, origin, destination)

        # ── The calendar ────────────────────────────────────────────────
        # Asked here — once, when the plan first has a date *and* a start
        # time — or answered by keeping an already-approved event in step with
        # a departure the traveller has since moved. Both are appended to the
        # reply as well as offered as buttons, because a chat channel cannot
        # draw a picker and must still be able to answer.
        question = self._offer_calendar()
        # Graduation second: one question per reply, and only when the
        # calendar did not take the slot. _offer_graduation also vetoes on a
        # pending choice itself — belt and braces, because a stranded picker
        # is unrecoverable from the traveller's side.
        if not question:
            question = self._offer_graduation()
        # The plan in front of the traveller is now one they asked for, so it
        # stops being a candidate to offer back to them.
        self._session_plan_id = str(
            getattr(self._current_trip_plan, "plan_id", "") or ""
        ) or None
        result: dict[str, Any] = {
            "success": True,
            "output": f"{reply}\n\n{question}" if question else reply,
            "data": plan,
        }
        if question:
            result["needs_choice"] = self._pending_choice
        return result

    def _record_trip_page(
        self, plan: dict[str, Any], *, origin: str, destination: str
    ) -> bool:
        """Write this trip's own wiki page from the plan's measured fields.

        Every number below comes from the routing engine via the plan dict.
        **No LLM is involved**, deliberately: this page is the record of what
        was decided, and the earlier version of this codebase proved that a
        small model asked to *describe* a plan will happily invent a three-hour
        National Mall stop that the schedule does not contain.

        Renders only what the plan actually says. A day with no chosen hotel
        gets no hotel line rather than an "unspecified" one, which is what put
        ``{"name": "unspecified"}`` into memory and then into the weather
        skill's idea of where the user lives.
        """
        from src.plugins.skills.trip_memory import write_trip_page

        trip_plan = self._current_trip_plan
        if trip_plan is None:
            return False
        plan_id = str(getattr(trip_plan, "plan_id", "") or "")
        if not plan_id:
            return False

        # Tier 0: the plan is a structured object already in hand, so its
        # meal venues become observations here — zero LLM, zero regex, no
        # queue. Idempotent (source = plan:<plan_id>), so re-saving an
        # edited plan bumps nothing it already recorded. Best-effort: a
        # page that cannot be written must not fail the plan that produced
        # it, which is the standing rule for every wiki write in this file.
        try:
            from src.plugins.skills.trip_memory import harvest_plan_observations

            harvest_plan_observations(self._wiki(), trip_plan)
        except Exception as exc:  # noqa: BLE001 — observation is never load-bearing
            logger.info("Plan venue harvest skipped: %s", exc)

        lines = [
            f"# {origin} → {destination}",
            "",
            f"- **Distance:** ~{plan.get('total_distance_miles')} mi",
            f"- **Driving:** ~{plan.get('total_driving_time') or plan.get('total_driving_hours')}",
        ]
        days = plan.get("days") or []
        if days:
            lines.append(f"- **Days:** {len(days)}")
        lines.append("")

        for day in days:
            number = day.get("day")
            date = day.get("date") or ""
            depart = (day.get("depart_at") or "")[:16].replace("T", " ")
            arrive = (day.get("arrive_at") or "")[:16].replace("T", " ")
            lines.append(
                f"## Day {number}" + (f" — {date}" if date else "")
            )
            lines.append(f"- {day.get('start') or '?'} → {day.get('end') or '?'}")
            if depart and arrive:
                lines.append(f"- Depart {depart}, arrive {arrive}")
            drive = day.get("driving_time") or ""
            miles = day.get("distance_miles")
            if drive or miles:
                lines.append(f"- {drive}" + (f" ({miles} mi)" if miles else ""))
            # Only what the plan holds. An overnight with no chosen hotel is
            # simply an overnight, not a hotel with a placeholder name.
            hotel = day.get("hotel") or {}
            hotel_name = str(hotel.get("name") or "").strip()
            if hotel_name and hotel_name.lower() != "unspecified":
                lines.append(f"- Staying: {hotel_name}")
            for place in day.get("suggested_places") or []:
                name = str(place.get("name") or "").strip()
                if name:
                    reason = str(place.get("reason") or "").strip()
                    lines.append(f"- Suggested: {name}" + (f" — {reason}" if reason else ""))
            lines.append("")

        return write_trip_page(
            self._wiki(),
            plan_id,
            title=f"{origin} to {destination} Road Trip",
            body="\n".join(lines),
            metadata={
                "origin": origin,
                "destination": destination,
                "distance_miles": plan.get("total_distance_miles"),
            },
        )

    def _render_reply(
        self, plan: dict[str, Any], origin: str, destination: str
    ) -> str:
        """Render the reply for a freshly computed plan.

        Prefers the measured ``TripPlan`` and its table.  Falls back to a
        minimal line for the LLM-only and simple-plan paths, which build a dict
        rather than a positioned plan — better an honest one-liner than a
        spurious "no plan".
        """
        from src.llm.plan_render import render_markdown_table, render_summary_table

        trip_plan = self._current_trip_plan
        table = ""
        if trip_plan is not None and getattr(trip_plan, "days", None):
            table = render_summary_table(trip_plan) or render_markdown_table(trip_plan)

        total_days = len(plan.get("days", []))
        total_miles = plan.get("total_distance_miles", 0)
        total_hours = plan.get("total_driving_hours", 0)
        measured = plan.get("source") == "routing_service"

        via_points = plan.get("via_points") or []
        via_label = f" (via {' → '.join(via_points)})" if via_points else ""
        header = (
            f"**{origin} → {destination}**{via_label} — "
            f"~{total_miles} mi, ~{total_hours}h driving"
        )
        if measured:
            # A measured plan and an invented one carry different confidence,
            # so they must not be phrased identically.
            header += (
                "\n\n_Distances and times are measured from the road network; "
                "they exclude traffic and construction._"
            )

        if not table:
            return header

        # The legs at a glance, then the offer of detail. Both views are the
        # same renderer with two columns removed, so the detail can never
        # disagree with the summary the user just read.
        parts = [
            f"{header}\n\n{table}",
        ]

        # ── Somewhere to stay ──────────────────────────────────────────────
        # ⚠️ Added 2026-10-04. A Baltimore→Raleigh plan *found* three real
        # hotels beside I-95 exit 51 where day 1 ends, and the user saw none of
        # them: the corpus ranking writes ``suggested_places``, and this
        # renderer printed only the header and the table.
        #
        # The fix is to read the **same** source the picker reads
        # (``_propose_overnight``), not to re-derive a list here. Two code
        # paths computing "where should I sleep" is precisely how the summary
        # and the picker end up recommending different hotels — and the user
        # would have no way to tell which one the choice applies to.
        #
        # Advice, not schedule: these are real properties near the overnight
        # point, offered rather than chosen. Picking one is ``choose_stay``.
        stay_line = self._stay_summary_line()
        if stay_line:
            parts.append(stay_line)

        if float(total_hours or 0) > 5.0:
            parts.append(
                "Meal and rest stops are planned automatically when suitable "
                "stops are available."
            )
            if total_days > 1:
                parts.append(
                    "You can also ask me to adjust the overnight stopping points."
                )

        parts.append(
            "Ask for the **details** to see every stop, with exact times, "
            "exits and distances."
        )
        return "\n\n".join(parts)

    def _stay_summary_line(self) -> str:
        """One line naming the overnight options, or ``""`` when there are none.

        Reads ``_propose_overnight`` — the same call behind ``suggest_stay`` —
        so the hotels named in the plan reply and the hotels in the picker are
        the identical ordered list. Naming the *first* one only is deliberate:
        this is a summary, the picker is where the choice happens, and
        reproducing a five-item list here would make the reply a wall.
        """
        if not self._current_plan:
            return ""
        days = self._current_plan.get("days") or []
        if len(days) < 2:
            return ""  # one-day trip: no overnight to fill
        try:
            index = 0
            for position in range(len(days) - 1):
                if self._propose_overnight(position) is not None:
                    index = position
                    break
            request = self._propose_overnight(index)
        except Exception as exc:  # noqa: BLE001 — advice is never load-bearing
            logger.info("Stay summary unavailable: %s", exc)
            return ""
        if not request:
            return ""
        options = request.get("options") or []
        if not options:
            return ""
        names = [
            str(opt.get("label") or opt.get("name") or "").strip()
            for opt in options[:3]
        ]
        names = [n for n in names if n]
        if not names:
            return ""
        # ``propose_overnight`` carries the provenance fields, not a place
        # name: the exit the options came from, and its state.
        exit_ref = str(request.get("exit_ref") or "").strip()
        where = f" near {exit_ref}" if exit_ref else ""
        return (
            f"**Where to stay the first night{where}:**\n"
            + "\n".join(f"- {n}" for n in names)
        )

    def _localise_costs(
        self, plan: dict[str, Any], local_currency: str
    ) -> dict[str, Any]:
        """Convert costed items in *plan* into the trip's local currency.

        A **direct call** into the currency skill (:mod:`src.llm.currency`),
        so a trip budget uses real published rates instead of whatever the
        planning model invented, and at no LLM cost.

        Failures are non-fatal by design: a trip plan without converted costs
        is far more useful than no plan because a rate lookup failed, and the
        original figures are left untouched rather than replaced by a guess.
        Every conversion records its rate, date, and age so the summary can
        state that the figures are reference rates.
        """
        if not local_currency:
            return plan

        try:
            from src.llm.currency import RateError, get_service
            service = get_service()
        except Exception as exc:  # skill not configured / import problem
            logger.warning("Cost localisation unavailable: %s", exc)
            return plan

        # Copy so a failure part-way cannot leave a half-converted plan.
        converted = dict(plan)
        conversions: list[dict[str, Any]] = []

        for hotel in converted.get("hotel_suggestions", []):
            if not isinstance(hotel, dict):
                continue
            # The planner emits costs in the traveller's home currency.
            # A missing or non-numeric price is skipped rather than
            # converted — otherwise "price unknown" would silently become a
            # confident-looking 0.00 in the trip budget.
            try:
                nightly = float(hotel.get("nightly_rate"))
            except (TypeError, ValueError):
                continue
            if nightly <= 0:
                continue
            try:
                result = service.convert(nightly, local_currency)
            except (RateError, ValueError, TypeError) as exc:
                logger.info("Skipping cost conversion for %r: %s",
                            hotel.get("name"), exc)
                continue
            hotel["nightly_rate_original"] = hotel.get("nightly_rate")
            hotel["nightly_rate"] = result["result"]
            hotel["currency"] = local_currency
            conversions.append({
                "item": hotel.get("name", "hotel"),
                "original": hotel["nightly_rate_original"],
                "converted": result["result"],
                "currency": local_currency,
                "rate": result["rate"],
                "as_of": result.get("as_of", ""),
                "age_hours": result.get("age_hours", 0.0),
            })

        if conversions:
            converted["cost_conversions"] = conversions
            total = sum(
                c["converted"] * c.get("nights", 1) for c in conversions
            )
            converted["total_lodging_estimate"] = {
                "amount": round(total, 2),
                "currency": local_currency,
                "note": (
                    "Reference rates, not the rate a card issuer will apply."
                ),
            }

        return converted

    def _add_stop(
        self,
        stop_type: str = "attraction",
        name: str = "",
        location: str = "",
        day: int = 1,
        duration: str = "1 hour",
        notes: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Add a stop to an existing plan.

        ``day`` is matched against the plan's day number.  The loop variable is
        deliberately NOT called ``day``: doing so shadows the parameter, so the
        comparison below degenerates to ``dict == dict`` (always true) and the
        stop silently lands on Day 1 no matter which day was asked for.
        """
        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }

        stop = {
            "type": stop_type,
            "name": name or "Unnamed stop",
            "location": location,
            "duration": duration,
            "notes": notes,
        }

        available = [
            entry.get("day")
            for entry in self._current_plan.get("days", [])
            if entry.get("day") is not None
        ]
        if not available:
            # Previously this reported success and threw the stop away.
            return {
                "success": False,
                "output": (
                    "The current plan has no days, so there is nowhere to "
                    "add the stop. Re-plan first."
                ),
                "data": None,
            }
        if day not in available:
            return {
                "success": False,
                "output": (
                    f"No Day {day} in the current plan "
                    f"(days: {', '.join(str(d) for d in available)})."
                ),
                "data": None,
            }

        for entry in self._current_plan["days"]:
            if entry.get("day") == day:
                entry.setdefault("stops", []).append(stop)
                break

        # Write through to the TripPlan as well.
        #
        # ⚠️ The dict and the TripPlan are two serialisations of one plan, and
        # until now only the dict was touched — so an added stop appeared in
        # ``get_plan`` and then vanished on the next render, because the table
        # is derived from the TripPlan.  Two representations that can disagree
        # will eventually disagree.
        self._append_stop_to_trip_plan(day, stop_type, name, duration, notes, location)

        return {
            "success": True,
            "output": f"Added {stop_type} '{name}' to Day {day}.",
            "data": stop,
        }

    def _append_stop_to_trip_plan(
        self,
        day: int,
        stop_type: str,
        name: str,
        duration: str,
        notes: str,
        location: str,
    ) -> None:
        """Add the stop to the positioned plan, then re-derive and re-save.

        Re-deriving is what keeps the day's arithmetic honest: a stop with a
        dwell pushes the arrival time out, and a plan whose Finish column
        ignores a stop it is displaying is precisely the desync this project
        has already fixed once.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is None:
            # The LLM-only / simple-plan paths build a dict with no positioned
            # plan behind it, so there is nothing to write through to.
            return

        from src.llm.plan_render import derive_days
        from src.llm.trip_plan import PlanStop, StopKind, _coerce_enum

        plan_day = None
        for candidate in getattr(trip_plan, "days", None) or []:
            if int(getattr(candidate, "day_index", -1)) + 1 == int(day):
                plan_day = candidate
                break
        if plan_day is None:
            return

        # Place it at the end of the day's driving unless told otherwise, so a
        # stop added without a position lands somewhere sensible rather than on
        # top of the origin.
        offset = float(getattr(plan_day, "end_offset_s", 0.0) or 0.0)
        # "food" is the word the actions and the LLM both use, but the enum
        # spells it MEAL.  Map the common synonyms so an added stop is not
        # silently filed under a generic kind.
        kind_text = {
            "food": "meal", "restaurant": "meal", "meal": "meal",
            "gas": "gas", "fuel": "gas", "petrol": "gas",
            "hotel": "overnight", "lodging": "overnight", "motel": "overnight",
            "campground": "overnight", "break": "rest", "rest": "rest",
        }.get(str(stop_type or "").strip().lower(), str(stop_type or ""))
        kind = _coerce_enum(StopKind, kind_text, StopKind.TIMING)
        plan_day.stops.append(PlanStop(
            stop_id=f"user-{stop_type}-{int(offset)}-{len(plan_day.stops)}",
            kind=kind,
            offset_s=offset,
            label=name or "Unnamed stop",
            dwell_s=int(round((_parse_duration_min(duration) or 0.0) * 60.0)),
            # ``user`` is the point of this: an automatic stop and a chosen one
            # must never read the same.
            source="user",
            # ⚠️ ``meal`` names the sitting, not the venue, and is only
            # meaningful for a meal. Writing a URL there put a source link in a
            # field that renders as a meal — provenance, mislabelled. A venue's
            # location goes in ``exit_ref`` and its source link in ``exit_url``,
            # both of which the renderer already shows.
            meal=str(location) if kind is StopKind.MEAL else "",
            exit_ref=str(notes or ""),
            exit_url=str(location or ""),
        ))

        # Recompute the clock so the new dwell is reflected, and persist.
        from src.llm.plan_render import _first_day_date

        start_date = _first_day_date(trip_plan) or None
        derive_days(trip_plan, config=self._config, start_date=start_date)
        self._save_current_plan(bump_revision=True)

        # And keep the dict in step, so the two really are one plan.
        self._current_plan = self._plan_dict_from(trip_plan)

    def _reduce_day_driving(
        self,
        day_date: str = "",
        hours_less: float = 0.0,
        **_: Any,
    ) -> dict[str, Any]:
        """Shorten one dated day and reflow the remaining route under its cap."""
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is None or trip_plan.route is None:
            return {"success": False, "output": "There is no measured route to adjust.", "data": None}
        matches = [
            day for day in trip_plan.days
            if str(day.date or "")[:10] == str(day_date or "")[:10]
        ]
        if len(matches) != 1:
            return {
                "success": False,
                "output": f"I could not identify one driving day on {day_date or 'that date'}.",
                "data": None,
            }
        try:
            reduction_s = float(hours_less) * 3600.0
        except (TypeError, ValueError):
            reduction_s = 0.0
        target = matches[0]
        current_s = target.drive_s()
        if reduction_s <= 0 or reduction_s >= current_s:
            return {
                "success": False,
                "output": "The reduction must be positive and shorter than that day's drive.",
                "data": None,
            }

        from src.llm.trip_plan import PlanDay, StopKind

        model_extra = trip_plan.model_extra or {}
        cap_hours = float(
            model_extra.get("max_drive_hours_per_day")
            or self._config.max_drive_hours_per_day
        )
        cap_s = min(cap_hours, float(self._config.drive_hours_hard_max)) * 3600.0
        max_days = model_extra.get("max_driving_days")
        target_index = target.day_index
        route_end_s = float(trip_plan.route.total_duration_s)
        new_target_end = target.start_offset_s + current_s - reduction_s
        if new_target_end >= route_end_s:
            return {
                "success": False,
                "output": "That date is already at the end of the route and cannot be shortened this way.",
                "data": None,
            }

        old_days = list(trip_plan.days)
        old_days_snapshot = [
            (day.start_offset_s, day.end_offset_s) for day in old_days
        ]
        old_stops = [
            (day.day_index, stop)
            for day in old_days
            for stop in day.stops
        ]
        target.end_offset_s = new_target_end
        extra_s = reduction_s
        suffix_lengths: list[float] = []
        for day in old_days[target_index + 1:]:
            old_length = day.drive_s()
            extension = min(extra_s, max(0.0, cap_s - old_length))
            suffix_lengths.append(old_length + extension)
            extra_s -= extension

        cursor_s = new_target_end
        suffix_days = old_days[target_index + 1:]
        for day, length_s in zip(suffix_days, suffix_lengths):
            day.start_offset_s = cursor_s
            day.end_offset_s = cursor_s + length_s
            cursor_s = day.end_offset_s

        while cursor_s < route_end_s - 1.0:
            if max_days is not None and len(old_days) >= int(max_days):
                # Restore the original windows; a failed edit must not leave a
                # partial schedule in memory.
                for old_day, saved in zip(old_days, old_days_snapshot):
                    old_day.start_offset_s, old_day.end_offset_s = saved
                return {
                    "success": False,
                    "output": (
                        f"That reduction would exceed the {max_days}-day limit. "
                        "Keep the current schedule or allow another driving day."
                    ),
                    "data": None,
                }
            length_s = min(cap_s, route_end_s - cursor_s)
            previous_date = old_days[-1].date if old_days else ""
            next_date = _add_days(previous_date, 1) if previous_date else ""
            old_days.append(PlanDay(
                day_index=len(old_days),
                date=next_date,
                start_offset_s=cursor_s,
                end_offset_s=cursor_s + length_s,
            ))
            cursor_s += length_s

        trip_plan.days = old_days
        self._reassign_plan_stops(trip_plan, old_stops, overnight_days=True)
        self._refresh_derived_lattice_stops(trip_plan)
        return self._finish_schedule_edit(
            trip_plan,
            f"Reduced driving on {day_date} by {hours_less:g} hours.",
        )

    def _move_overnight(
        self,
        location: str = "",
        night_number: int | None = None,
        day_date: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Move one overnight boundary to the nearest point on the route."""
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is None or trip_plan.route is None:
            return {"success": False, "output": "There is no measured route to adjust.", "data": None}
        if not location:
            return {"success": False, "output": "Name the place for the overnight stop.", "data": None}

        if night_number is not None:
            day_index = int(night_number) - 1
        else:
            matches = [
                day.day_index for day in trip_plan.days
                if str(day.date or "")[:10] == str(day_date or "")[:10]
            ]
            if len(matches) != 1:
                return {
                    "success": False,
                    "output": f"I could not identify one overnight for {day_date or 'that date'}.",
                    "data": None,
                }
            day_index = matches[0]
        if day_index < 0 or day_index >= len(trip_plan.days) - 1:
            return {
                "success": False,
                "output": "That day has no overnight boundary to move.",
                "data": None,
            }

        try:
            place = self._resolve_endpoint(location)
        except Exception as exc:  # noqa: BLE001 — never move to an unverified place
            return {"success": False, "output": f"I could not verify {location!r}: {exc}", "data": None}
        offset_s = trip_plan.route.offset_of(
            place.lat, place.lon, max_detour_m=25_000.0,
        )
        if offset_s is None:
            return {
                "success": False,
                "output": (
                    f"{location} is not close enough to the measured route "
                    "to place an overnight stop there."
                ),
                "data": None,
            }

        from src.llm.trip_plan import PlanStop, StopKind

        day = trip_plan.days[day_index]
        next_day = trip_plan.days[day_index + 1]
        if not day.start_offset_s < offset_s < next_day.end_offset_s:
            return {
                "success": False,
                "output": f"{location} would leave no driving time on one of the adjacent days.",
                "data": None,
            }

        old_stops = [
            (candidate.day_index, stop)
            for candidate in trip_plan.days
            for stop in candidate.stops
            if not (
                candidate.day_index == day_index
                and stop.kind is StopKind.OVERNIGHT
            )
        ]
        day.end_offset_s = float(offset_s)
        next_day.start_offset_s = float(offset_s)
        overnight = PlanStop(
            stop_id=f"user-overnight-{day_index}-{int(offset_s)}",
            kind=StopKind.OVERNIGHT,
            offset_s=float(offset_s),
            label=place.display_name.split(",")[0] or location,
            lat=place.lat,
            lon=place.lon,
            source="user",
        )
        old_stops.append((day_index, overnight))
        self._reassign_plan_stops(trip_plan, old_stops, overnight_days=False)
        self._refresh_derived_lattice_stops(trip_plan)
        return self._finish_schedule_edit(
            trip_plan,
            f"Moved night {day_index + 1}'s stopping point to {overnight.label}.",
        )

    def _increase_day_driving(
        self,
        day_date: str = "",
        hours_more: float = 0.0,
        **_: Any,
    ) -> dict[str, Any]:
        """Move one measured day boundary later, borrowing from the next day."""
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is None or trip_plan.route is None:
            return {"success": False, "output": "There is no measured route to adjust.", "data": None}
        matches = [
            (index, day) for index, day in enumerate(trip_plan.days)
            if str(day.date or "")[:10] == str(day_date or "")[:10]
        ]
        if len(matches) != 1:
            return {
                "success": False,
                "output": f"I could not identify one driving day on {day_date or 'that date'}.",
                "data": None,
            }
        day_index, day = matches[0]
        if day_index >= len(trip_plan.days) - 1:
            return {
                "success": False,
                "output": "That is the last driving day, so there is no following day to borrow time from.",
                "data": None,
            }
        try:
            increase_s = float(hours_more) * 3600.0
        except (TypeError, ValueError):
            increase_s = 0.0
        next_day = trip_plan.days[day_index + 1]
        current_s = day.drive_s()
        next_s = next_day.drive_s()
        if increase_s <= 0:
            return {
                "success": False,
                "output": "The added driving time must be positive.",
                "data": None,
            }
        if day.end_offset_s != next_day.start_offset_s:
            return {
                "success": False,
                "output": "Those driving days are not contiguous, so I left the schedule unchanged.",
                "data": None,
            }
        if increase_s >= next_s:
            return {
                "success": False,
                "output": "That would leave no driving time on the following day.",
                "data": None,
            }

        model_extra = trip_plan.model_extra or {}
        cap_hours = float(
            model_extra.get("max_drive_hours_per_day")
            or self._config.max_drive_hours_per_day
        )
        cap_s = min(cap_hours, float(self._config.drive_hours_hard_max)) * 3600.0
        if current_s + increase_s > cap_s + 1.0:
            return {
                "success": False,
                "output": (
                    f"That would put {day.date} over the {cap_hours:g}-hour daily driving limit."
                ),
                "data": None,
            }

        old_stops = [
            (candidate.day_index, stop)
            for candidate in trip_plan.days
            for stop in candidate.stops
        ]
        day.end_offset_s += increase_s
        next_day.start_offset_s += increase_s
        self._reassign_plan_stops(trip_plan, old_stops, overnight_days=False)
        self._refresh_derived_lattice_stops(trip_plan)
        self._pending_drive_increase = None
        return self._finish_schedule_edit(
            trip_plan,
            f"Added {hours_more:g} hours of driving on {day_date}.",
        )

    def _move_stop_time(
        self,
        stop_id: str = "",
        stop_kind: str = "",
        day_date: str = "",
        day: int | None = None,
        meal: str = "",
        shift_minutes: float | None = None,
        direction: str = "",
        location: str = "",
        avoid_location: str = "",
        stop_ordinal: int | None = None,
        target_offset_s: float | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Move one meal/rest stop without changing the day's route window."""
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is None or trip_plan.route is None:
            return {"success": False, "output": "There is no measured route to adjust.", "data": None}

        from src.llm.trip_plan import StopKind, StopStatus

        kind_value = "meal" if meal else str(stop_kind or "").casefold()
        if kind_value not in {"meal", "rest"}:
            return {"success": False, "output": "I can move a meal or a break stop.", "data": None}
        expected_kind = StopKind.MEAL if kind_value == "meal" else StopKind.REST
        if not meal and kind_value == "meal":
            meal = ""

        candidates: list[tuple[Any, Any]] = []
        for plan_day in trip_plan.days:
            if day is not None and int(plan_day.day_index) + 1 != int(day):
                continue
            if day_date and str(plan_day.date or "")[:10] != str(day_date)[:10]:
                continue
            for stop in plan_day.stops:
                if stop.kind is not expected_kind or stop.status is StopStatus.SKIPPED:
                    continue
                if stop_id and str(stop.stop_id) != str(stop_id):
                    continue
                if meal and str(getattr(stop, "meal", "")).casefold() != str(meal).casefold():
                    continue
                candidates.append((plan_day, stop))

        if avoid_location and kind_value == "rest":
            from src.llm.place_ranking import normalise_name
            normalized_avoidance = normalise_name(avoid_location)
            matching_stops = [
                item for item in candidates
                if normalized_avoidance
                and normalized_avoidance in normalise_name(item[1].label)
            ]
            if matching_stops:
                candidates = matching_stops

        if stop_ordinal is not None and kind_value == "rest":
            candidates.sort(key=lambda item: float(item[1].offset_s))
            index = int(stop_ordinal) - 1
            candidates = [candidates[index]] if 0 <= index < len(candidates) else []

        if len(candidates) > 1:
            self._pending_stop_move = {
                "stop_kind": kind_value,
                "meal": meal,
                "day_date": day_date,
                "day": day,
                "shift_minutes": shift_minutes,
                "direction": direction,
                "location": location,
                "avoid_location": avoid_location,
                "candidate_ids": [str(stop.stop_id) for _, stop in candidates],
            }
            choices = [
                f"Day {plan_day.day_index + 1} ({plan_day.date or 'date unknown'}): {stop.label}"
                for plan_day, stop in candidates
            ]
            return {
                "success": False,
                "needs_input": True,
                "output": "Which stop should I move?\n" + "\n".join(
                    f"{index}. {label}" for index, label in enumerate(choices, 1)
                ),
                "data": None,
            }
        if not candidates:
            return {
                "success": False,
                "output": "I couldn't identify that meal or break in the active plan.",
                "data": None,
            }

        plan_day, stop = candidates[0]
        if shift_minutes is None and not location:
            self._pending_stop_move = {
                "stop_id": str(stop.stop_id),
                "stop_kind": kind_value,
                "meal": meal,
                "day_date": str(plan_day.date or ""),
                "day": int(plan_day.day_index) + 1,
                "direction": direction,
                "location": location,
                "avoid_location": avoid_location,
            }
            if direction:
                question = f"How many minutes should I move this {kind_value} {direction}?"
            else:
                question = f"How far, and in which direction, should I move this {kind_value}?"
            return {"success": False, "needs_input": True, "output": question, "data": None}

        if shift_minutes is not None and not direction and not location and target_offset_s is None:
            self._pending_stop_move = {
                "stop_id": str(stop.stop_id),
                "stop_kind": kind_value,
                "meal": meal,
                "day_date": str(plan_day.date or ""),
                "day": int(plan_day.day_index) + 1,
                "shift_minutes": float(shift_minutes),
                "location": "",
            }
            return {
                "success": False,
                "needs_input": True,
                "output": "Should I move it earlier or later?",
                "data": None,
            }

        shift_s = float(shift_minutes or 0.0) * 60.0
        if direction.casefold() in {"earlier", "early", "sooner", "back"}:
            shift_s = -abs(shift_s)
        elif direction.casefold() in {"later", "late", "forward", "on"}:
            shift_s = abs(shift_s)
        target_s = (
            float(target_offset_s)
            if target_offset_s is not None else float(stop.offset_s) + shift_s
        )
        if kind_value == "meal":
            lower = max(
                (float(item.offset_s) for item in plan_day.stops
                 if item.kind is StopKind.MEAL and item.offset_s < stop.offset_s),
                default=float(plan_day.start_offset_s),
            )
            upper = min(
                (float(item.offset_s) for item in plan_day.stops
                 if item.kind is StopKind.MEAL and item.offset_s > stop.offset_s),
                default=float(plan_day.end_offset_s),
            )
            if not lower < target_s < upper:
                return {
                    "success": False,
                    "output": "That would move the meal across another meal or outside the day's route window; I left the plan unchanged.",
                    "data": None,
                }
            result = self._suggest_meal_venues(
                day=int(plan_day.day_index) + 1,
                meal=str(stop.meal or meal),
                target_offset_s=target_s,
                venue_query=location,
                from_offset_s=float(stop.offset_s),
                move_direction=direction,
            )
            request = result.get("needs_choice")
            if not request:
                return {
                    "success": False,
                    "output": str(result.get("output") or "I couldn't find a real venue near that meal time; the plan is unchanged."),
                    "data": None,
                }
            request["move_stop_id"] = str(stop.stop_id)
            request["target_offset_s"] = target_s
            return result

        if location:
            matches = self._break_venue_matches(trip_plan, plan_day, location)
            if direction.casefold() in {"later", "late", "forward", "on"}:
                matches = [
                    item for item in matches
                    if float(item["offset_s"]) > float(stop.offset_s) + 300.0
                ]
            elif direction.casefold() in {"earlier", "early", "sooner", "back"}:
                matches = [
                    item for item in matches
                    if float(item["offset_s"]) < float(stop.offset_s) - 300.0
                ]
            if target_offset_s is not None:
                matches = [
                    item for item in matches
                    if abs(float(item["offset_s"]) - float(target_offset_s)) < 1.0
                ]
            if not matches:
                return {
                    "success": False,
                    "output": f"I couldn't find {location!r} in the route-stop corpus for that day; the plan is unchanged.",
                    "data": None,
                }
            if len(matches) > 1:
                self._pending_stop_move = {
                    "stop_id": str(stop.stop_id),
                    "stop_kind": kind_value,
                    "meal": meal,
                    "day": int(plan_day.day_index) + 1,
                    "day_date": str(plan_day.date or ""),
                    "shift_minutes": shift_minutes,
                    "direction": direction,
                    "location": location,
                    "venue_candidates": [
                        {
                            "name": item["name"],
                            "offset_s": item["offset_s"],
                            "exit_ref": item["exit_ref"],
                        }
                        for item in matches
                    ],
                }
                return {
                    "success": False,
                    "needs_input": True,
                    "output": "I found multiple matching route stops:\n" + "\n".join(
                        f"{index}. {item['name']} — {item['exit_ref']}"
                        for index, item in enumerate(matches, 1)
                    ) + "\nWhich one should I use?",
                    "data": None,
                }
            place_match = matches[0]
            target_s = float(place_match["offset_s"])
        if not float(plan_day.start_offset_s) <= target_s < float(plan_day.end_offset_s):
            return {
                "success": False,
                "output": "That break would cross a day boundary; I left the plan unchanged.",
                "data": None,
            }
        if any(
            other.stop_id != stop.stop_id
            and other.status is not StopStatus.SKIPPED
            and abs(float(other.offset_s) - target_s) < 300.0
            for other in plan_day.stops
        ):
            return {
                "success": False,
                "output": "That would place two stops almost together; I left the plan unchanged.",
                "data": None,
            }
        if location:
            stop.label = self._break_stop_label(
                plan_day,
                target_s,
                f"{place_match['name']} — exit {place_match['exit_number']}",
            )
            stop.exit_ref = str(place_match["exit_ref"])
            stop.exit_url = str(place_match["exit_url"])
            place = place_match["place"]
            stop.lat = getattr(place, "lat", None)
            stop.lon = getattr(place, "lon", None)
        else:
            stop.label = self._break_stop_label(plan_day, target_s, "")
            try:
                point = trip_plan.route.point_at(target_s)
                stop.lat = getattr(point, "lat", None)
                stop.lon = getattr(point, "lon", None)
            except Exception:  # noqa: BLE001 — route point is optional display detail
                pass
            stop.exit_ref = ""
            stop.exit_url = ""
        stop.offset_s = target_s
        stop.source = "user"
        self._pending_stop_move = None
        return self._finish_schedule_edit(
            trip_plan,
            f"Moved the break on {plan_day.date or f'day {plan_day.day_index + 1}'}.",
        )

    def _break_venue_matches(self, trip_plan: Any, plan_day: Any, query: str) -> list[dict[str, Any]]:
        from src.llm.place_ranking import normalise_name

        wanted = normalise_name(query)
        matches: list[dict[str, Any]] = []
        for projected in self._projected_exits(trip_plan):
            if not plan_day.start_offset_s <= projected.offset_s < plan_day.end_offset_s:
                continue
            exit_ = projected.exit
            for category in ("gas", "food"):
                try:
                    places = exit_.places_in(category)
                except Exception:  # noqa: BLE001 — malformed corpus row is skipped
                    places = []
                for place in places:
                    name = str(getattr(place, "name", "") or "").strip()
                    normalized = normalise_name(name)
                    if not name or not wanted or wanted not in normalized:
                        continue
                    matches.append({
                        "name": name,
                        "place": place,
                        "offset_s": float(projected.offset_s),
                        "exit_number": str(getattr(exit_, "exit_number", "") or ""),
                        "exit_ref": f"{getattr(exit_, 'highway', '')} exit {getattr(exit_, 'exit_number', '')}".strip(),
                        "exit_url": str(getattr(exit_, "url", "") or ""),
                    })
        return matches

    def _break_stop_label(self, plan_day: Any, offset_s: float, suffix: str) -> str:
        from src.llm.stop_lattice import _clock

        depart_s = self._day_depart_seconds(plan_day)
        clock = _clock(depart_s, float(offset_s) - float(plan_day.start_offset_s))
        parts = str(suffix or "").split(" — ")
        if parts and parts[0].casefold().startswith("break at "):
            parts = parts[1:]
        return f"Break at {clock}" + (f" — {' — '.join(parts)}" if parts else "")

    def _refresh_derived_breaks_for_day(self, trip_plan: Any, day_index: int) -> None:
        from src.llm import stop_lattice
        from src.llm.trip_plan import PlanStop, StopKind, StopStatus

        day = trip_plan.days[day_index]
        meals = [
            (float(stop.offset_s) - float(day.start_offset_s), float(stop.dwell_s))
            for stop in day.stops
            if stop.kind is StopKind.MEAL and stop.status is not StopStatus.SKIPPED
        ]
        fixed_breaks = [
            (float(stop.offset_s) - float(day.start_offset_s), float(stop.dwell_s))
            for stop in day.stops
            if stop.kind is StopKind.REST
            and stop.source != "derived"
            and stop.status is not StopStatus.SKIPPED
        ]
        day.stops = [
            stop for stop in day.stops
            if not (stop.kind is StopKind.REST and stop.source == "derived")
        ]
        proposed = stop_lattice.plan_breaks_in_gaps(
            depart_s=self._day_depart_seconds(day),
            drive_s=day.drive_s(),
            interval_s=self._break_interval_s(),
            break_dwell_s=self._break_duration_s(),
            meal_anchors=meals,
            fixed_breaks=fixed_breaks,
        )
        for item in proposed:
            absolute_offset = float(day.start_offset_s) + float(item.offset_s)
            day.stops.append(PlanStop(
                stop_id=f"rest-{day.day_index}-{uuid.uuid4().hex[:10]}",
                kind=StopKind.REST,
                offset_s=absolute_offset,
                label=f"Break at {item.clock}",
                dwell_s=int(item.dwell_s),
                source="derived",
            ))


    @staticmethod
    def _reassign_plan_stops(trip_plan: Any, saved_stops, *, overnight_days: bool) -> None:
        from src.llm.trip_plan import StopKind

        days = trip_plan.days
        for day in days:
            day.stops = []
        for old_index, stop in saved_stops:
            if stop.kind is StopKind.OVERNIGHT and old_index < len(days) - 1:
                stop.offset_s = days[old_index].end_offset_s
                days[old_index].stops.append(stop)
                continue
            if stop.kind is StopKind.OVERNIGHT and not overnight_days:
                continue
            for index, day in enumerate(days):
                if day.contains(stop.offset_s, is_last=index == len(days) - 1):
                    day.stops.append(stop)
                    break

    def _refresh_derived_lattice_stops(self, trip_plan: Any) -> None:
        """Re-select automatic meals and breaks for the plan's current day windows."""
        from src.llm.trip_plan import StopKind

        route = trip_plan.route
        if route is None:
            return
        derived_kinds = {StopKind.MEAL, StopKind.REST}
        for day in trip_plan.days:
            day.stops = [
                stop for stop in day.stops
                if not (
                    stop.source == "derived"
                    and stop.kind in derived_kinds
                )
            ]

        for day in trip_plan.days:
            try:
                stops = self._lattice_stops_for_leg(
                    route,
                    day,
                    day.start_offset_s,
                    day.end_offset_s,
                    trip_plan=trip_plan,
                )
            except Exception as exc:  # noqa: BLE001 — schedule edits must remain usable
                logger.warning("Could not refresh automatic stops for a day: %s", exc)
                stops = None
            if stops is None:
                try:
                    stops = self._plan_stops_for_leg(
                        route, day.start_offset_s, day.end_offset_s
                    )
                except Exception as exc:  # noqa: BLE001 — breaks are optional
                    logger.warning("Could not refresh rest breaks for a day: %s", exc)
                    stops = []
            day.stops.extend(stops or [])

    def _finish_schedule_edit(self, trip_plan: Any, confirmation: str) -> dict[str, Any]:
        from src.llm.plan_render import _first_day_date, derive_days

        derive_days(
            trip_plan,
            config=self._config,
            start_date=_first_day_date(trip_plan) or None,
        )
        self._refresh_boundary_labels(trip_plan)
        self._save_current_plan(bump_revision=True)
        self._current_plan = self._plan_dict_from(trip_plan)
        output = self._render_reply(
            self._current_plan,
            trip_plan.route_origin,
            trip_plan.route_destination,
        )
        return {
            "success": True,
            "output": f"{confirmation}\n\n{output}",
            "data": self._current_plan,
        }

    def _suggest_attractions(self, **_: Any) -> dict[str, Any]:
        """Return ranked real attractions for the active measured route."""
        ranked = self._render_category("attraction")
        if ranked is not None:
            return ranked
        return {
            "success": True,
            "output": "No suitable real attractions were found near this route.",
            "data": {"category": "attraction", "lines": [], "ranked": False},
        }

    def _get_plan(self, **_: Any) -> dict[str, Any]:
        """Retrieve the current plan.

        Falls back to the store when nothing is in memory, which is what makes
        a plan survive an app restart: the skill is a singleton, so a fresh
        process starts with an empty ``_current_plan`` and the only copy of the
        trip is on disk.
        """
        if not self._current_plan:
            self._restore_current_plan()
        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }
        return {
            "success": True,
            "output": "Current road trip plan loaded.",
            "data": self._current_plan,
        }

    def _get_table(self, **_: Any) -> dict[str, Any]:
        """Render the current plan as a day-by-day markdown table.

        The table is *derived* from the same :class:`TripPlan` the plan itself
        was built from, rather than re-summarised: every cell (date, leave,
        drive time, mileage, arrival) is read off the route timeline, so it
        cannot drift from the plan the user already has.

        Falls back to a plain summary when no measured ``TripPlan`` exists
        (the LLM-only or simple-plan paths build a dict, not a positioned
        plan) — better a readable answer than a spurious "no plan" error.
        """
        from src.llm.plan_render import render_markdown_table, render_paragraph

        # A restart is the case this branch exists for: in-memory is empty and
        # the plan is on disk.
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is not None:
            return {
                "success": True,
                "output": render_markdown_table(trip_plan),
                "data": {
                    "table": render_markdown_table(trip_plan),
                    "summary": render_paragraph(trip_plan),
                },
            }

        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }

        # No positioned plan — render what we have as plain lines rather than
        # failing, so the caller is never worse off than with 'get_plan'.
        lines = [
            f"{day.get('date') or 'Day ?'}: "
            f"{day.get('start', '?')} → {day.get('end', '?')} "
            f"({day.get('driving_time', '?')}, "
            f"{day.get('distance_miles', '?')} mi)"
            for day in self._current_plan.get("days", [])
        ]
        return {
            "success": True,
            "output": "\n".join(lines) or self._current_plan.get(
                "total_driving_time", ""
            ),
            "data": self._current_plan,
        }

    def _list_plans(self, limit: int = 20, **_: Any) -> dict[str, Any]:
        """List saved plans, newest first.

        The summary is deliberately flat — id, name, route, revision, dates —
        because the caller needs to *choose* one, not read one.
        """
        try:
            plans = self._store().list_plans(limit=max(1, int(limit)))
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not list saved plans: %s", exc)
            return {"success": False, "output": f"Could not read saved plans: {exc}",
                    "data": None}

        rows = [
            {
                "plan_id": p.plan_id,
                "trip_id": p.trip_id,
                "name": p.name,
                "origin": p.route_origin,
                "destination": p.route_destination,
                "revision": p.revision,
                "days": len(getattr(p, "days", None) or []),
                "updated_at": p.updated_at,
            }
            for p in plans
        ]
        if not rows:
            return {
                "success": True,
                "output": "No saved plans yet.",
                "data": [],
            }
        lines = [
            f"- {r['plan_id']}  rev {r['revision']}  {r['name']}  "
            f"({r['days']} day(s), updated {r['updated_at']})"
            for r in rows
        ]
        active = self._active_plan_id()
        listing = "\n".join(
            ("* " if r["plan_id"] == active else "  ") + line
            for r, line in zip(rows, lines)
        )
        header = f"{len(rows)} saved plan(s):"
        if active:
            header += f"\n(* = the plan actions will change)"
        return {
            "success": True,
            "output": header + "\n" + listing,
            "data": rows,
        }

    def _active_plan_id(self) -> str:
        """The ``plan_id`` that actions currently apply to, or ``""``.

        ⚠️ This exists because "which trip am I working on?" had no answer.
        The skill is a singleton holding one ``_current_plan``, so after
        planning a second trip every later action — add a stop, show details,
        pick a hotel — applied to **the most recent one**, silently. Nothing
        in any reply said so, and the numbers still looked plausible.

        So the active plan is now explicit, reported by ``list_plans``, and
        switchable with ``load_plan``. A stale value is the failure this
        prevents, so it reads the live object rather than caching an id.
        """
        return str(getattr(self._current_trip_plan, "plan_id", "") or "")

    def _active_plan(self, **_: Any) -> dict[str, Any]:
        """Report which plan actions will change right now.

        The cheap half of "which trip am I working on?". Called on its own it
        answers that; called before an edit it makes the target unambiguous.
        """
        plan_id = self._active_plan_id()
        trip_plan = self._current_trip_plan
        if not plan_id or trip_plan is None:
            return {
                "success": False,
                "output": "No active trip. Plan one, or load_plan with a plan_id.",
                "data": None,
            }
        days = getattr(trip_plan, "days", None) or []
        return {
            "success": True,
            "output": (
                f"Active plan {plan_id}: {trip_plan.name} "
                f"({len(days)} day(s)). Actions will change this one."
            ),
            "data": {
                "plan_id": plan_id,
                "name": getattr(trip_plan, "name", ""),
                "days": len(days),
            },
        }

    def _apply_travel_date(self, trip_plan: Any, travel_date: Any) -> bool:
        """Move *trip_plan* onto *travel_date*, keeping its route and stops.

        Returns ``True`` only when the dates actually changed.

        A saved plan carries the calendar it was built on, so loading one
        verbatim would answer *"plan a trip from A to B starting next week"*
        with an itinerary dated two years ago. What is worth reusing is the
        **stops**, not the dates.

        Dates are cleared and re-derived rather than patched, so a loaded plan
        is dated by exactly the code that dates a fresh one (``derive_days`` →
        ``_place_dates``) — which is also what keeps "Load" and "Plan fresh"
        agreeing on the calendar for the same request. The clear comes first
        because ``derive_days`` only fills days that have *no* date: it is a
        fill-in-the-blanks step, not a re-dater.

        Refuses rather than guesses: an unvalidated date would clear every
        day and then leave them blank, and a plan with no route has no
        day windows to re-derive against.
        """
        from src.llm.plan_render import derive_days

        wanted = _iso_date(travel_date)
        if not wanted or trip_plan is None:
            return False
        days = list(getattr(trip_plan, "days", None) or [])
        if not days or getattr(trip_plan, "route", None) is None:
            return False
        if all(day.date == wanted for day in days):
            return False

        for day in days:
            day.date = ""
            day.depart_at = None
            day.arrive_at = None
        derive_days(trip_plan, config=self._config, start_date=wanted)
        return True

    def _load_plan(
        self, plan_id: str = "", travel_date: Any = "", **_: Any
    ) -> dict[str, Any]:
        """Make a saved plan the current one — i.e. switch which trip we work on.

        This is the "make that one active" operation. Planning a second trip
        does *not* archive the first — it is already saved, and switching back
        is one call — so the reply says so explicitly, because the user's
        mental model after "plan me a trip for next month" is usually that the
        first trip is still there somewhere and still theirs.

        ``travel_date`` moves the plan onto a new calendar without touching its
        route or stops — see :meth:`_apply_travel_date`.
        """
        if not plan_id:
            return {
                "success": False,
                "output": "load_plan needs a plan_id. Use list_plans to see them.",
                "data": None,
            }
        previous = self._active_plan_id()
        try:
            trip_plan = self._store().get_plan(plan_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load plan %s: %s", plan_id, exc)
            return {"success": False, "output": f"Could not load that plan: {exc}",
                    "data": None}
        if trip_plan is None:
            return {
                "success": False,
                "output": f"No saved plan with id {plan_id!r}.",
                "data": None,
            }
        self._current_trip_plan = trip_plan
        re_dated = self._apply_travel_date(trip_plan, travel_date)
        if re_dated:
            self._save_current_plan(bump_revision=True)
        self._current_plan = self._plan_dict_from(trip_plan)
        # Chosen, not merely restored — so the saved-plan question stops
        # offering this document back to the person who just picked it.
        self._session_plan_id = str(getattr(trip_plan, "plan_id", "") or plan_id)
        message = f"Loaded plan {plan_id}: {trip_plan.name}. This is now the active plan."
        if re_dated:
            from src.llm.plan_render import _first_day_date

            message += (
                f" Dated from {_first_day_date(trip_plan)} — the route and "
                "stops are the ones that trip recorded."
            )
        if previous and previous != plan_id:
            message += f" (Switched from {previous}.)"
        return {
            "success": True,
            "output": message,
            "data": self._current_plan,
        }

    def _archive_plan(self, plan_id: str = "", label: str = "", **_: Any) -> dict[str, Any]:
        """Snapshot a plan so the version you actually took is recoverable.

        A *save* keeps the plan current and destroys the previous version.  This
        is the opposite: it freezes the present state under the current revision
        without changing the plan, which is what "we took this route on
        15 June 2025" needs.
        """
        target = plan_id or getattr(self._current_trip_plan, "plan_id", "") or ""
        if not target:
            return {
                "success": False,
                "output": "No plan to archive. Use 'plan' or 'load_plan' first.",
                "data": None,
            }
        try:
            ok = self._store().archive_plan(target, label=label)
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not archive plan %s: %s", target, exc)
            return {"success": False, "output": f"Could not archive: {exc}",
                    "data": None}
        if not ok:
            return {
                "success": False,
                "output": f"No saved plan with id {target!r}.",
                "data": None,
            }
        return {
            "success": True,
            "output": f"Archived plan {target}"
                       + (f" as {label!r}." if label else "."),
            "data": {"plan_id": target, "label": label},
        }

    def _revisions(self, plan_id: str = "", **_: Any) -> dict[str, Any]:
        """List a plan's archived revisions, newest first."""
        target = plan_id or getattr(self._current_trip_plan, "plan_id", "") or ""
        if not target:
            return {
                "success": False,
                "output": "No plan to inspect. Use 'plan' or 'load_plan' first.",
                "data": None,
            }
        try:
            rows = self._store().revisions(target)
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not list revisions for %s: %s", target, exc)
            return {"success": False, "output": f"Could not read revisions: {exc}",
                    "data": None}
        if not rows:
            return {
                "success": True,
                "output": (
                    f"Plan {target} has no archived revisions. "
                    "Archiving happens on save-after-edit, or via archive_plan."
                ),
                "data": [],
            }
        lines = [
            f"- rev {r['revision']}  {r['label'] or '(no label)'}  {r['created_at']}"
            for r in rows
        ]
        return {
            "success": True,
            "output": f"{len(rows)} revision(s) of {target}:\n" + "\n".join(lines),
            "data": rows,
        }

    # ---------------------------------------------------------------------------
# Proposing an overnight
# ---------------------------------------------------------------------------

    def _corridors(self, trip_plan: Any) -> list[str]:
        """The pit-stop corridors this route actually drives, biggest first.

        Read off the route's own ``ref`` values rather than a maintained list,
        so a route that never touches a corridor does not get its exits
        consulted.  ``corridors_for_route`` handles OSRM's semicolon-joined
        refs (``"I 17;US 60"``) and keeps the roads merely crossed as well as
        the one being driven — which is what we want, because an exit on a
        parallel highway is still a plausible place to stop.
        """
        route = getattr(trip_plan, "route", None)
        if route is None:
            return []
        try:
            from src.llm.exits import corridors_for_route

            return corridors_for_route(getattr(route, "steps", None) or [])
        except Exception as exc:  # noqa: BLE001 — a corridor is optional detail
            logger.info("Could not derive corridors for route: %s", exc)
            return []

    def _projected_exits(self, trip_plan: Any) -> list[Any]:
        """Every imported exit the route actually passes, projected once.

        Plan §4: the store projects corpus coordinates onto the route
        polyline (``InterstateStore.exits_along_route``) and filters by
        direction-of-travel, so the join no longer depends on OSRM's
        often-empty ``exits`` annotations or on inferring states from
        exit numbers. Memoised on the plan object — the meal walk and the
        overnight proposals both walk this list repeatedly, and
        projection is the expensive step.
        """
        route = getattr(trip_plan, "route", None)
        store = self._exits()
        if store is None or route is None:
            return []
        corridors = tuple(self._corridors(trip_plan))
        key = (id(route), corridors)
        cached = getattr(trip_plan, "_projected_exits_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            projected = list(store.exits_along_route(route, corridors=corridors))
        except Exception as exc:  # noqa: BLE001 — a missing corpus is normal
            logger.info("Exit projection unavailable: %s", exc)
            projected = []
        if projected:
            # Plan §6 itinerary batch: enrich pit-stop rows for this trip's
            # exits in the BACKGROUND (1 req/s, cached, bounded) — the plan
            # never waits on it; later renders see the fetched rows.
            try:
                from src.llm.exit_enrichment import start_background_batch

                start_background_batch(store, [p.exit for p in projected])
            except Exception as exc:  # noqa: BLE001 — enrichment optional
                logger.info("Background enrichment not started: %s", exc)
        try:
            trip_plan._projected_exits_cache = (key, projected)
        except AttributeError:  # slotted/frozen stand-in: just don't memoise
            pass
        return projected

    def _exit_near(self, offset_s: float, *, within_s: float = 5400.0) -> Any:
        """The imported exit closest to *offset_s* along the route, or ``None``.

        ⭐ Replaced at step 3 (plan §4). The old join had to run on OSRM's
        exit *numbers* because pit-stop published no coordinates — and
        numbers are only unique per state, which is why 36% of I-95 numbers
        were ambiguous and an earlier haversine attempt silently returned
        None everywhere. The OpenInterstate corpus carries a lat/lon per
        ramp and a direction per carriageway, so the join is now geometric:
        project every corridor exit onto the route (memoised in
        :meth:`_projected_exits`) and take the nearest in time.

        ``within_s`` still bounds it: an exit ninety minutes either side of
        the boundary is "where the day ends"; one three hours away is not,
        and offering it would be a fabricated location.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is None:
            return None
        projected = self._projected_exits(trip_plan)
        if not projected:
            return None
        best = min(projected, key=lambda p: abs(p.offset_s - offset_s))
        if abs(best.offset_s - offset_s) > float(within_s):
            logger.info(
                "No exit within %.0f min of the day boundary (nearest is %.1f h)",
                within_s / 60.0, abs(best.offset_s - offset_s) / 3600.0,
            )
            return None
        return best.exit

    def _exits_forward_from(
        self, offset_s: float, *, window_s: float, trip_plan: Any | None = None
    ) -> list[tuple[float, Any]]:
        """Corpus exits from *offset_s* forward, each with its route offset.

        The venue search walks this list looking for somewhere to eat, so the
        order is the route's own time order — "the next exit, and the one after
        that" — not a distance sort.

        Why a walk and not :meth:`_exit_near`.  A meal is a place you must be
        at, and the only places that exist are the ones in the corpus.  If the
        exit nearest the ideal time has no restaurant, the next-nearest exit is
        not a better answer — it is the *wrong* answer, because it names a
        restaurant three minutes from where you planned to stop when there is a
        perfectly good one five minutes further on.  ``_exit_near`` returns a
        single exit and cannot express "or the next one, and the next".

        Bounded by *window_s* from *offset_s* in **either** direction.  A meal
        is allowed to slide (:data:`~src.llm.stop_lattice.MEAL_SLIDE_S`) but not
        to teleport; an exit ninety minutes past a lunch window is dinner.

        Since step 3 the list comes from the projection join
        (plan §4) — same contract, geometric source.
        """
        context = trip_plan if trip_plan is not None else self._current_trip_plan
        if context is None:
            return []
        window = float(window_s)
        near = [
            p for p in self._projected_exits(context)
            if abs(p.offset_s - offset_s) <= window
        ]
        # Forward-first: the traveller would rather eat a little late than turn
        # around, so ties and near-ties resolve in the direction of travel.
        near.sort(key=lambda p: (p.offset_s < offset_s, abs(p.offset_s - offset_s)))
        return [(p.offset_s, p.exit) for p in near]

    #: Penalty, in seconds, for repeating the venue of the meal just eaten.
    #: Soft, never a filter: a rural exit whose only sit-down option is the
    #: chain we had yesterday still gets it — a plan with no dinner is worse
    #: than a plan with a familiar one.
    REPEAT_PENALTY_ADJACENT_S: float = 1800.0

    #: Penalty for a venue already used earlier in the trip (not the last
    #: meal). Half the adjacent figure: "we had this two days ago" is a mild
    #: "haven't we seen this before", not "we just ate there".
    REPEAT_PENALTY_PRIOR_S: float = 900.0

    #: Stand-in detour for a candidate with no cost evidence at all. Not 0 —
    #: 0 would claim the venue is measurably on the way, which is a different
    #: and stronger statement than "we have no idea" (see estimate_detour_s).
    _UNKNOWN_DETOUR_S: float = 900.0

    @staticmethod
    def _venue_from_label(label: str) -> str:
        """The venue name out of a meal stop's label, or ``""``.

        Delegates to :func:`~src.plugins.skills.trip_memory.venue_from_label`
        — the label format has one parser so the ledger, the Tier-0 harvester
        and the alternatives picker cannot drift apart when the render
        changes.
        """
        from src.plugins.skills.trip_memory import venue_from_label

        return venue_from_label(label)

    def _used_meal_venues(self, trip_plan: Any) -> list[str]:
        """Normalised venue names already on *trip_plan*, in route order.

        Route order matters: :meth:`_find_venue_for_meal` treats the **last**
        entry as the meal just eaten, which carries the heavier adjacent
        penalty. Read from the positioned plan because that is where the
        rendered stops live — the day dicts are a serialisation of it.
        """
        from src.llm.place_ranking import normalise_name

        out: list[str] = []
        for day in getattr(trip_plan, "days", None) or []:
            for stop in getattr(day, "stops", None) or []:
                kind = getattr(stop, "kind", None)
                if kind is None or getattr(kind, "value", "") != "meal":
                    continue
                name = normalise_name(self._venue_from_label(
                    getattr(stop, "label", "")
                ))
                if name:
                    out.append(name)
        return out

    @classmethod
    def _repeat_penalty_s(cls, name_norm: str, used_norms: list[str]) -> float:
        """Seconds to add for a venue the trip has already eaten at.

        Exact normalised equality, deliberately — every name here came from
        the same corpus, so two branches of one chain already share a
        spelling, and a fuzzy match is how "close enough" turns one real
        venue into a different one. Adjacent (last meal) is penalised twice
        as hard as anything earlier.
        """
        if not name_norm or not used_norms:
            return 0.0
        if name_norm == used_norms[-1]:
            return cls.REPEAT_PENALTY_ADJACENT_S
        if name_norm in used_norms:
            return cls.REPEAT_PENALTY_PRIOR_S
        return 0.0

    def _find_venue_for_meal(
        self,
        request: Any,
        *,
        trip_plan: Any | None = None,
        route_start_s: float = 0.0,
        used_venues: list[str] | None = None,
    ) -> "dict[str, Any] | None":
        """Pick the best reachable venue inside the meal's slide window.

        Backs :mod:`src.llm.stop_lattice`: the meal's offset comes from *here*,
        not from an ideal time, which is what makes the algorithm venue-first.

        ⚠️ **Scores the whole window; it does not take the first exit that has
        anything.** The earlier walk-and-grab returned the nearest venue at
        the first non-empty exit, which meant a liked chain one exit further
        on could never compete — the preference machinery was inert at plan
        time. Now every (exit, venue) pair in the window is costed:

        ``cost = detour + time_slip + repeat_penalty − preference_bonus``

        All four terms are seconds, so they trade off honestly. ``time_slip``
        is how far past the ideal time the exit sits — meals may slide, not
        teleport, and the traveller would rather eat a little late than turn
        around, so late is penalised softly and forward still wins ties. The
        preference bonus is bounded (``preferred_meal_bonus_s``), so a liked
        franchise wins close contests and nothing else.
        """
        from src.llm import stop_lattice

        exclude = self._rejected_names() | self._configured_meal_exclusions()
        preferences = self._preference_lines()
        route_start_s = float(route_start_s)
        earliest_s = route_start_s + float(request.earliest_offset_s)
        latest_s = route_start_s + float(request.latest_offset_s)
        ideal = max(0.0, (earliest_s + latest_s) / 2.0)

        # ⚠️ Meal -> corpus category.  ``MealRequest.meal`` is a *time* ("lunch",
        # "dinner"); the corpus files restaurants under ``food``.  Passing the
        # meal name straight through is a silent no-op: ``places_in`` filters on
        # an exact category match, so "lunch" matches nothing and every exit
        # looks empty — which reads as "no venue anywhere" rather than as a
        # bug, and the meal would be dropped for the wrong reason.
        category = {"lunch": "food", "dinner": "food"}.get(
            request.meal, request.meal)

        # The slide budget is the window's own half-width on each side plus the
        # standing allowance, so a late window can still reach a little further.
        slide = stop_lattice.MEAL_SLIDE_S

        plan_context = (
            trip_plan if trip_plan is not None else self._current_trip_plan
        )
        used_norms = self._used_meal_venues(plan_context)
        # The caller's list carries meals planned earlier in *this* lattice
        # pass, which are not on the positioned plan yet — the day's stops are
        # appended as a batch after every meal has been resolved. Appended
        # unconditionally: the *last* entry is the meal just eaten, so
        # de-duplicating would make a repeated venue look further away than
        # it is and under-penalise the very case this exists to catch.
        for extra in used_venues or []:
            key = str(extra or "").strip()
            if key:
                used_norms.append(key)

        from src.llm.place_ranking import (
            candidates_for,
            normalise_name,
            preference_bonus_s,
        )
        from src.llm.route_places import estimate_detour_s
        from src.plugins.skills.trip_memory import (
            read_cuisine_preferences,
            read_venue_preferences,
            split_cuisine_preferences,
            split_venue_preferences,
        )

        # Read ONCE; split per exit. Region is a property of the exit (its
        # state), so what varies inside the window is the FILTER, not the
        # wiki read — re-reading the page per exit would be the cost Phase 2
        # already flagged as worth hoisting.
        wiki = self._wiki()
        venue_records = read_venue_preferences(wiki)
        cuisine_records = read_cuisine_preferences(wiki)
        config_chains = self._configured_meal_preferences()
        cuisine_exclude_cfg = set(
            getattr(self._config, "excluded_cuisines", None) or []
        )
        cuisine_prefer_cfg = set(
            getattr(self._config, "preferred_cuisines", None) or []
        )
        bonus_full_s = self._preference_bonus_s()
        route = getattr(plan_context, "route", None)

        best: tuple[float, float, bool, dict[str, Any]] | None = None
        for at_s, exit_ in self._exits_forward_from(
            ideal,
            window_s=slide + (float(request.latest_offset_s)
                              - float(request.earliest_offset_s)),
            trip_plan=plan_context,
        ):
            if not (earliest_s - slide <= at_s <= latest_s + slide):
                continue
            try:
                try:
                    corpus_places = exit_.places_in(category)
                except Exception:  # noqa: BLE001 — candidate lookup remains authoritative
                    corpus_places = []
                corpus_names = [
                    str(getattr(place, "name", "") or "").strip()
                    for place in corpus_places
                    if str(getattr(place, "name", "") or "").strip()
                ]
                # Region = this exit's state: a preference tagged elsewhere
                # drops out here — neither excluded nor boosted (see
                # regions_apply for the full rule).
                region = str(getattr(exit_, "state", "") or "") or None
                # Wiki chain dislikes + prose exclusions for this exit's
                # corpus, split by match mode. The configured exclusions and
                # plan rejections are always chain-scoped (substring), so
                # they ride in ``exclude``.
                dislike_chains, dislike_venues = (
                    self._meal_preference_exclusions(
                        preferences, corpus_names, request.meal,
                        region=region, records=venue_records,
                    )
                )
                like_chains, like_venues = self._meal_preference_likes(
                    request.meal, region=region, records=venue_records,
                )
                preferred_chains = config_chains | like_chains
                preferred_venues = like_venues
                cuisine_exclude = cuisine_exclude_cfg | split_cuisine_preferences(
                    cuisine_records, polarity="dislike",
                    meal=request.meal, region=region,
                )
                cuisine_prefer = cuisine_prefer_cfg | split_cuisine_preferences(
                    cuisine_records, polarity="like",
                    meal=request.meal, region=region,
                )
                places = candidates_for(
                    exit_, category,
                    exclude=exclude | dislike_chains,
                    context_exclude=set(),
                    exact_exclude=dislike_venues,
                    meal=request.meal,
                    cuisine_exclude=cuisine_exclude,
                )
            except Exception as exc:  # noqa: BLE001
                logger.info("venue lookup failed at exit %s: %s", at_s, exc)
                continue
            if not places:
                continue
            time_slip_s = abs(at_s - ideal)
            # Tie-break only: on an equal cost an exit at/after the ideal time
            # wins, matching the forward-first rule in _exits_forward_from —
            # the traveller would rather eat a little late than turn around.
            behind = bool(at_s < ideal)
            for place in places:
                name = str(getattr(place, "name", "") or "").strip()
                if not name:
                    continue
                detour_s = estimate_detour_s(place, route=route)
                cost = (
                    (float(detour_s) if detour_s is not None else self._UNKNOWN_DETOUR_S)
                    + time_slip_s
                    + self._repeat_penalty_s(normalise_name(name), used_norms)
                    - preference_bonus_s(
                        place, preferred_chains,
                        exact_preferred=preferred_venues,
                        full_bonus_s=bonus_full_s,
                        cuisine_preferred=cuisine_prefer,
                    )
                )
                entry = (
                    cost, time_slip_s, behind,
                    {
                        "name": name,
                        "offset_s": at_s - route_start_s,
                        "exit_ref": str(getattr(exit_, "exit_number", "") or ""),
                        "exit_url": str(getattr(exit_, "url", "") or ""),
                        "slide_s": time_slip_s,
                        # Plan §5 ladder: reachability row when scored, else the
                        # route projection, else the place's distance from the exit.
                        "detour_s": detour_s,
                    },
                )
                if best is None or entry[:3] < best[:3]:
                    best = entry
        return best[3] if best is not None else None

    def _rejected_names(self) -> set[str]:
        """Every name the traveller has rejected on the current plan.

        Read from the positioned :class:`~src.llm.trip_plan.TripPlan` because
        that is where ``remove_stop`` records a rejection — the rendered day
        dicts are a serialisation and are not the durable record.
        """
        plan = self._current_trip_plan
        if plan is None:
            return set()
        return {
            str(name).strip()
            for name in (getattr(plan, "dislikes", None) or [])
            if str(name or "").strip()
        }

    def _configured_meal_exclusions(self) -> set[str]:
        """Configured chain-level exclusions for meal candidate lists only."""
        return {
            str(name).strip()
            for name in (getattr(self._config, "excluded_meal_chains", None) or [])
            if str(name or "").strip()
        }

    def _configured_meal_preferences(self) -> set[str]:
        """Configured chain-level *preferences* — a nudge, never a mandate.

        The positive twin of :meth:`_configured_meal_exclusions`. Read from
        ``preferred_meal_chains``; empty by default, because the system
        shipping with a house taste would be the planner's preferences
        masquerading as the traveller's.
        """
        return {
            str(name).strip()
            for name in (getattr(self._config, "preferred_meal_chains", None) or [])
            if str(name or "").strip()
        }

    def _preference_bonus_s(self) -> float:
        """Seconds a preferred venue is worth off its detour cost."""
        try:
            return float(getattr(self._config, "preferred_meal_bonus_s", 600.0) or 0.0)
        except (TypeError, ValueError):
            return 600.0

    def _preference_lines(self) -> list[str]:
        """The durable, cross-trip preference lines, or ``[]``.

        From ``travel/trip-preferences.md`` — the wiki page, NOT
        ``memory.json``. A preference outlives the trip that taught it, and the
        wiki is the only store the rest of the system reads deliberately.
        """
        from src.plugins.skills.trip_memory import read_preferences

        return read_preferences(self._wiki())

    def _preference_guidance(self) -> list[str]:
        """Preference lines worth putting in front of the ranking model.

        ⚠️ These are **guidance, not filters**. A line like "dislikes fish
        restaurants" has no name to match, so it cannot remove anything
        deterministically; it is offered to the model, which can weigh a
        general preference. Lines that *do* name a corpus venue are turned into
        real exclusions by :meth:`_exclusions_from_lines` instead.
        """
        return [line for line in (self._preference_lines() or []) if line]

    def _observed_guidance(self) -> list[str]:
        """Document-extracted venue sightings, or ``[]``. Prompt-only.

        ⚠️ **Deliberately NOT merged into** :meth:`_preference_guidance`:
        that list also feeds :meth:`_exclusions_from_lines`, and observations
        are presence-evidence — "visited on past trips" must never reach an
        exclusion input, no matter how the phrasing drifts. Callers join this
        into the *prompt* text only (see ``_rank_places_near_day``); the
        structural separation is the guarantee, phrasing is just belt-and-
        braces.
        """
        from src.plugins.skills.trip_memory import venue_observation_lines

        try:
            return [line for line in venue_observation_lines(self._wiki()) if line]
        except Exception as exc:  # noqa: BLE001 — guidance is never load-bearing
            logger.debug("Venue observation guidance unavailable: %s", exc)
            return []

    def _exclusions_from_lines(
        self, lines: list[str], corpus_names: list[str], *,
        meal: str | None = None, region: str | None = None,
    ) -> set[str]:
        """The subset of *corpus_names* the preference lines actually rule out.

        Delegates to :func:`exclusions_from_preferences`, which requires both a
        negation ("avoids") *and* a corpus name inside the sentence. Prose
        without a name is left to the model rather than acted on as a filter.

        ``region`` scopes region-suffixed lines ("Avoids X (in Ontario)") the
        same way the structured tier is scoped — see
        :func:`trip_memory.preference_line_applies`.
        """
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        return exclusions_from_preferences(
            lines, corpus_names, meal=meal, region=region,
        )

    def _meal_preference_exclusions(
        self, lines: list[str], corpus_names: list[str], meal: str, *,
        region: str | None = None,
        records: list[dict[str, str]] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Structured + prose *dislikes* for one meal, split by match mode.

        Returns ``(chain_needles, venue_names)``:
        ``chain_needles`` match by substring so every branch of a rejected
        brand falls together; ``venue_names`` match whole-name so one bad
        location does not blacklist the brand everywhere.

        ⚠️ **Only ``polarity == "dislike"`` records appear here.** A recorded
        *like* is ranking guidance, never a filter — dropping a venue the
        traveller likes because we saw a like record would be the exact
        inversion the storage exists to prevent.

        ``region`` applies the Phase-3 scope (an Ontario-only dislike must
        not filter a Pennsylvania exit); ``records`` lets a caller loop over
        exits without re-reading the wiki page each time — the split is
        per-exit, the READ is not.
        """
        from src.plugins.skills.trip_memory import (
            read_venue_preferences,
            split_venue_preferences,
        )

        if records is None:
            records = read_venue_preferences(self._wiki())
        # Prose lines only become exclusions when they name a real corpus
        # venue AND carry a negation cue (see exclusions_from_preferences),
        # so what comes back is already an exact corpus name: whole-name
        # matching is the correct mode for them.
        excluded_venues = self._exclusions_from_lines(
            lines, corpus_names, meal=meal, region=region,
        )
        chains, venues = split_venue_preferences(
            records, polarity="dislike", meal=meal, region=region,
        )
        return chains, excluded_venues | venues

    def _meal_preference_likes(
        self, meal: str, *, region: str | None = None,
        records: list[dict[str, str]] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Recorded *likes* for one meal, split ``(chain_needles, venues)``.

        Fed to the scorer as a bounded detour bonus — see
        :func:`~src.llm.place_ranking.preference_bonus_s`. Deliberately not a
        filter in either direction: a like promotes, it does not promote
        exclusively. ``region`` scopes exactly as the exclusions do.
        """
        from src.plugins.skills.trip_memory import (
            read_venue_preferences,
            split_venue_preferences,
        )

        if records is None:
            records = read_venue_preferences(self._wiki())
        return split_venue_preferences(
            records, polarity="like", meal=meal, region=region,
        )

    def _rank_places_near_day(
        self, days: list[dict[str, Any]], max_per_category: int = 3,
    ) -> None:
        """Fill ``suggested_places`` from the exit corpus, one category at a time.

        The corpus knows which real places sit at which exit. The model's only
        job is to *order and explain* a shortlist it is handed — never to name
        one. That inverts the earlier failure: a hallucinated venue is not
        merely unlikely, it is impossible, because :func:`apply_ranking` drops
        any pick whose name is not in the candidate list.

        Three separate calls, one per category. Asking for hotels, attractions
        and restaurants in a single prompt invites the model to blend them and
        to fill a short category with an invented name; and the progress badge
        gets a truthful label for each, so three slow calls read as work rather
        than as a hang.

        ``days`` is the mutable list of day dicts — the shape the summary and
        the LLM path both read. ``suggested_places`` never lives on
        :class:`~src.llm.trip_plan.PlanDay`; it is a concern of the rendered
        dict, so this edits that dict in place.
        """
        if not self._llm_call or len(days) < 2:
            return  # a one-day plan has no overnight boundary to rank around

        from src.llm.place_ranking import (
            CATEGORY_LABELS,
            apply_ranking,
            build_ranking_prompt,
            candidates_for,
        )

        # (day index, exit) for every day that ends somewhere with places.
        targets: list[tuple[int, Any]] = []
        for index, day in enumerate(days[:-1]):
            exit_ = self._exit_near(self._day_end_offset(day))
            if exit_ is not None:
                targets.append((index, exit_))
        if not targets:
            return

        # ⚠️ Read the traveller's recorded rejections ONCE, before the
        # category loop, and turn them into a hard exclusion. This is the read
        # side that was missing: ``remove_stop`` wrote ``dislikes`` faithfully
        # and nothing consulted them, so a rejected place came straight back on
        # the next pass. Storage without behaviour reads exactly like a feature
        # that works.
        #
        # Two sources, both enforced identically — a rejection is a rejection,
        # the only question is how long it lasts, and neither tier is a hint.
        excluded = self._rejected_names()
        guidance = self._preference_guidance()

        # Cuisine: config lists + wiki records read once; the wiki split is
        # per-exit below because region is a property of the overnight exit.
        # The hint lines ride the PROMPT only — the exclusion set above stays
        # prose-guidance-driven, and a cuisine class has no single corpus
        # name to filter on anyway (see place_ranking.CUISINE_TOKENS).
        from src.plugins.skills.trip_memory import (
            read_cuisine_preferences,
            split_cuisine_preferences,
        )

        wiki = self._wiki()
        cuisine_records = read_cuisine_preferences(wiki)
        cuisine_exclude_cfg = set(
            getattr(self._config, "excluded_cuisines", None) or []
        )
        cuisine_prefer_cfg = set(
            getattr(self._config, "preferred_cuisines", None) or []
        )
        cuisine_hint_lines = [
            *[f"Traveller avoids {c} cuisine" for c in sorted(cuisine_exclude_cfg)],
            *[f"Traveller likes {c} cuisine" for c in sorted(cuisine_prefer_cfg)],
        ]

        for category in self._OVERNIGHT_SUGGEST_CATEGORIES:
            day_index, exit_ = targets[-1]  # the last overnight is the one being chosen
            # The corpus names are needed to tell a preference that names a
            # real venue (filterable) from prose like "no fish" (guidance only).
            # Read before the filter so a durable line can exclude too.
            corpus_names = [
                str(getattr(p, "name", "") or "")
                for p in (exit_.places_in(category) or [])
            ]
            region = str(getattr(exit_, "state", "") or "") or None
            wiki_like_cuisines = split_cuisine_preferences(
                cuisine_records, polarity="like", region=region,
            )
            places = candidates_for(
                exit_, category,
                exclude=excluded | self._exclusions_from_lines(
                    guidance, corpus_names, region=region,
                ),
                cuisine_exclude=cuisine_exclude_cfg | split_cuisine_preferences(
                    cuisine_records, polarity="dislike", region=region,
                ),
            )
            if not places:
                continue
            current_set(
                ProgressStage.FETCHING,
                detail=CATEGORY_LABELS.get(category, "Ranking places"),
            )
            try:
                response = self._llm_call(
                    build_ranking_prompt(
                        exit_, category, places,
                        # Prompt-only join (see _observed_guidance): stated
                        # preferences + observation lines here, while the
                        # exclusion set above receives stated lines only.
                        preferences=(
                            guidance + self._observed_guidance()
                            + cuisine_hint_lines
                            + [
                                f"Traveller likes {c} cuisine"
                                for c in sorted(wiki_like_cuisines)
                            ]
                        ),
                        context=(
                            f"The traveller ends day {day_index + 1} here, "
                            f"having driven from "
                            f"{days[day_index].get('start') or 'their start'}."
                        ),
                    ),
                    system=(
                        f"{CATEGORY_LABELS.get(category, 'Rank places')}. "
                        "Use only the names given. Return JSON only."
                    ),
                )
                picks = (self._parse_json(response) or {}).get("picks") or []
            except Exception as exc:  # noqa: BLE001 — advice is never load-bearing
                logger.info("Place ranking unavailable for %s: %s", category, exc)
                continue

            chosen = apply_ranking(picks, places, limit=max_per_category)
            if not chosen:
                continue
            existing = days[day_index].get("suggested_places") or []
            route = getattr(self._current_trip_plan, "route", None)
            from src.llm.route_places import estimate_detour_s

            days[day_index]["suggested_places"] = list(existing) + [
                dict(p, source="ranked",
                     detour_s=estimate_detour_s(p, route=route))
                for p in chosen
            ]

    @staticmethod
    def _day_end_offset(day: Any) -> float:
        """Seconds from trip start to the end of *day*, dict or dataclass."""
        for key in ("end_offset_s", "arrive_offset_s", "end_offset"):
            value = day.get(key) if isinstance(day, dict) else getattr(day, key, None)
            if isinstance(value, (int, float)):
                return float(value)
        return 0.0

    def _propose_overnight(self, day_index: int) -> dict[str, Any] | None:
        """Build a choice request for the end of day *day_index*, or ``None``.

        Returns ``None`` whenever there is nothing honest to offer — no corpus,
        no exit near the boundary, no lodgings worth showing.  Silence is the
        correct answer far more often than a list, and a one-item "shortlist"
        is worse than nothing because it reads as a recommendation.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is None or not getattr(trip_plan, "days", None):
            return None
        days = trip_plan.days
        if day_index < 0 or day_index >= len(days) - 1:
            # The last day's end is the destination; there is no overnight to
            # propose unless the destination is not already somewhere to stay.
            return None

        day = days[day_index]
        boundary_s = float(getattr(day, "end_offset_s", 0.0) or 0.0)
        exit_ = self._exit_near(boundary_s)
        if exit_ is None:
            return None
        exit_ = self._maybe_enrich_category(exit_, "lodging")

        try:
            from src.llm.stay_proposals import propose_overnight

            request = propose_overnight(exit_, offset_s=boundary_s)
        except Exception as exc:  # noqa: BLE001 — an offer is never load-bearing
            logger.info("Overnight proposal unavailable: %s", exc)
            return None
        if request is not None:
            # Which day this offer is about, so the answer goes to the same day.
            request["day_index"] = day_index
        return request

    def _maybe_enrich_category(self, exit_: Any, category: str) -> Any:
        """D4 gap-fill: fetch pit-stop when OpenInterstate has nothing in
        *category* for this exit (overnight lodging, an on-request view —
        attractions included, still distance-filtered on arrival).

        Only when the local corpus is silent *and* enrichment has not
        already tried — the wait is bounded to ~3 s, and on any miss the
        original exit is returned so the caller answers from OpenInterstate
        data exactly as before. When OpenI already has content the
        background batch (see ``_projected_exits``) supplies the curated
        layer later, off the hot path.
        """
        try:
            if exit_ is None or exit_.places_in(category):
                return exit_
            from src.llm.exit_enrichment import enrich_on_demand

            store = self._exits()
            if store is None:
                return exit_
            if enrich_on_demand(store, exit_) != "fetched":
                return exit_
            fresh = store.exits_by_number(
                exit_.highway, [exit_.exit_number], state=exit_.state,
            )
            for row in fresh:
                if row.exit_id == exit_.exit_id:
                    return row
            return fresh[0] if fresh else exit_
        except Exception as exc:  # noqa: BLE001 — an offer never fails on fetch
            logger.info("Exit enrichment unavailable for %s: %s", category, exc)
            return exit_

    def _suggest_meal_venues(
        self,
        day: int | None = None,
        day_date: str = "",
        meal: str = "",
        limit: int = 5,
        target_offset_s: float | None = None,
        venue_query: str = "",
        from_offset_s: float | None = None,
        move_direction: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Offer real alternatives at the exit of one planned meal."""
        if not self._current_plan:
            self._restore_current_plan()
        trip_plan = self._current_trip_plan
        if trip_plan is None:
            return {"success": False, "output": "No active plan. Use 'plan' first.", "data": None}

        requested_meal = str(meal or "").strip().casefold()
        days = list(getattr(trip_plan, "days", None) or [])
        matching_days = days
        if day_date:
            matching_days = [
                item for item in days
                if str(getattr(item, "date", "") or "")[:10]
                == str(day_date)[:10]
            ]
        elif day is not None:
            matching_days = [
                item for item in days
                if int(getattr(item, "day_index", -1)) + 1 == int(day)
            ]

        target_day = next((
            item for item in matching_days
            if any(
                getattr(stop, "kind", None) is not None
                and getattr(stop.kind, "value", "") == "meal"
                and (not requested_meal or str(getattr(stop, "meal", "")).casefold() == requested_meal)
                for stop in (getattr(item, "stops", None) or [])
            )
        ), None)
        if target_day is None:
            return {
                "success": False,
                "output": "I couldn't find that meal in the active plan.",
                "data": None,
            }
        meal_stop = next(
            stop for stop in target_day.stops
            if getattr(stop, "kind", None) is not None
            and getattr(stop.kind, "value", "") == "meal"
            and (not requested_meal or str(getattr(stop, "meal", "")).casefold() == requested_meal)
        )
        requested_meal = str(getattr(meal_stop, "meal", "") or requested_meal).casefold()
        anchor_offset_s = (
            float(target_offset_s)
            if target_offset_s is not None else float(meal_stop.offset_s)
        )
        exits = self._projected_exits(trip_plan)
        exit_entry = next((
            item for item in exits
            if str(getattr(item.exit, "exit_number", "") or "")
            == str(getattr(meal_stop, "exit_ref", "") or "")
        ), None)
        if exit_entry is None and exits:
            exit_entry = min(exits, key=lambda item: abs(item.offset_s - anchor_offset_s))
        if exit_entry is None:
            return {"success": False, "output": "I couldn't locate that meal's exit in the route data.", "data": None}

        from src.llm.place_ranking import candidates_for, normalise_name
        from src.ui.choice_picker import build_picker

        from src.llm import stop_lattice
        preferences = self._preference_lines()
        options: list[dict[str, Any]] = []
        seen: set[str] = set()
        nearby_exits = self._exits_forward_from(
            anchor_offset_s,
            window_s=stop_lattice.MEAL_SLIDE_S,
            trip_plan=trip_plan,
        )
        if not nearby_exits:
            nearby_exits = [(anchor_offset_s, exit_entry.exit)]
        day_start = float(target_day.start_offset_s)
        day_end = float(target_day.end_offset_s)
        previous_meals = [
            float(item.offset_s) for item in target_day.stops
            if item.kind.value == "meal" and item.offset_s < meal_stop.offset_s
        ]
        next_meals = [
            float(item.offset_s) for item in target_day.stops
            if item.kind.value == "meal" and item.offset_s > meal_stop.offset_s
        ]
        lower = max(previous_meals, default=day_start)
        upper = min(next_meals, default=day_end)
        normalized_query = normalise_name(venue_query)

        from src.plugins.skills.trip_memory import (
            read_cuisine_preferences,
            read_venue_preferences,
            split_cuisine_preferences,
            split_venue_preferences,
        )

        # Read once; every per-exit decision below is a split over these
        # records (region is the exit's state — see _find_venue_for_meal).
        wiki = self._wiki()
        venue_records = read_venue_preferences(wiki)
        cuisine_records = read_cuisine_preferences(wiki)
        cuisine_exclude_cfg = set(
            getattr(self._config, "excluded_cuisines", None) or []
        )
        cuisine_prefer_cfg = set(
            getattr(self._config, "preferred_cuisines", None) or []
        )
        config_chains = self._configured_meal_preferences()
        bonus_full_s = self._preference_bonus_s()

        for exit_offset_s, candidate_exit in nearby_exits:
            if not lower < float(exit_offset_s) < upper:
                continue
            if from_offset_s is not None:
                minimum_change_s = 5 * 60.0
                if (
                    move_direction.casefold() == "later"
                    and float(exit_offset_s) <= float(from_offset_s) + minimum_change_s
                ):
                    continue
                if (
                    move_direction.casefold() == "earlier"
                    and float(exit_offset_s) >= float(from_offset_s) - minimum_change_s
                ):
                    continue
            try:
                names = [
                    str(getattr(place, "name", "") or "").strip()
                    for place in candidate_exit.places_in("food")
                ]
            except Exception:  # noqa: BLE001
                names = []
            region = str(getattr(candidate_exit, "state", "") or "") or None
            dislike_chains, dislike_venues = self._meal_preference_exclusions(
                preferences, names, requested_meal,
                region=region, records=venue_records,
            )
            current_name = str(getattr(meal_stop, "label", "")).split(" — ")
            if len(current_name) > 1:
                # The venue being replaced is one specific place — whole-name
                # only, so declining "Chili's Grill & Bar, exit 42" does not
                # also remove every other Chili's from the alternatives.
                dislike_venues = set(dislike_venues)
                dislike_venues.add(
                    normalise_name(current_name[1].split(" — exit ", 1)[0])
                )
            cuisine_exclude = cuisine_exclude_cfg | split_cuisine_preferences(
                cuisine_records, polarity="dislike",
                meal=requested_meal, region=region,
            )
            candidates = candidates_for(
                candidate_exit, "food", limit=max(1, min(int(limit), 10)),
                exclude=self._rejected_names()
                | self._configured_meal_exclusions()
                | dislike_chains,
                exact_exclude=dislike_venues,
                meal=requested_meal,
                cuisine_exclude=cuisine_exclude,
            )
            for place in candidates:
                name = str(getattr(place, "name", "") or "").strip()
                key = normalise_name(name)
                if not name or not key or key in seen:
                    continue
                if normalized_query and normalized_query not in key:
                    continue
                seen.add(key)
                options.append({
                    "id": uuid.uuid4().hex,
                    "label": name,
                    "name": name,
                    "exit_ref": str(getattr(candidate_exit, "exit_number", "") or ""),
                    "exit_url": str(getattr(candidate_exit, "url", "") or ""),
                    "offset_s": float(exit_offset_s),
                    "detour_s": getattr(place, "detour_s", None),
                    # Carried for the sort below: cuisine/like bonuses are
                    # region-scoped per option (a multi-state window can mix
                    # two exits' regions in one list).
                    "brand": str(getattr(place, "brand", "") or ""),
                    "region": region or "",
                })
                if len(options) >= max(1, min(int(limit), 10)):
                    break
            if len(options) >= max(1, min(int(limit), 10)):
                break
        if not options:
            return {
                "success": True,
                "output": f"I found no other restaurant options at the exit for {requested_meal}.",
                "data": None,
            }

        # Order the shortlist the same way the planner orders a fresh pick:
        # detour, plus a soft repeat penalty, minus the preference bonus. The
        # picker shows a list, so the ordering *is* the recommendation — a
        # liked chain buried under three nearer indifferent ones would be a
        # preference that exists in storage and nowhere the traveller can see.
        from src.llm.place_ranking import preference_bonus_for_name

        used_norms = self._used_meal_venues(trip_plan)

        # Region-scoped preference sets per option region — memoised because
        # a window holds two or three regions at most, and splitting per
        # option would redo identical work ten times.
        _scoped_cache: dict[str, tuple[set[str], set[str], set[str]]] = {}

        def _scoped(region: str) -> tuple[set[str], set[str], set[str]]:
            if region not in _scoped_cache:
                like_chains, like_venues = split_venue_preferences(
                    venue_records, polarity="like",
                    meal=requested_meal, region=region or None,
                )
                _scoped_cache[region] = (
                    config_chains | like_chains,
                    set(like_venues),
                    cuisine_prefer_cfg | split_cuisine_preferences(
                        cuisine_records, polarity="like",
                        meal=requested_meal, region=region or None,
                    ),
                )
            return _scoped_cache[region]

        def _option_cost(option: dict[str, Any]) -> float:
            detour = option.get("detour_s")
            cost = (
                float(detour) if isinstance(detour, (int, float))
                else self._UNKNOWN_DETOUR_S
            )
            key = str(option.get("name") or "")
            cost += self._repeat_penalty_s(normalise_name(key), used_norms)
            pref_chains, pref_venues, cuisine_pref = _scoped(
                str(option.get("region") or "")
            )
            cost -= preference_bonus_for_name(
                key, pref_chains,
                exact_preferred=pref_venues,
                full_bonus_s=bonus_full_s,
                cuisine_preferred=cuisine_pref,
                brand=str(option.get("brand") or ""),
            )
            return cost

        options.sort(key=_option_cost)

        date_label = str(getattr(target_day, "date", "") or f"day {target_day.day_index + 1}")
        question = (
            f"Choose a real restaurant for {requested_meal} near the requested time on {date_label}:"
            if target_offset_s is not None else
            f"Choose a different restaurant for {requested_meal} on {date_label}:"
        )
        request = build_picker(
            kind="meal_venue",
            question=question,
            options=options,
            allow_free_text=False,
            day_index=int(target_day.day_index),
            stop_id=str(meal_stop.stop_id),
            meal=requested_meal,
        )
        self._pending_choice = request
        lines = [request["question"], *(f"- {item['label']}" for item in options)]
        return {
            "success": True,
            "output": "\n".join(lines),
            "data": request,
            "needs_choice": request,
        }

    def _choose_meal_venue(self, choice: str = "", **_: Any) -> dict[str, Any]:
        """Commit a meal alternative from the exact pending offer."""
        pending = self._pending_choice
        if not pending or pending.get("kind") != "meal_venue":
            return {"success": False, "output": "There is no meal-venue question to answer.", "data": None}
        from src.llm.place_ranking import normalise_name
        from src.ui.choice_picker import label_to_ref

        answer = str(choice or "").strip()
        ref = label_to_ref(pending, answer) or answer
        options = pending.get("options") or []
        selected = next((item for item in options if str(item.get("id")) == ref), None)
        if selected is None:
            matches = [
                item for item in options
                if normalise_name(answer) in {
                    normalise_name(str(item.get("name") or "")),
                    normalise_name(str(item.get("label") or "")),
                }
            ]
            selected = matches[0] if len(matches) == 1 else None
        if selected is None:
            ordinal = re.fullmatch(
                r"(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|\d+)(?:\s+(?:one|option))?",
                answer.casefold(),
            )
            if ordinal:
                positions = {
                    "first": 0, "1st": 0, "second": 1, "2nd": 1,
                    "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
                    "fifth": 4, "5th": 4,
                }
                token = ordinal.group(1)
                position = positions.get(token)
                if position is None and token.isdigit():
                    position = int(token) - 1
                if position is not None and 0 <= position < len(options):
                    selected = options[position]
        if selected is None:
            return {"success": False, "output": "Choose one of the restaurant options shown.", "data": None}

        trip_plan = self._current_trip_plan
        day_index = int(pending.get("day_index", -1))
        day_stops = (
            trip_plan.days[day_index].stops
            if trip_plan and 0 <= day_index < len(trip_plan.days) else []
        )
        stop = next((
            item for item in day_stops
            if str(getattr(item, "stop_id", "")) == str(pending.get("stop_id") or "")
        ), None)
        if stop is None:
            self._pending_choice = None
            return {"success": False, "output": "That meal has changed since I offered the options. Please ask again.", "data": None}

        prefix = str(getattr(stop, "label", "") or "").split(" — ", 1)[0]
        venue = str(selected.get("name") or selected.get("label") or "").strip()
        exit_ref = str(selected.get("exit_ref") or "").strip()
        stop.label = f"{prefix} — {venue}" + (f" — exit {exit_ref}" if exit_ref else "")
        stop.offset_s = float(selected.get("offset_s", stop.offset_s))
        stop.exit_ref = exit_ref
        stop.exit_url = str(selected.get("exit_url") or "")
        stop.source = "user"
        self._refresh_derived_breaks_for_day(trip_plan, day_index)
        self._pending_choice = None

        from src.llm.plan_render import _first_day_date, derive_days

        derive_days(trip_plan, config=self._config, start_date=_first_day_date(trip_plan) or None)
        self._save_current_plan(bump_revision=True)
        self._current_plan = self._plan_dict_from(trip_plan)
        return {
            "success": True,
            "output": f"Changed {pending.get('meal')} to {venue}.",
            "data": {"name": venue, "meal": pending.get("meal"), "day_index": day_index},
        }

    def _remember_meal_dislike(
        self, name: str = "", meal: str = "", kind: str = "",
        regions: list[str] | None = None, **_: Any,
    ) -> dict[str, Any]:
        """Persist a global or meal-scoped venue dislike.

        A bare *cuisine word* ("seafood", "bbq") routes to
        :meth:`_remember_cuisine` instead — storing "seafood" as a VENUE
        would substring-match only venues whose names contain it, while the
        traveller meant the entire class. ``cuisine_for_term`` is
        exact-word, so "Joe's Seafood" stays a venue.
        """
        from src.llm.place_ranking import cuisine_for_term
        from src.plugins.skills.trip_memory import remember_venue_dislike

        meal_name = str(meal or "").strip().casefold()
        kind_name = str(kind or "").strip().casefold()
        if not str(name or "").strip() or (
            meal_name and meal_name not in {"breakfast", "lunch", "dinner", "snack"}
        ):
            return {"success": False, "output": "Name the venue and meal to remember.", "data": None}
        cuisine_term = cuisine_for_term(name)
        if cuisine_term:
            return self._remember_cuisine(
                cuisine=cuisine_term, polarity="dislike",
                meal=meal_name, regions=regions,
            )
        saved = remember_venue_dislike(
            self._wiki(), name, meal=meal_name or None,
            kind=kind_name or "chain", regions=regions,
        )
        if not saved:
            return {"success": False, "output": "I couldn't save that meal preference.", "data": None}
        scope_note = (
            "this one location" if kind_name == "venue" else "every location"
        )
        message = (
            f"I'll avoid {name.strip()} for {meal_name} on future trips ({scope_note})."
            if meal_name else
            f"I'll never suggest {name.strip()} on any trip ({scope_note})."
        )
        return {
            "success": True,
            "output": message,
            "data": {
                "name": name.strip(),
                "meal": meal_name or None,
                "kind": kind_name or "chain",
            },
        }

    def _remember_meal_like(
        self, name: str = "", meal: str = "", kind: str = "",
        regions: list[str] | None = None, **_: Any,
    ) -> dict[str, Any]:
        """Persist a venue the traveller *likes* — a ranking nudge, not a filter.

        The positive twin of :meth:`_remember_meal_dislike`. A like never
        removes a venue from the list and never forces a pick; it buys the
        venue a bounded detour discount so it wins close contests. That
        distinction is the whole point: "we like Chili's" is not "always take
        the Chili's, even twenty minutes off route".
        """
        from src.llm.place_ranking import cuisine_for_term
        from src.plugins.skills.trip_memory import remember_venue_like

        meal_name = str(meal or "").strip().casefold()
        kind_name = str(kind or "").strip().casefold()
        if not str(name or "").strip() or (
            meal_name and meal_name not in {"breakfast", "lunch", "dinner", "snack"}
        ):
            return {"success": False, "output": "Name the venue and meal to remember.", "data": None}
        cuisine_term = cuisine_for_term(name)
        if cuisine_term:
            return self._remember_cuisine(
                cuisine=cuisine_term, polarity="like",
                meal=meal_name, regions=regions,
            )
        saved = remember_venue_like(
            self._wiki(), name, meal=meal_name or None,
            kind=kind_name or "chain", regions=regions,
        )
        if not saved:
            return {"success": False, "output": "I couldn't save that meal preference.", "data": None}
        message = (
            f"I'll nudge {name.strip()} up the list for {meal_name} on future trips."
            if meal_name else
            f"I'll nudge {name.strip()} up the list on future trips."
        )
        return {
            "success": True,
            "output": message,
            "data": {
                "name": name.strip(),
                "meal": meal_name or None,
                "kind": kind_name or "chain",
            },
        }

    def _remember_cuisine(
        self, cuisine: str = "", polarity: str = "dislike",
        meal: str = "", regions: list[str] | None = None, **_: Any,
    ) -> dict[str, Any]:
        """Persist a cuisine-class preference (structured + prose).

        The CODE tier is :func:`place_ranking.candidates_for`'s
        ``cuisine_exclude`` (a filter) and ``preference_bonus_s``'s
        ``cuisine_preferred`` (a nudge); the prose line rides prompts as
        guidance. Like/dislike share this one action because the thing being
        remembered is the same in both cases — a class, not a place.
        """
        from src.plugins.skills.trip_memory import remember_cuisine

        meal_name = str(meal or "").strip().casefold()
        polarity_name = str(polarity or "dislike").strip().casefold()
        cuisine_name = str(cuisine or "").strip()
        if not cuisine_name or (
            meal_name and meal_name not in {"breakfast", "lunch", "dinner", "snack"}
        ):
            return {"success": False, "output": "Name the cuisine to remember.", "data": None}
        saved = remember_cuisine(
            self._wiki(), cuisine_name,
            polarity=polarity_name if polarity_name in ("like", "dislike") else "dislike",
            meal=meal_name or None,
            regions=regions,
        )
        if not saved:
            return {"success": False, "output": "I couldn't save that preference.", "data": None}
        if polarity_name == "like":
            message = (
                f"I'll favour {cuisine_name} cuisine for {meal_name} on future trips."
                if meal_name else
                f"I'll favour {cuisine_name} cuisine on future trips."
            )
        else:
            message = (
                f"I won't offer {cuisine_name} venues for {meal_name} on future trips."
                if meal_name else
                f"I won't offer {cuisine_name} venues on future trips."
            )
        return {
            "success": True,
            "output": message,
            "data": {
                "cuisine": cuisine_name,
                "polarity": polarity_name,
                "meal": meal_name or None,
            },
        }

    def _suggest_stay(
        self,
        day: int | None = None,
        limit: int = 5,
        **_: Any,
    ) -> dict[str, Any]:
        """Offer somewhere to stop the night, and ask the traveller to choose.

        This is a **question**, not an edit.  It does not add a stop, does not
        move any time, and does not split a day: a hotel is a preference, and
        the code has no standing to pick one.  What code *can* do is find the
        real properties near the end of the day, which is why this exists.

        The reply carries a ``needs_choice`` block for hosts that can render
        widgets, and the same content as text for hosts that cannot.  Both
        present the identical ordered list, so "2" means the same hotel either
        way.
        """
        if not self._current_plan:
            self._restore_current_plan()
        trip_plan = self._current_trip_plan

        if trip_plan is None or not getattr(trip_plan, "days", None):
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }

        days = trip_plan.days
        if day is None:
            # Default to the first overnight we can actually answer. Offering
            # "nothing to suggest" when day 2 has a perfectly good list is the
            # unhelpful kind of correct — the traveller asked where to stop and
            # we declined while holding the answer.
            index = 0
            for position in range(len(days) - 1):
                if self._propose_overnight(position) is not None:
                    index = position
                    break
        else:
            index = max(0, int(day) - 1)

        request = self._propose_overnight(index)
        if request is None:
            where = days[index].date or f"day {index + 1}"
            # No list to answer, so there is nothing pending to answer.
            self._pending_choice = None
            return {
                "success": True,
                "output": (
                    f"Nothing to suggest for the night of {where} — there is no "
                    f"lodging near where that day ends on this route.\n\n"
                    f"Name a hotel you have booked and it will be added to the plan."
                ),
                "data": None,
            }

        from src.llm.stay_proposals import render_choice_text

        request["limit"] = limit
        # Remember it: the reply must be read against *this* list.
        self._pending_choice = request
        return {
            "success": True,
            "output": render_choice_text(request),
            "data": request,
            # Rendered by the host, never by the skill: this component must stay
            # usable from a chat-only orchestrator and from a test.
            "needs_choice": request,
        }

    def _choose_stay(
        self,
        choice: str = "",
        day: int | None = None,
        remember: bool = True,
        **_: Any,
    ) -> dict[str, Any]:
        """Accept the traveller's answer to an overnight offer.

        ``choice`` is either a ``ref`` from the list they were shown ("2") or a
        hotel they name themselves.  A name we do not recognise is **not**
        resolved to the nearest match — it is added as the traveller typed it,
        because they have told us what they booked and second-guessing a person
        about their own reservation is the wrong kind of helpful.
        """
        if not self._current_plan:
            self._restore_current_plan()
        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }
        if not str(choice or "").strip():
            return {
                "success": False,
                "output": "choose_stay needs an answer — a number, or the name.",
                "data": None,
            }

        trip_plan = self._current_trip_plan
        days = trip_plan.days if trip_plan is not None else []
        if not days:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }

        # ⚠️ Resolve against **the request the traveller was actually shown**.
        #
        # ``_suggest_stay`` scans forward for the first day it can answer, so on
        # a route whose first day boundary has no exit nearby it offers day 2.
        # Recomputing "day 1" here resolved the reply against a *different*
        # (empty) list, and the answer "2" was then taken as a hotel name —
        # adding a stop called "2". The user answered a question about one
        # list; the answer must be read against that list.
        #
        # ⚠️ Only a *stay* request, though. ``_pending_choice`` is one slot
        # shared by every question this skill asks, and a saved-plan offer
        # that happens to be the one on screen has no ``day_index`` — reading
        # one off it would answer the wrong question and clear a live one.
        pending = self._pending_choice
        if pending and not (
            pending.get("kind") == "overnight" or "day_index" in pending
        ):
            pending = None
        request = pending or self._propose_overnight(
            max(0, int(day) - 1) if day is not None else 0
        )
        index = int((request or {}).get("day_index") or 0)
        # The offer has now been answered, whatever the outcome.
        if pending is not None:
            self._pending_choice = None

        if index >= len(days) - 1:
            return {
                "success": False,
                "output": (
                    "The last day ends at the destination, so there is no "
                    "overnight to choose there."
                ),
                "data": None,
            }

        chosen = None
        problem = None
        if request:
            from src.llm.stay_proposals import resolve_choice

            chosen, problem = resolve_choice(request, str(choice))

        if chosen is None:
            if problem == "ambiguous":
                return {
                    "success": False,
                    "output": (
                        f"That matches more than one option: {choice!r}. "
                        f"Which one did you mean?"
                    ),
                    "data": None,
                }
            if request and problem == "not_found":
                return {
                    "success": False,
                    "output": (
                        f"{choice!r} is not one of the options near where that "
                        f"day ends. Nearest exit is "
                        f"{request.get('exit_ref') or 'unknown'} in "
                        f"{request.get('state') or 'an unknown state'} — which "
                        f"exit number is it near?"
                    ),
                    "data": None,
                }
            # No list at all: the traveller named a hotel. Take their word.
            chosen = {
                "ref": "named",
                "name": str(choice).strip(),
                "exit_ref": (request or {}).get("exit_ref", ""),
                "url": "",
                "age_note": "named by you",
            }

        # ⚠️ Zero dwell, deliberately. An overnight is where the day *ends*, not
        # time spent inside it — ``derive_days`` sums every stop's dwell into
        # the arrival, so a 12-hour hotel stay would report finishing at 04:00
        # the next morning. The night is accounted for by the next day's start,
        # and the stop's purpose is to name the boundary.
        return self._add_stop(
            day=index + 1,
            stop_type="overnight",
            name=chosen.get("name", ""),
            duration="0 min",
            notes=chosen.get("exit_ref", ""),
            location=chosen.get("url", ""),
            remember=remember,
        )

    def _remove_stop(
        self,
        day: int | None = None,
        name: str = "",
        remember: bool = True,
        scope: str = "",
        reason: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Drop a place the user no longer wants, e.g. a place that has closed.

        Three orthogonal dials, and keeping them separate is the point:

        ``remember``
            ``False`` means "not this time" — remove it and say nothing more.
            ``True`` means "don't offer it again", and *where* that is
            remembered is decided by ``scope``.

        ``scope``
            Which tier records the rejection.  ``"trip"`` (the default) records
            it on this plan's ``dislikes``, so it dies with the trip.  ``"all"``
            ALSO writes a durable line to ``travel/trip-preferences.md``, which
            is where a genuinely permanent fact belongs — a place that has
            closed, a brand that is never to be suggested again — and which
            ranking reads on every subsequent trip.

            ⚠️ The wiki page was, until now, **write-only**: a reader and a
            writer existed and nothing called either. A rejection recorded as
            "all trips" would have looked recorded and changed nothing.

            It is never a wiki-only write: an "all trips" rejection is recorded
            in *both* places, because the current plan still needs to stop
            offering it even if the durable page is unavailable.

        ``reason``
            Why the traveller rejected it, in their words.  A reason that says
            the place is permanently gone ("it's closed") makes the duration
            unambiguous, so it is inferred and **nothing is asked**. Anything
            else, and including no reason at all, leaves the duration genuinely
            undecided — so the rejection is recorded as this-trip immediately
            and the scope question is offered. The question can then only widen
            it (all trips) or narrow it (today); it can never leave the
            traveller's rejection unrecorded because a prompt went unanswered.
        """
        if not self._current_plan:
            self._restore_current_plan()
        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }
        if not name:
            return {
                "success": False,
                "output": "remove_stop needs the stop's name.",
                "data": None,
            }

        # Match on the name, case-insensitively and as a substring, so
        # "cici" finds "Cici's Pizza".  Exact-only matching would make the
        # feature useless in the one case it exists for.
        #
        # ⚠️ BOTH lists are scanned.  This used to read ``stops`` only, which
        # meant the rejection could not reach the places the ranking actually
        # offers — those live in ``suggested_places``, deliberately not stops,
        # so "not Cici's" after a ranking pass returned "No stop matching".
        # Every existing test added Cici's as a real stop, so the suite was
        # green over a path that did not work in the case it exists for.
        needle = str(name).strip().lower()
        removed: list[str] = []
        removed_stops = 0
        removed_suggestions = 0
        for entry in self._current_plan.get("days", []):
            if day is not None and entry.get("day") != day:
                continue
            kept = []
            for stop in entry.get("stops", []) or []:
                label = str(stop.get("name", "") or "")
                if needle and needle in label.lower():
                    removed.append(label)
                    removed_stops += 1
                else:
                    kept.append(stop)
            if len(kept) != len(entry.get("stops", []) or []):
                entry["stops"] = kept

            suggestions = entry.get("suggested_places") or []
            kept_suggestions = []
            for place in suggestions:
                label = str(place.get("name", "") or "")
                if needle and needle in label.lower():
                    removed.append(label)
                    removed_suggestions += 1
                else:
                    kept_suggestions.append(place)
            if len(kept_suggestions) != len(suggestions):
                entry["suggested_places"] = kept_suggestions

        # De-duplicate while preserving order: the same place can be both a
        # stop and a suggestion, and the reply should name it once.
        seen: set[str] = set()
        removed = [n for n in removed if not (n in seen or seen.add(n))]

        if not removed:
            where = f" on Day {day}" if day is not None else ""
            return {
                "success": False,
                "output": (
                    f"No stop or suggestion matching {name!r}{where} in the "
                    "current plan."
                ),
                "data": None,
            }

        # Mirror onto the positioned plan so the table agrees with the dict.
        # Only stops live there — ``suggested_places`` never reaches PlanDay —
        # so passing the deduped list is safe: names with no matching stop are
        # simply not found by the mirror.
        self._remove_stop_from_trip_plan(removed)

        # ⚠️ Resolve the duration BEFORE recording anything, because the two
        # tiers it can land in are written below.
        #
        # Precedence: an explicit ``scope`` wins (the host or the picker
        # already decided); otherwise a reason that says the place is
        # permanently gone settles it with no question; otherwise it is
        # genuinely undecided and the traveller is asked.
        from src.plugins.skills.trip_memory import infer_scope

        chosen_scope = str(scope or "").strip().lower()
        if not chosen_scope:
            chosen_scope = infer_scope(reason) or "trip"
        ask = (
            remember
            and chosen_scope == "trip"
            and not infer_scope(reason)
        )

        persisted_all = False
        if remember:
            # Always record on the plan. Even an all-trips rejection needs the
            # current plan to stop offering the place, and the durable page is
            # best-effort — a wiki that cannot be written must not silently
            # downgrade the rejection to "just this once".
            trip_plan = self._current_trip_plan
            if trip_plan is not None:
                dislikes = list(getattr(trip_plan, "dislikes", None) or [])
                for label in removed:
                    if label not in dislikes:
                        dislikes.append(label)
                trip_plan.dislikes = dislikes
                self._save_current_plan(bump_revision=True)

            if chosen_scope == "all":
                persisted_all = self._remember_forever(removed)

        # Say what was removed, of what kind, and for how long. "1 stop" after
        # dropping a suggestion reads as though nothing happened.
        parts = []
        if removed_stops:
            parts.append(f"{removed_stops} stop(s)")
        if removed_suggestions:
            parts.append(f"{removed_suggestions} suggestion(s)")

        if ask:
            # The place is gone and the rejection is recorded for this trip;
            # the only open question is how long. Offered as one question —
            # never stacked behind another.
            request = self._offer_scope_question(removed, day=day)
            return {
                "success": True,
                "output": (
                    f"Removed {', '.join(parts)}: {', '.join(removed)}. "
                    "I won't suggest it again on this trip — tell me if that "
                    "should last longer.\n\n"
                    f"{request['question']}"
                ),
                "data": {
                    "removed": removed,
                    "remembered": True,
                    "scope": "trip",
                    "persisted_all": False,
                    "removed_stops": removed_stops,
                    "removed_suggestions": removed_suggestions,
                },
                "needs_choice": request,
            }

        duration = ""
        if remember:
            duration = (
                " Won't suggest it again on any trip."
                if persisted_all else
                " Won't suggest it again on this trip."
            )

        return {
            "success": True,
            "output": (
                f"Removed {', '.join(parts)}: {', '.join(removed)}."
                + duration
            ),
            "data": {
                "removed": removed,
                "remembered": bool(remember),
                "scope": chosen_scope,
                "persisted_all": persisted_all,
                "removed_stops": removed_stops,
                "removed_suggestions": removed_suggestions,
            },
        }

    def _offer_scope_question(
        self, removed: list[str], *, day: int | None = None,
    ) -> dict[str, Any]:
        """Ask how long a rejection lasts, and remember the question.

        ⚠️ One question, offered once. The rejection itself has *already* been
        applied and recorded as this-trip by the time this is called, so the
        answer can only widen it (all trips) or narrow it (today). A traveller
        who ignores the prompt still never sees the place again on this trip —
        the prompt is not load-bearing for the rejection, only for its
        duration.

        The ids travel with the request so :meth:`choose_scope` can apply the
        answer to exactly these names, even if the plan changes in between.
        """
        from src.ui.choice_picker import build_picker

        names = list(removed)
        subject = names[0] if len(names) == 1 else f"{len(names)} places"
        request = build_picker(
            kind="rejection_scope",
            question=f"How long should I remember that {subject} is out?",
            options=[
                {"id": SCOPE_DAY, "label": "Just today"},
                {"id": SCOPE_TRIP, "label": "This trip"},
                {"id": SCOPE_ALL, "label": "All trips"},
            ],
            # ⚠️ Exactly three answers. An "Other" row would be a fourth
            # option the traveller could click and nothing could resolve.
            allow_free_text=False,
            removed=names,
            day=day,
        )
        self._pending_choice = request
        return request

    @staticmethod
    def _scope_from_text(text: str, pending: dict[str, Any]) -> str:
        """Map a *typed* answer to a scope id, or ``""`` when it is not one.

        ⚠️ **Word boundaries, not substrings** — the same trap that made the
        hotel picker read "Miami" as an overnight question ("inn" inside
        "Miam**i**"... and "night" inside "mid**night**"). Here the hazard is
        "all" inside "small" and "trip" inside "tropical", so a substring rule
        would answer a question the traveller never asked.

        The button labels are tried first (exact), so "All trips" and
        "Just today" both resolve; then plain words for the typed case.
        """
        from src.ui.choice_picker import label_to_ref

        lowered = " ".join(str(text or "").split()).casefold().strip()
        if not lowered:
            return ""

        exact = label_to_ref(pending, str(text).strip())
        if exact in (SCOPE_DAY, SCOPE_TRIP, SCOPE_ALL):
            return exact

        words = set(re.findall(r"[a-z']+", lowered))
        if words & {"forever", "always", "never", "any", "all"}:
            return SCOPE_ALL
        if "today" in words or "tonight" in words:
            return SCOPE_DAY
        if "trip" in words or "route" in words or "journey" in words:
            return SCOPE_TRIP
        return ""

    def _choose_scope(self, choice: str = "", **_: Any) -> dict[str, Any]:
        """Apply the traveller's answer to the outstanding scope question.

        ``today`` **undoes** the provisional plan record rather than merely
        leaving it alone: "just today" means do not remember it, and a name
        left on ``dislikes`` would shadow the place for the rest of the trip —
        silently, and with nothing on screen to say why.

        ⚠️ Accepts either the opaque id (``scope:all``) or the **label the
        button showed** ("All trips"). The Gradio path resolves the label to
        an id first, but a typed or chat-channel answer arrives as the words
        themselves, and rejecting "all trips" as "not a valid answer" would
        look like the system ignoring the traveller.
        """
        answer = str(choice or "").strip()
        pending = self._pending_choice

        if pending is None or pending.get("kind") != "rejection_scope":
            return {
                "success": False,
                "output": "There is no rejection-scope question to answer.",
                "data": None,
            }

        if answer not in (SCOPE_DAY, SCOPE_TRIP, SCOPE_ALL):
            answer = self._scope_from_text(answer, pending)
        if answer not in (SCOPE_DAY, SCOPE_TRIP, SCOPE_ALL):
            # ⚠️ Keep the question. Dropping it on a bad answer would leave the
            # traveller with a question they can no longer reply to.
            return {
                "success": False,
                "output": (
                    "I didn't catch that — today, this trip, or all trips?"
                ),
                "data": None,
                "needs_choice": pending,
            }

        names = [str(n) for n in (pending.get("removed") or []) if str(n or "").strip()]
        if not names:
            self._pending_choice = None
            return {
                "success": False,
                "output": "I lost track of which place that was about.",
                "data": None,
            }

        # Answered, whatever happens next.
        self._pending_choice = None

        trip_plan = self._current_trip_plan
        if answer == SCOPE_DAY and trip_plan is not None:
            dislikes = [
                n for n in (getattr(trip_plan, "dislikes", None) or [])
                if n not in names
            ]
            trip_plan.dislikes = dislikes
            self._save_current_plan(bump_revision=True)
            return {
                "success": True,
                "output": (
                    f"Understood — just today. I won't treat "
                    f"{', '.join(names)} as off-limits for the rest of the trip."
                ),
                "data": {"removed": names, "scope": "day"},
            }

        if answer == SCOPE_ALL:
            wrote = self._remember_forever(names)
            return {
                "success": True,
                "output": (
                    f"Understood — not on any trip. I won't suggest "
                    f"{', '.join(names)} again."
                    if wrote else
                    f"Removed for this trip, but I could not save that as a "
                    f"lasting note about {', '.join(names)} — it will still "
                    "be avoided on this trip."
                ),
                "data": {
                    "removed": names, "scope": "all", "persisted_all": wrote,
                },
            }

        return {
            "success": True,
            "output": (
                f"Understood — just this trip. I won't suggest "
                f"{', '.join(names)} again while we're on this route."
            ),
            "data": {"removed": names, "scope": "trip"},
        }

    # -- The calendar ------------------------------------------------------
    #
    # One question, asked once, at the moment the plan first has a date and a
    # start time. Afterwards there are only two states and neither of them
    # asks anything: an event exists, so it is kept in step with the plan
    # silently; or it does not, and the traveller has already had their say.

    @staticmethod
    def _calendar_span(trip_plan: Any) -> tuple[str, str]:
        """The plan's first departure and final arrival, as local ISO strings.

        ``("", "")`` when the plan is undated — a trip with no date has no
        start time, and an event with no start time is not an event.
        """
        days = list(getattr(trip_plan, "days", None) or [])
        if not days:
            return "", ""
        start = str(getattr(days[0], "depart_at", "") or "")
        if not start:
            return "", ""
        end = str(getattr(days[-1], "arrive_at", "") or "")
        if not end or end < start:
            # No measured arrival. An hour is what the calendar itself defaults
            # to; inventing an arrival the plan does not claim would put a
            # time on the user's calendar that no arithmetic supports.
            try:
                from datetime import datetime, timedelta

                end = (
                    datetime.fromisoformat(start) + timedelta(hours=1)
                ).isoformat()
            except (ValueError, TypeError):
                end = start
        return start, end

    def _offer_calendar(self) -> str:
        """Ask once whether this trip belongs on the calendar.

        Returns the question line to append to the reply, or ``""``.

        Three states, and only one of them asks:

        * an event exists → keep it in step with the plan and say nothing. The
          traveller already answered this question; asking again is asking
          twice, and a moved departure is not a new decision.
        * already asked → say nothing. "No" and "ignored" get the same
          treatment, and a plan is re-cut many times over its life — the flag
          records the *question*, not the answer, so it is set at offer time.
        * otherwise — and only with a date **and** a start time, and only when
          a calendar is actually wired up — ask.
        """
        if self._calendar_store is None:
            return ""
        trip_plan = self._current_trip_plan
        if trip_plan is None:
            return ""
        start, end = self._calendar_span(trip_plan)
        if not start:
            return ""

        plan_id = str(getattr(trip_plan, "plan_id", "") or "")
        trip_id = str(getattr(trip_plan, "trip_id", "") or "")
        pending = self._pending_choice
        if pending and pending.get("kind") == CALENDAR_KIND:
            # Keyed on the *trip*, never the plan: a re-cut mints a new
            # ``plan_id`` every time, so comparing ids here would drop a
            # perfectly live question on the next "make it 3 days". A
            # different trip, though, is a different question — showing its
            # buttons when the new plan offers none would answer something
            # the traveller is no longer looking at.
            asked_for = str(pending.get("trip_id") or "")
            if asked_for and asked_for != trip_id:
                self._pending_choice = None

        extra = trip_plan.model_extra
        event_id = str(extra.get(_CAL_EVENT_ID) or "")
        if event_id:
            self._sync_calendar_event(trip_plan, event_id, start, end)
            return ""
        if extra.get(_CAL_ASKED):
            return ""

        from src.ui.choice_picker import build_picker

        request = build_picker(
            kind=CALENDAR_KIND,
            question="Do you want this added to your calendar? [Yes|No]",
            options=[
                {"id": CAL_YES, "label": "Yes"},
                {"id": CAL_NO, "label": "No"},
            ],
            # Exactly two answers, and no "Other" row: a Yes/No is not a
            # question whose answer improves with prose, and a third button
            # would have nothing behind it.
            allow_free_text=False,
            start=start,
            end=end,
            plan_id=plan_id,
            trip_id=trip_id,
        )
        self._pending_choice = request
        extra[_CAL_ASKED] = True
        self._save_current_plan()
        return str(request["question"])

    def _sync_calendar_event(
        self, trip_plan: Any, event_id: str, start: str, end: str
    ) -> None:
        """Move an existing event to match the plan. Silent, by design.

        The traveller said yes to *having* the event. A departure they then
        changed is not a second question — it is bookkeeping, and putting it
        back in front of them would be asking the same thing twice.

        Nothing is written when the times already match: an update bumps the
        row and marks it dirty for the provider sync, so a no-op update would
        push a change to Google every time the plan was re-cut.
        """
        extra = trip_plan.model_extra
        if (
            str(extra.get(_CAL_START) or "") == start
            and str(extra.get(_CAL_END) or "") == end
        ):
            return

        tz = str(extra.get(_CAL_TZ) or "").strip()
        if not tz:
            from src.llm.time_awareness import resolve_local_tz

            tz = resolve_local_tz()
        try:
            updated = self._calendar_store.update(
                event_id, start_time=start, end_time=end, timezone=tz,
            )
        except Exception as exc:  # noqa: BLE001 — never break the plan
            logger.warning("Could not update calendar event %s: %s", event_id, exc)
            return
        if updated is None:
            # Deleted upstream (or by hand). Drop the link rather than keep
            # updating a row that is not there; ``calendar_asked`` stays, so
            # the traveller is not re-prompted for a trip they already ruled on.
            logger.info("Calendar event %s is gone; dropping the link.", event_id)
            for key in (_CAL_EVENT_ID, _CAL_START, _CAL_END):
                extra.pop(key, None)
            self._save_current_plan()
            return

        extra[_CAL_START] = start
        extra[_CAL_END] = end
        self._save_current_plan()
        logger.info("Calendar event %s moved to %s.", event_id, start)

    def _carry_calendar_link(self, previous: Any, trip_plan: Any) -> None:
        """Copy the calendar link from the plan this one replaces.

        A re-cut builds a brand-new ``TripPlan`` with a new id and an empty
        ``model_extra``, so without this the event created for the trip would
        be orphaned by the first "make it 3 days" — and the next plan would
        ask the calendar question all over again.

        Only the *same* trip carries it. A plan with different endpoints is a
        different trip, and inheriting its event would silently move somebody
        else's entry.
        """
        if previous is None or previous is trip_plan:
            return
        same_trip = (
            str(getattr(previous, "route_origin", "") or "")
            == str(getattr(trip_plan, "route_origin", "") or "")
            and str(getattr(previous, "route_destination", "") or "")
            == str(getattr(trip_plan, "route_destination", "") or "")
        )
        if not same_trip:
            return
        for key in (_CAL_EVENT_ID, _CAL_ASKED, _CAL_START, _CAL_END, _CAL_TZ):
            if key in previous.model_extra:
                trip_plan.model_extra[key] = previous.model_extra[key]

    def _is_pending_calendar_answer(self, query: str) -> bool:
        """Is *query* an answer to the calendar question that is on screen?

        Asked before anything else reads the message, because right now the
        traveller is looking at two buttons. "no" carries no trip vocabulary at
        all, so the change detector would answer *"I could not tell what to
        change"* to a question with Yes and No under it.
        """
        pending = self._pending_choice
        if not pending or pending.get("kind") != CALENDAR_KIND:
            return False
        return calendar_answer(query, pending) is not None

    # -- Graduation: "save this frequently-seen venue?" ----------------------

    def _offer_graduation(self) -> str:
        """Ask once whether something frequent should become a preference.

        Returns the question line to append to the reply, or ``""``.

        Two candidate kinds share one question slot and one answer path:

        * **venue** (first) — a frequently-observed food venue → saves via
          ``remember_venue_like``;
        * **cuisine** (fallback) — a lexicon class matched by ≥
          :data:`~src.plugins.skills.trip_memory.GRADUATION_MIN_VENUES`
          distinct observed venues with enough combined sightings → saves
          via ``remember_cuisine``. Venue-first is deliberate: a single-chain
          habit graduates the venue, and asking "save mexican?" straight
          after "save Taco Bell?" is the same evidence twice.

        Mirrors :meth:`_offer_calendar` in every structural way that matters:
        one question at a time (any other pending choice vetoes), the flag
        records the *question* at offer time so "no" and "ignored" get the
        same never-ask-again treatment, and the question is both text and
        buttons so a chat channel that cannot draw a picker can still answer.
        """
        if self._pending_choice is not None:
            return ""
        wiki = self._wiki()
        if wiki is None:
            return ""

        from src.plugins.skills.trip_memory import (
            GRADUATION_OFFERED,
            cuisine_graduation_candidates,
            graduation_candidates,
            set_cuisine_graduation_state,
            set_graduation_state,
        )
        from src.ui.choice_picker import build_picker

        try:
            candidates = graduation_candidates(wiki)
        except Exception as exc:  # noqa: BLE001 — an offer must never break a reply
            logger.info("Graduation offer skipped: %s", exc)
            return ""

        if candidates:
            top = candidates[0]
            name = str(top.get("name") or "").strip()
            count = int(top.get("count") or 0)
            if not name:
                return ""
            request = build_picker(
                kind=GRADUATION_KIND,
                question=(
                    f"Save {name} as a travel preference? It appears in "
                    f"{count} of your plans and documents. [Yes|No]"
                ),
                options=[
                    {"id": GRAD_YES, "label": "Yes"},
                    {"id": GRAD_NO, "label": "No"},
                ],
                # Exactly two answers, like the calendar: a Yes/No whose answer
                # improves with prose is not this question.
                allow_free_text=False,
                name=name,
                kind_record=str(top.get("kind") or "chain"),
                count=count,
            )
            # Marked at OFFER, before any answer exists — the flag records that
            # the question was asked, not what they said. A plan is re-cut many
            # times; re-offering on every build would nag.
            if not set_graduation_state(wiki, name, GRADUATION_OFFERED):
                # Could not persist the ask → do not ask at all: an unpersisted
                # offer repeats on every future plan, which is the nagging the
                # flag exists to prevent.
                logger.info("Graduation offer not persisted; skipping question")
                return ""
            self._pending_choice = request
            return str(request["question"])

        # No venue candidate → the class-level twin, same slot and answers.
        try:
            cuisine_candidates = cuisine_graduation_candidates(wiki)
        except Exception as exc:  # noqa: BLE001 — an offer must never break a reply
            logger.info("Cuisine graduation offer skipped: %s", exc)
            return ""
        if not cuisine_candidates:
            return ""
        top = cuisine_candidates[0]
        cuisine = str(top.get("cuisine") or "").strip()
        venues = int(top.get("venues") or 0)
        if not cuisine:
            return ""
        request = build_picker(
            kind=GRADUATION_KIND,
            question=(
                f"Save {cuisine} cuisine as a travel preference? Seen at "
                f"{venues} places across your documents. [Yes|No]"
            ),
            options=[
                {"id": GRAD_YES, "label": "Yes"},
                {"id": GRAD_NO, "label": "No"},
            ],
            allow_free_text=False,
            cuisine=cuisine,
            venues=venues,
            count=int(top.get("sources") or 0),
        )
        if not set_cuisine_graduation_state(wiki, cuisine, GRADUATION_OFFERED):
            logger.info("Cuisine graduation offer not persisted; skipping question")
            return ""
        self._pending_choice = request
        return str(request["question"])

    def _is_pending_graduation_answer(self, query: str) -> bool:
        """Is *query* an answer to the graduation question on screen?

        Checked after the calendar's own check — only one question is ever
        pending, so ordering only matters for clarity, not correctness — and
        before anything that reads the message as a trip instruction, for the
        same reason as the calendar's: "no" names no change.
        """
        pending = self._pending_choice
        if not pending or pending.get("kind") != GRADUATION_KIND:
            return False
        return graduation_answer(query, pending) is not None

    def _choose_graduation(self, choice: str = "", **_: Any) -> dict[str, Any]:
        """Apply the traveller's Yes/No to the outstanding graduation question.

        Two shapes, discriminated by what the pending request carries:

        * ``cuisine`` present → Yes saves a stated cuisine preference
          (``remember_cuisine``, polarity ``like``); No marks it declined.
        * otherwise (venue) → Yes promotes via ``remember_venue_like``.

        Yes marks the candidate ``graduated`` and No marks it ``declined`` —
        both terminal, so the candidate disappears either way. A failed save
        re-opens the candidate (state reset to ``""``) so the "ask me later"
        in the failure message stays true.
        """
        pending = self._pending_choice
        if not pending or pending.get("kind") != GRADUATION_KIND:
            return {
                "success": False,
                "output": "There is no save-as-preference question to answer.",
                "data": None,
            }

        answer = graduation_answer(choice, pending)
        if answer is None:
            return {
                "success": False,
                "output": "Please choose Yes or No.",
                "data": None,
                "needs_choice": pending,
            }

        name = str(pending.get("name") or "").strip()
        cuisine = str(pending.get("cuisine") or "").strip()
        kind = str(pending.get("kind_record") or "chain")
        self._pending_choice = None
        if not name and not cuisine:
            return {"success": False, "output": "That question expired.", "data": None}

        wiki = self._wiki()
        from src.plugins.skills.trip_memory import (
            GRADUATION_DECLINED,
            GRADUATION_GRADUATED,
            set_cuisine_graduation_state,
            set_graduation_state,
        )

        if cuisine:
            if not answer:
                set_cuisine_graduation_state(wiki, cuisine, GRADUATION_DECLINED)
                return {
                    "success": True,
                    "output": f"Okay — I won't suggest {cuisine} cuisine again.",
                    "data": {"cuisine": cuisine, "graduated": False},
                }
            from src.plugins.skills.trip_memory import remember_cuisine

            saved = remember_cuisine(wiki, cuisine, polarity="like")
            if not saved:
                # Same re-open reasoning as the venue branch: the offer flag
                # is already written, and a dead candidate behind a failed
                # save would make "ask me later" a lie.
                set_cuisine_graduation_state(wiki, cuisine, "")
                return {
                    "success": False,
                    "output": (
                        f"I couldn't save {cuisine} cuisine as a preference — "
                        "the wiki page is not writable right now. You can ask "
                        "me to remember it later."
                    ),
                    "data": None,
                }
            set_cuisine_graduation_state(wiki, cuisine, GRADUATION_GRADUATED)
            return {
                "success": True,
                "output": (
                    f"Saved — I'll favour {cuisine} cuisine on future trips."
                ),
                "data": {"cuisine": cuisine, "graduated": True},
            }

        if not answer:
            set_graduation_state(wiki, name, GRADUATION_DECLINED)
            return {
                "success": True,
                "output": f"Okay — I won't suggest saving {name} again.",
                "data": {"name": name, "graduated": False},
            }

        from src.plugins.skills.trip_memory import remember_venue_like

        saved = remember_venue_like(wiki, name, kind=kind)
        if not saved:
            # Re-open the candidate: the offer flag was written at question
            # time, and leaving it would make "ask me later" in the message
            # below a lie — the auto-offer would never come back. One reset
            # on a failed save cannot nag (the next offer re-writes the flag
            # before asking again), and a persistently unwritable wiki vetoes
            # the offer entirely at offer time anyway.
            set_graduation_state(wiki, name, "")
            return {
                "success": False,
                "output": (
                    f"I couldn't save {name} as a preference — the wiki page "
                    "is not writable right now. You can ask me to remember "
                    "it later."
                ),
                "data": None,
            }
        set_graduation_state(wiki, name, GRADUATION_GRADUATED)
        return {
            "success": True,
            "output": (
                f"Saved — I'll nudge {name} up the list on future suggestions."
            ),
            "data": {"name": name, "graduated": True},
        }

    def _choose_calendar(self, choice: str = "", **_: Any) -> dict[str, Any]:
        """Apply the traveller's Yes/No to the outstanding calendar question.

        Accepts the opaque id a click sends, the label the button showed, or
        the words they typed — resolved by :func:`calendar_answer`, so the
        mouse and the keyboard cannot disagree about what was chosen.
        """
        pending = self._pending_choice
        if not pending or pending.get("kind") != CALENDAR_KIND:
            return {
                "success": False,
                "output": "There is no calendar question to answer.",
                "data": None,
            }

        answer = calendar_answer(choice, pending)
        if answer is None:
            # Keep the question. Clearing it would leave buttons on screen for
            # something that can no longer be replied to.
            return {
                "success": False,
                "output": "Please choose Yes or No.",
                "data": None,
                "needs_choice": pending,
            }

        if not self._current_plan:
            self._restore_current_plan()
        trip_plan = self._current_trip_plan
        # Answered, whatever comes next.
        self._pending_choice = None

        if trip_plan is None:
            return {
                "success": False,
                "output": "There is no active plan to add to the calendar.",
                "data": None,
            }

        # Recorded either way: the question has now been asked and answered,
        # and a plan that is re-cut tomorrow must not ask a third time.
        trip_plan.model_extra[_CAL_ASKED] = True
        self._save_current_plan()

        if not answer:
            return {
                "success": True,
                "output": "Okay — I won't add this trip to your calendar.",
                "data": {"calendar": False},
            }

        if self._calendar_store is None:
            return {
                "success": False,
                "output": "I can't reach a calendar from here — nothing was added.",
                "data": None,
            }

        start, end = self._calendar_span(trip_plan)
        if not start:
            return {
                "success": False,
                "output": (
                    "This plan has no date or departure time yet, so there is "
                    "nothing to put on the calendar."
                ),
                "data": None,
            }

        from src.llm.time_awareness import resolve_local_tz

        tz = resolve_local_tz()
        summary = str(getattr(trip_plan, "name", "") or "Road trip")
        origin = str(getattr(trip_plan, "route_origin", "") or "")
        destination = str(getattr(trip_plan, "route_destination", "") or "")
        try:
            event = self._calendar_store.create(
                summary=summary,
                start_time=start,
                end_time=end,
                location=f"{origin} → {destination}"
                if origin and destination else "",
                description=(
                    f"Road trip: {origin} → {destination}"
                    if origin and destination else ""
                ),
                timezone=tz,
            )
        except Exception as exc:  # noqa: BLE001 — say so, never swallow it
            logger.warning("Could not create the calendar event: %s", exc)
            return {
                "success": False,
                "output": f"I couldn't add that to your calendar: {exc}",
                "data": None,
            }

        extra = trip_plan.model_extra
        extra[_CAL_EVENT_ID] = str(getattr(event, "event_id", "") or "")
        extra[_CAL_START] = start
        extra[_CAL_END] = end
        extra[_CAL_TZ] = tz
        self._save_current_plan()
        return {
            "success": True,
            "output": (
                f"Added to your calendar: **{summary}** — "
                f"{start.replace('T', ' ')} → {end.replace('T', ' ')}."
            ),
            "data": {
                "calendar": True,
                "event_id": extra[_CAL_EVENT_ID],
                "start_time": start,
                "end_time": end,
            },
        }

    # -- The saved-plan question --------------------------------------------

    def _offer_prior_plan(
        self,
        origin: str,
        destination: str,
        *,
        plan_params: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Offer the saved plan for this route, or ``None`` to plan normally.

        The whole point of ``trip_id``: ``_trip_id_for`` hashes the normalised
        endpoints so that "Baltimore, MD" and " baltimore  md " are one trip,
        and ``latest_for_trip`` can then find the earlier document for it.
        That API was written for exactly this question and had no caller —
        ``"the trip we took in June 2025"`` was not answerable.

        Returns a question, never a plan. Loading is the traveller's call: a
        saved itinerary may be a year old, may be for different dates, and
        may be the thing they are trying to get away from.

        The offer quotes the trip's own wiki page (see
        :meth:`_recorded_trip_digest`) so *"load it?"* is asked about a trip
        they can see, rather than about a name and a date.
        """
        trip_id = _trip_id_for(origin, destination)

        try:
            prior = self._store().latest_for_trip(trip_id)
        except Exception as exc:  # noqa: BLE001 — a lookup miss is not an error
            logger.info("Could not look up a saved plan for %s: %s", trip_id, exc)
            return None
        if prior is None:
            return None
        # The plan this session deliberately took on is already theirs —
        # offering it back would be asking them to load what is on screen.
        # It is also the most recently saved document for its trip, so it is
        # what ``latest_for_trip`` just returned.
        if self._session_plan_id and str(prior.plan_id) == self._session_plan_id:
            return None

        updated = str(getattr(prior, "updated_at", "") or "")[:10]
        revision = int(getattr(prior, "revision", 1) or 1)
        name = (
            str(getattr(prior, "name", "") or "").strip()
            or f"{origin} to {destination}"
        )
        detail = f"Saved plan for {origin} → {destination}: **{name}**"
        if updated:
            detail += f" (last updated {updated}"
            detail += f", revision {revision})" if revision > 1 else ")"
        elif revision > 1:
            detail += f" (revision {revision})"

        # What loading will do to the calendar, stated before they choose. The
        # stops are the thing worth reusing; the dates are not — so "starting
        # next week" must never look like it will come back two years old, and
        # a request that named no date must not quietly imply one.
        from src.llm.plan_render import _first_day_date

        wanted = _iso_date(plan_params.get("travel_date"))
        booked = _first_day_date(prior) or ""
        if wanted and wanted != booked:
            detail += f"\nLoading it re-dates the stops to {wanted}."
        elif not wanted and booked:
            detail += f"\nLoading keeps its dates from {booked}."

        from src.ui.choice_picker import build_picker

        question = (
            "Load your saved plan, or plan fresh? [Load saved plan|Plan fresh]"
        )
        request = build_picker(
            kind=PRIOR_PLAN_KIND,
            question=question,
            options=[
                {"id": PRIOR_LOAD, "label": "Load saved plan"},
                {"id": PRIOR_FRESH, "label": "Plan fresh"},
            ],
            # Exactly two answers: a Yes/No is not a question whose answer
            # improves with prose, and a third button would have nothing
            # behind it.
            allow_free_text=False,
            plan_id=str(getattr(prior, "plan_id", "") or ""),
            trip_id=trip_id,
            origin=origin,
            destination=destination,
            plan_params=plan_params,
        )
        self._pending_choice = request
        return self._prior_plan_offer_result(
            request,
            detail=detail,
            digest=self._recorded_trip_digest(
                str(getattr(prior, "plan_id", "") or "")
            ),
        )

    def _recorded_trip_digest(
        self, plan_id: str, *, max_lines: int = 14
    ) -> str:
        """The trip page recorded for *plan_id*, trimmed to a readable excerpt.

        Read **by id**, never through ``wiki_store.search``. Two reasons, and
        both are load-bearing:

        * while a trip is active, ``search_with_wiki`` scopes the wiki half to
          *that* trip (``tests/test_trip_evidence_scoping.py``) precisely so
          one trip's page cannot be cited as another's — so a search could not
          find the page being offered even if it wanted to;
        * with no active plan the search is unscoped and returns whichever page
          ranks highest, which is not a promise about *this* ``plan_id``.

        The page is a **record, not the source of truth**. Route, dates and the
        revision number in the offer all come from the store; what the page has
        that the store does not is the detail written when the trip was
        planned — the hotel the narrative picked and the places ranking put
        forward, neither of which live on ``TripPlan``. Best-effort: a wiki
        that is missing or unreadable yields ``""`` and the offer stands.
        """
        from src.plugins.skills.trip_memory import read_trip_page

        if not plan_id:
            return ""
        wiki = self._wiki()
        if wiki is None:
            return ""
        body = read_trip_page(wiki, plan_id)
        if not body or not body.strip():
            return ""
        lines = [
            line.rstrip()
            for line in body.splitlines()
            # The page's H1 restates the route the offer has already named.
            # "## Day 1" is kept: ``startswith("# ")`` bounds the match to H1.
            if line.strip() and not line.startswith("# ")
        ]
        if not lines:
            return ""
        if len(lines) > max_lines:
            hidden = len(lines) - max_lines
            lines = lines[:max_lines] + [f"… ({hidden} more lines)"]
        return "\n".join(lines)

    @staticmethod
    def _prior_plan_offer_result(
        request: dict[str, Any], detail: str, digest: str = ""
    ) -> dict[str, Any]:
        """Render the offer as a reply.

        ``success: True`` on purpose — a declined-looking result would send
        this through synthesis, and a synthesis pass around a code-rendered
        question is how the two button labels stop matching the two ids.
        """
        parts: list[str] = []
        if detail:
            parts.append(detail)
        if digest:
            parts.append(
                "What that trip recorded:\n"
                + "\n".join(f"> {line}" for line in digest.splitlines())
            )
        parts.append(str(request.get("question") or ""))
        return {
            "success": True,
            "output": "\n\n".join(parts),
            "data": request,
            "needs_choice": request,
        }

    def _drop_prior_plan_offer(self) -> None:
        """Forget an unanswered saved-plan question.

        Called whenever planning actually proceeds: the question has been
        superseded by the plan it was asking about, and leaving it pending
        would put stale buttons under a fresh itinerary.
        """
        if (
            self._pending_choice
            and self._pending_choice.get("kind") == PRIOR_PLAN_KIND
        ):
            self._pending_choice = None

    def _is_pending_prior_plan_answer(self, query: str) -> bool:
        """Is *query* an answer to the saved-plan question that is on screen?

        Same reasoning as :meth:`_is_pending_calendar_answer`: a bare "load
        it" carries no trip vocabulary, so the change detector would answer
        *"I could not tell what to change"* to a question with two buttons
        under it. Checked ahead of everything that reads the message as a
        trip instruction. Only one of the two questions can be pending —
        ``_pending_choice`` is a single slot — so the order between them is
        immaterial.
        """
        pending = self._pending_choice
        if not pending or pending.get("kind") != PRIOR_PLAN_KIND:
            return False
        return prior_plan_answer(query, pending) is not None

    def _choose_prior_plan(self, choice: str = "", **_: Any) -> dict[str, Any]:
        """Load the saved plan, or build a fresh one — whichever they chose."""
        pending = self._pending_choice
        if not pending or pending.get("kind") != PRIOR_PLAN_KIND:
            return {
                "success": False,
                "output": "There is no saved-plan question to answer.",
                "data": None,
            }

        answer = prior_plan_answer(choice, pending)
        if answer is None:
            # Keep the question. Clearing it would leave buttons on screen for
            # something that can no longer be replied to.
            return {
                "success": False,
                "output": "Please choose \"Load saved plan\" or \"Plan fresh\".",
                "data": None,
                "needs_choice": pending,
            }

        plan_id = str(pending.get("plan_id") or "")
        plan_params = dict(pending.get("plan_params") or {})
        # Answered, whatever comes next.
        self._pending_choice = None

        if answer == PRIOR_LOAD:
            # The date this request asked for travels with the choice. Without
            # it the load would restore the calendar the trip was originally
            # built on, and "starting next week" would come back two years old.
            return self._load_plan(
                plan_id=plan_id,
                travel_date=plan_params.get("travel_date"),
            )

        # Already asked — planning fresh must not re-offer the plan they just
        # declined, which is exactly what the default would do.
        return self._plan_trip(**plan_params, _allow_prior_offer=False)

    def _remember_forever(self, names: list[str]) -> bool:
        """Add *names* to the durable all-trips preferences page.

        Appends rather than replaces, and de-duplicates, so recording a second
        rejection never discards the first. Returns whether it was written —
        the caller says "any trip" only when this is true, because promising a
        durable record we failed to save is the same lie as not having one.

        The line is phrased as a *negation* on purpose: it has to carry a
        rejection cue for
        :func:`~src.plugins.skills.trip_memory.exclusions_from_preferences` to
        treat it as a filter rather than as guidance. "Cici's Pizza" alone
        would be ambiguous with a preference *for* it.
        """
        from src.plugins.skills.trip_memory import remember_venue_dislike

        wiki = self._wiki()
        if wiki is None:
            return False
        return all(
            remember_venue_dislike(wiki, name)
            for name in names if str(name or "").strip()
        )

    def _remove_stop_from_trip_plan(self, labels: list[str]) -> None:
        """Remove matching stops from the positioned plan and re-derive.

        A removed stop is *deleted*, not marked: the user said this place does
        not exist any more, and leaving a ``SKIPPED`` ghost would keep it in the
        table's Notes column where the reader would still see it.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is None or not labels:
            return

        from src.llm.plan_render import derive_days, _first_day_date

        needles = [str(x).strip().lower() for x in labels if str(x).strip()]
        changed = False
        for plan_day in getattr(trip_plan, "days", None) or []:
            kept = [
                s for s in (getattr(plan_day, "stops", None) or [])
                if str(getattr(s, "label", "") or "").strip().lower() not in needles
            ]
            if len(kept) != len(plan_day.stops or []):
                plan_day.stops = kept
                changed = True
        if not changed:
            return
        derive_days(trip_plan, config=self._config,
                    start_date=_first_day_date(trip_plan) or None)
        self._save_current_plan(bump_revision=True)

    def _create_todos(self, **_: Any) -> dict[str, Any]:
        """Create todos for booking hotels along the route."""
        if not self._current_plan:
            return {
                "success": False,
                "output": "No active plan. Use 'plan' first.",
                "data": None,
            }

        todos = []
        for day in self._current_plan.get("days", []):
            for stop in day.get("stops", []):
                if stop.get("type") == "hotel":
                    todos.append({
                        "action": "create",
                        "title": f"Book hotel: {stop.get('name', 'TBD')} in {stop.get('location', '?')} (Night {day.get('day', '?')})",
                        "priority": "medium",
                    })

        return {
            "success": True,
            "output": f"Generated {len(todos)} booking todos.",
            "data": todos,
        }

    # -- Ground-truth planning --------------------------------------------

    #: How many candidates to consider when the top hit is rejected.
    _CANDIDATES = 8

    def _resolve_endpoint(self, query: str) -> Any:
        """Resolve *query* to a place, working around geocoder rank quirks.

        Nominatim frequently puts the *wrong* city at rank 1 for a
        ``"City ST"`` query.  Measured, not hypothetical:

        ==================  ==========================================  ========
        query               rank-1 result                            guard
        ==================  ==========================================  ========
        ``Savannah GA``     ``Savannah Gate``, Oakville, Ontario      ✗
        ``Richmond VA``     ``Richmond Vale``, New South Wales, AU    ✗
        ``Raleigh NC``      ``Raleigh``, North Carolina              ✓
        ==================  ==========================================  ========

        The guard already catches both wrong answers, which is the important
        part — but it then throws the trip away, so the user is told "0 miles"
        for a route the geocoder *does* know.  And scanning more candidates does
        not help: Nominatim returns only two for ``Richmond VA`` and neither is
        Virginia.

        What does help is dropping the region token and retrying: bare
        ``Richmond`` returns eight candidates with ``Richmond, Virginia`` at
        rank 0.  So the ladder is: full query → scan candidates → strip the
        region and scan again.  **The region check is never dropped** — it is
        still applied to every candidate, against the *original* query.  That
        is what stops the retry from reintroducing the Savannah bug.

        Raises :class:`~src.llm.geocoding.GeoError` when nothing plausible is
        found, so the caller degrades to the LLM path rather than routing to a
        confidently wrong city.
        """
        from src.llm.geocoding import GeoError, Place

        coordinate_match = _COORDINATE_QUERY_RE.search(query or "")
        if coordinate_match:
            latitude = float(coordinate_match.group("lat"))
            longitude = float(coordinate_match.group("lon"))
            if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                raise GeoError(f"coordinates are out of range in {query!r}")
            label = query[:coordinate_match.start()].strip(" ,;:-")
            return Place(
                lat=latitude,
                lon=longitude,
                display_name=label or f"{latitude}, {longitude}",
            )

        geo = self._geocoding()
        attempts = [query]
        stripped = _strip_region(query)
        if stripped and stripped != query:
            attempts.append(stripped)

        rejected: list[str] = []
        for attempt in attempts:
            try:
                # A ``search`` is used rather than ``resolve`` so every
                # candidate is weighed, not just the first.
                found = geo.search(attempt, limit=self._CANDIDATES)
            except TypeError:
                # A stub or an older service that only offers resolve().
                found = [geo.resolve(attempt)]
            except GeoError:
                continue
            for place in found:
                # Always judged against the ORIGINAL query, never the
                # stripped one — that is the whole safety property.
                if _plausible_match(query, place):
                    if attempt != query:
                        logger.info(
                            "%r resolved only after dropping the region "
                            "(rejected: %s)", query, "; ".join(rejected) or "-",
                        )
                    return place
                rejected.append(str(getattr(place, "display_name", place)))
            if not found:
                logger.info("no candidates for %r", attempt)

        raise GeoError(
            f"could not resolve {query!r} to a real place"
            + (f" (rejected: {'; '.join(rejected)})" if rejected else "")
        )

    def _build_computed_plan(
        self,
        origin: str,
        destination: str,
        travel_date: str,
        max_hours: float,
        start_at: str = "",
        via_points: list[str] | None = None,
        max_driving_days: int | None = None,
        daily_cap_explicit: bool = False,
    ) -> dict[str, Any] | None:
        """Build a plan whose distances and times are measured, not invented.

        This is the step that replaces *"Estimate driving distance and time for
        each day"* with an actual road route.  It resolves both endpoints,
        asks the routing service for the real path, then splits that path into
        days at the configured driving cap.

        Returns ``None`` — never a partial plan — when the ground truth is
        unavailable (routing disabled, a place that will not resolve, a
        provider outage).  A caller that gets ``None`` falls back to the LLM
        path, which is exactly the right degradation: a confidently wrong
        distance is worse than an obviously-approximate one, and the caller can
        say which it got.

        The result deliberately carries **no** hotels, meals, or attractions.
        Those are judgement and taste, which is what the LLM is for; mileage
        and hours are arithmetic, which is what this is for.  The two are
        merged by :meth:`_reconcile_with_narrative`.
        """
        try:
            from src.llm.geocoding import GeoError
            from src.llm.routing import RouteError
        except Exception as exc:  # noqa: BLE001 — degrade to the LLM path
            logger.info("Ground-truth modules unavailable: %s", exc)
            return None

        try:
            # Geocoding is built lazily by ``_resolve_endpoint`` so a routing
            # outage is reported as a routing problem, not a geo one.
            routes = self._routing()
        except Exception as exc:  # noqa: BLE001 — degrade to the LLM path
            logger.info("Routing service unavailable: %s", exc)
            return None

        # -- Resolve endpoints ------------------------------------------------
        # ``_resolve_endpoint`` owns the plausibility guard: it rejects the
        # wrong-city rank-1 results ("Savannah GA" -> Ontario, "Richmond VA" ->
        # Australia) and retries with the region dropped, so the trip is not
        # thrown away for a geocoder quirk it can work around.
        current_set(ProgressStage.ROUTING, detail="looking up locations")
        try:
            start_place = self._resolve_endpoint(origin)
            end_place = self._resolve_endpoint(destination)
            via_places = [
                self._resolve_endpoint(point) for point in (via_points or [])
            ]
        except GeoError as exc:
            logger.info(
                "Could not resolve %r or %r: %s", origin, destination, exc
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.info("Geocoding failed for %r -> %r: %s", origin, destination, exc)
            return None

        # -- Route ------------------------------------------------------------
        current_set(ProgressStage.ROUTING, detail="getting the road route")
        try:
            route = routes.route(
                (start_place.lat, start_place.lon),
                (end_place.lat, end_place.lon),
                via=[(place.lat, place.lon) for place in via_places],
            )
        except RouteError as exc:
            logger.info("Routing failed for %r -> %r: %s", origin, destination, exc)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.info("Unexpected routing error: %s", exc)
            return None

        if not route.steps:
            return None

        return self._split_route_into_days(
            route,
            origin_label=start_place.display_name.split(",")[0] or origin,
            destination_label=end_place.display_name.split(",")[0] or destination,
            travel_date=travel_date,
            max_hours=max_hours,
            start_at=start_at,
            via_points=via_points or [],
            max_driving_days=max_driving_days,
            daily_cap_explicit=daily_cap_explicit,
            # ⚠️ CODE decides this, not the LLM.  "The destination is a hotel"
            # and "the destination is Disneyland" are both answerable from the
            # geocoder's own OSM tag (``Place.is_lodging``), so the question
            # *"do you need somewhere to stay?"* is a lookup, not a judgement.
            # The narrative is told the answer so it can phrase the offer —
            # or, correctly, stay quiet.
            destination_is_lodging=bool(
                getattr(end_place, "is_lodging", False)
            ),
        )

    def _split_route_into_days(
        self,
        route: Any,
        *,
        origin_label: str,
        destination_label: str,
        travel_date: str,
        max_hours: float,
        destination_is_lodging: bool = False,
        start_at: str = "",
        via_points: list[str] | None = None,
        max_driving_days: int | None = None,
        daily_cap_explicit: bool = False,
    ) -> dict[str, Any]:
        """Cut a route into days at the driving cap, measuring each one.

        The cut is made on *driving time*, not distance, because that is the
        thing a driver actually tires of — 200 miles of dense city traffic is
        harder than 200 miles of interstate.

        Each day's figures are read back off the route timeline, so they are
        consistent with the same source as the total: a day's distance is the
        difference between two points on one polyline, not an independent
        estimate that might not add up.

        The day windows and per-day distances are computed by
        :mod:`src.llm.plan_render` against the same :class:`TripPlan` the
        ``get_table`` action renders, so the text summary and the table can
        never disagree about where a day ends or how far it goes.  (The
        previous ``route.distance_at()`` read-off is offset by one step and
        lost an hour of driving at the head of every day.)
        """
        from src.llm.plan_render import _distance_span_m, derive_days
        from src.llm.routing import format_hours
        from src.llm.trip_plan import PlanDay, TripPlan

        total_s = float(route.total_duration_s)
        total_m = float(route.total_distance_m)
        cap_hours = min(
            max(0.5, float(max_hours)),
            max(0.5, float(self._config.drive_hours_hard_max)),
        )

        if max_driving_days is not None:
            hard_cap_hours = max(0.5, float(self._config.drive_hours_hard_max))
            required_hours = total_s / 3600.0 / max_driving_days
            if required_hours > hard_cap_hours:
                minimum_days = math.ceil(total_s / (hard_cap_hours * 3600.0))
                return {
                    "constraint_error": (
                        f"The measured route requires about {total_s / 3600.0:.1f} "
                        f"hours of driving. Even at the {hard_cap_hours:g}-hour "
                        f"daily ceiling, it needs at least {minimum_days} driving "
                        f"days, so it cannot fit within {max_driving_days}. "
                        f"Would you like a plan for at least {minimum_days} days?"
                    ),
                }
            if daily_cap_explicit and required_hours > cap_hours:
                minimum_days = math.ceil(total_s / (cap_hours * 3600.0))
                return {
                    "constraint_error": (
                        f"At your {cap_hours:g}-hour daily limit, the measured "
                        f"route needs at least {minimum_days} driving days, so it "
                        f"cannot fit within {max_driving_days}. Would you like "
                        f"a plan for at least {minimum_days} days?"
                    ),
                }
            if not daily_cap_explicit:
                cap_hours = max(cap_hours, required_hours)

        cap_s = cap_hours * 3600.0

        # Build the windows first — the same partition the table will render.
        days: list[PlanDay] = []
        day_index = 0
        cursor_s = 0.0
        while cursor_s < total_s - 1.0:
            leg_s = min(cap_s, total_s - cursor_s)
            leg_end_s = cursor_s + leg_s
            days.append(PlanDay(
                day_index=day_index,
                start_offset_s=cursor_s,
                end_offset_s=leg_end_s,
            ))
            cursor_s = leg_end_s
            day_index += 1

        if not days:  # pragma: no cover — total_s <= 0 is filtered upstream
            return {}

        # A departure the traveller *stated* is written onto day 1 before the
        # clock is derived, so ``derive_days`` honours it instead of the
        # configured earliest-on-road. Writing it to the day — rather than
        # only passing it down — is what makes it survive the next re-cut:
        # ``PlanDay.start_at`` is the one slot a user's correction owns.
        if start_at and days:
            from src.llm.day_window import parse_hhmm

            parsed = parse_hhmm(str(start_at).strip())
            if parsed is not None:
                days[0].start_at = f"{parsed.hour:02d}:{parsed.minute:02d}"

        trip_plan = TripPlan(
            plan_id=uuid.uuid4().hex[:12],
            trip_id=_trip_id_for(origin_label, destination_label),
            name=f"{origin_label} to {destination_label}",
            route=route,
            route_origin=origin_label,
            route_destination=destination_label,
            route_provider=str(getattr(route, "provider", "") or ""),
            days=days,
            model_extra={
                "via_points": list(via_points or []),
                "max_drive_hours_per_day": cap_hours,
                "max_driving_days": max_driving_days,
            },
        )

        # ── Attach the computed breaks BEFORE deriving the clock ────────────
        # ⚠️ Order is load-bearing.  ``derive_days`` computes each day's finish
        # from ``depart_at + wheel + stops``.  If the stops are attached
        # afterwards — as they were — the arrival time is derived from a day
        # with no stops, and the row then reports an arrival that contradicts
        # the stops printed beside it.  A 1h01m drive with a 30-minute rest stop
        # read "Depart 08:00 … Arrive 09:01" *and* "Rest stop (30 minutes)": two
        # facts, one row, mutually exclusive, and nothing anywhere flagged it.
        #
        # The stop is a real ``PlanStop`` with a real ``dwell_s``, so the clock
        # accounts for it and the summary, the table and the dict all agree.
        for day in days:
            # ⚠️ Added 2026-10-04.  Try the clock-anchored lattice first — it
            # places a real lunch, which the interval lattice cannot — and fall
            # back to the routing service's suggestions when it produces nothing
            # (no corpus, no meal window on a short hop).  Falling back rather
            # than returning an empty list matters: an empty list would be a
            # day with no stops at all, which reads as "you will not stop" and is
            # the exact failure the lattice exists to prevent.
            lattice = None
            try:
                lattice = self._lattice_stops_for_leg(
                    route,
                    day,
                    day.start_offset_s,
                    day.end_offset_s,
                    trip_plan=trip_plan,
                )
            except Exception as exc:  # noqa: BLE001 — a stop is never load-bearing
                logger.warning("Stop lattice failed for a day leg: %s", exc)
                lattice = None

            day.stops.extend(
                lattice if lattice is not None
                else self._plan_stops_for_leg(
                    route, day.start_offset_s, day.end_offset_s,
                )
            )

        self._refresh_boundary_labels(trip_plan)
        derive_days(
            trip_plan, config=self._config, start_date=travel_date or None,
        )
        # The calendar link belongs to the *trip*, so it is carried onto this
        # new document before it replaces the old one. See
        # ``_carry_calendar_link`` — without this the first re-cut would orphan
        # the event the traveller already approved.
        self._carry_calendar_link(self._current_trip_plan, trip_plan)
        self._current_trip_plan = trip_plan

        # Persist immediately, so the plan outlives this process.
        #
        # ⚠️ A first save is *not* a revision — there is nothing for it to be a
        # revision of — so ``bump_revision`` stays off.  Without this the plan
        # lives only as long as the skill instance, and the skill is a
        # singleton: re-planning works all session and vanishes on restart.
        self._save_current_plan()

        # Project each PlanDay back into the dict the LLM reconcile path and the
        # summary both consume, so there is one source of truth behind them.
        out_days: list[dict[str, Any]] = []
        for i, day in enumerate(days):
            leg_s = day.drive_s()
            span_m = _distance_span_m(trip_plan, day)
            is_last = day.end_offset_s >= total_s - 1.0
            out_days.append({
                "day": day.day_index + 1,
                "date": day.date,
                "start": origin_label if i == 0 else day.start_label,
                "end": destination_label if is_last else day.end_label,
                "driving_hours": round(leg_s / 3600.0, 2),
                "driving_time": format_hours(leg_s),
                "distance_miles": (
                    round(span_m / 1609.344, 1) if span_m is not None else None
                ),
                "depart_at": day.depart_at,
                "arrive_at": day.arrive_at,
                # From the day's own PlanStops, so the dwell times here are the
                # same ones the arrival above was derived from.
                "stops": [self._stop_to_dict(s) for s in day.stops],
                # Wall-clock elapsed, so a reader (and the narrative LLM) can
                # see that depart + drive + stops == arrive.
                "elapsed_time": format_hours(day.drive_s() + day.stop_s()),
                # Offsets are kept so the plan stays resumable and re-derivable
                # rather than being a dead list of numbers.
                "start_offset_s": round(day.start_offset_s, 1),
                "end_offset_s": round(day.end_offset_s, 1),
                "start_label": day.start_label,
                "end_label": day.end_label,
            })

        return {
            "total_distance_miles": round(total_m / 1609.344, 1),
            "total_driving_hours": round(total_s / 3600.0, 2),
            "total_driving_time": format_hours(total_s),
            "days": out_days,
            "via_points": list(via_points or []),
            "hotel_suggestions": [],
            # Whether the destination already IS somewhere to sleep.  Carried as
            # a measured fact so the narrative can be told "the user is already
            # going to a hotel" rather than left to infer it from the name.
            "destination_is_lodging": bool(destination_is_lodging),
            # And whether an overnight exists at all: a trip that fits in one
            # day has no night away, so a "hotel suggestion" is not merely
            # redundant, it is arithmetically impossible.
            "has_overnight": len(days) > 1,
            # A flag the summary can report, so a plan that fell back is
            # visibly different from one that was measured.
            "source": "routing_service",
        }

    def _plan_stops_for_leg(
        self, route: Any, start_s: float, end_s: float
    ) -> list[Any]:
        """Computed break stops within one day, as real :class:`PlanStop`s.

        Break *timing* is computed (it follows from the route and the
        configured interval) while what is actually *there* comes from the
        exits near that point — which is the part that must never be invented.

        These are attached to the ``PlanDay`` **before** the clock is derived,
        so the day's finish accounts for the dwell time.  Returning real stops
        rather than dicts is what makes that possible: a dict has no place in
        ``DayWindow``'s arithmetic, so a dict-based stop could only ever be
        *described*, never *counted*.
        """
        from src.llm.routing import format_hours
        from src.llm.trip_plan import PlanStop, StopKind

        # Exit / POI lookup is the slow, network-bound part of planning a leg.
        current_set(
            ProgressStage.FETCHING, detail=f"places near the route"
        )
        try:
            suggestions = self._routing().suggest_breaks(
                route, start_s=start_s, end_s=end_s
            )
        except Exception as exc:  # noqa: BLE001 — a missing break is not a failure
            logger.info("Break suggestions unavailable: %s", exc)
            return []

        breaks = self._break_duration_s()
        stops: list[Any] = []
        for index, item in enumerate(suggestions or []):
            if not isinstance(item, dict):
                continue
            # ``suggest_breaks`` publishes ``at_s``/``where``/``nearby_exits``.
            # Reading any other key here silently yields 0.0 for every break,
            # which collapses them all onto the origin: correct dwell totals,
            # nonsense positions.  Keep these in step with routing.py.
            at_s = float(item.get("at_s") or 0.0)
            # A break outside this day's window would be counted against a day
            # it does not belong to.
            if at_s < start_s or at_s >= end_s:
                continue
            nearby = item.get("nearby_exits") or []
            refs, urls = [], []
            for entry in nearby:
                if not isinstance(entry, dict):
                    continue
                raw = entry.get("exit")
                # ``step.exits`` is a structured value, not a string; render
                # it so the reference reads as something checkable.
                text = (raw if isinstance(raw, str)
                        else ", ".join(str(x) for x in (raw or [])))
                text = text.strip().strip("[]").strip()
                if text:
                    refs.append(text)
                url = entry.get("url") or entry.get("exit_url")
                if isinstance(url, str) and url:
                    urls.append(url)
            exit_ref = "; ".join(refs[:3])
            point = item.get("point") or {}
            lat = point.get("lat") if isinstance(point, dict) else None
            lon = point.get("lon") if isinstance(point, dict) else None
            where = str(item.get("where") or "").strip()
            label = (f"Break at {format_hours(at_s)}"
                     + (f" — {where}" if where else ""))
            stops.append(PlanStop(
                stop_id=f"break-{start_s:.0f}-{index}",
                kind=StopKind.REST,
                offset_s=at_s,
                label=label,
                lat=lat if isinstance(lat, (int, float)) else None,
                lon=lon if isinstance(lon, (int, float)) else None,
                exit_ref=exit_ref,
                exit_url=urls[0] if urls else "",
                dwell_s=breaks,
                # ``derived``: computed from the route, not chosen by the user.
                # The narrative layer may not relabel this as anything else.
                source="derived",
            ))
        return stops

    def _lattice_stops_for_leg(
        self,
        route: Any,
        day: Any,
        start_s: float,
        end_s: float,
        *,
        trip_plan: Any | None = None,
    ) -> list[Any] | None:
        """Clock-anchored meal and break stops for one day, or ``None``.

        ⚠️ Added 2026-10-04.  The previous approach placed breaks on a pure
        interval lattice from the routing service and **never placed a meal**:
        a six-hour drive from 08:00 got breaks at 10:30 and 13:00 and no lunch,
        on the day most in need of one.

        The user's correction, and it is a correction of *ordering*, not just
        of numbers::

            You need to find a venue and then plan the stops — a venue might be
            at 12:10 or 12:30 and that may change your other morning (and
            afternoon) break times. If you have to have a 1:00 lunch, then you
            may only need 1 rest before dinner. If you have a 12:00 lunch I may
            need 2.

        So the meal is resolved against the exit corpus **first**, and only then
        are the surrounding gaps measured and filled.  Returns ``None`` — not an
        empty list — when the day produced nothing, so the caller can fall back
        to the interval lattice rather than shipping a day with no stops at all.

        Wired into plan construction before arrival times are derived.
        """
        from src.llm import stop_lattice
        from src.llm.trip_plan import PlanStop, StopKind

        drive_s = float(end_s) - float(start_s)
        if drive_s <= 0:
            return None

        depart_s = self._day_depart_seconds(day)

        # Meals planned earlier in *this* lattice pass are not on the
        # positioned plan yet — the day's stops are appended as a batch once
        # every meal is resolved. The ledger threads them through so lunch
        # can see what breakfast picked, without which the repeat penalty
        # would only ever fire across day boundaries.
        from src.llm.place_ranking import normalise_name

        used_this_day: list[str] = []

        def _find_venue(request: Any) -> "dict[str, Any] | None":
            found = self._find_venue_for_meal(
                request,
                trip_plan=trip_plan,
                route_start_s=start_s,
                used_venues=used_this_day,
            )
            if found:
                key = normalise_name(found.get("name", ""))
                if key:
                    used_this_day.append(key)
            return found

        proposals = stop_lattice.plan_day(
            depart_s=depart_s,
            drive_s=drive_s,
            interval_s=self._break_interval_s(),
            break_dwell_s=self._break_duration_s(),
            meal_dwell=self._meal_dwell_seconds(),
            find_venue=_find_venue,
        )
        if not proposals:
            return None

        stops: list[Any] = []
        for index, proposal in enumerate(proposals):
            # The offset is route-absolute; proposals are relative to departure.
            at_s = float(start_s) + proposal.offset_s
            if at_s < start_s or at_s >= end_s:
                continue
            kind = StopKind.MEAL if proposal.kind == "meal" else StopKind.REST
            if proposal.kind == "meal":
                label = f"{proposal.meal.capitalize()} at {proposal.clock}"
            else:
                label = f"Break at {proposal.clock}"
            if proposal.name:
                where = proposal.name
                if proposal.exit_ref:
                    where += f" — exit {proposal.exit_ref}"
                # Plan §5 render (step 6): surface the detour when costed —
                # sub-minute figures are noise and stay hidden.
                detour_s = getattr(proposal, "detour_s", None)
                if detour_s is not None and int(detour_s) >= 60:
                    where += f" ({int(detour_s) // 60} min off highway)"
                label += f" — {where}"
            stops.append(PlanStop(
                stop_id=f"{proposal.kind}-{start_s:.0f}-{index}",
                kind=kind,
                offset_s=at_s,
                label=label,
                exit_ref=proposal.exit_ref,
                exit_url=proposal.exit_url,
                dwell_s=int(proposal.dwell_s),
                meal=proposal.meal,
                # Plan §5: the dormant field goes live — None stays "not
                # costed", a number is real seconds (reachability or ladder).
                detour_s=proposal.detour_s,
                # ``derived``: computed from the route and the corpus, never
                # chosen by the traveller.
                source="derived",
            ))
        return stops or None

    def _day_depart_seconds(self, day: Any) -> float:
        """Seconds past midnight at which *day* starts.

        A day after the first departs when the traveller chooses to leave, not
        at a wall-clock time, so this returns the plan's own start time when
        there is one and otherwise 08:00 — the figure every existing plan is
        measured against, and the one a traveller leaving for a long drive
        actually uses.
        """
        raw = getattr(day, "depart_at", None)
        if isinstance(raw, str) and raw.strip():
            from src.llm.day_window import parse_hhmm

            parsed = parse_hhmm(raw.strip().rsplit("T", 1)[-1])
            if parsed is not None:
                return float(parsed.hour * 3600 + parsed.minute * 60)
        return float(self._config_day_depart_hour()) * 3600.0

    def _config_day_depart_hour(self) -> float:
        """The configured morning departure, in hours, defaulting to 08:00."""
        for holder, attr in (
            (getattr(self._config, "routing", None), "default_depart_hour"),
            (getattr(self._config, "depart_hour", None), None),
        ):
            value = None
            if holder is not None and attr:
                value = getattr(holder, attr, None)
            elif attr is None and holder is not None:
                value = holder
            try:
                if value is not None:
                    return float(value)
            except (TypeError, ValueError):
                continue
        return 8.0

    def _break_interval_s(self) -> float:
        """Preferred gap between plain breaks, in seconds.

        Read from ``routing.break_every_hours`` so the planner and the router
        cannot disagree about how often a driver should stop.
        """
        routing_cfg = getattr(self._config, "routing", None)
        hours = getattr(routing_cfg, "break_every_hours", None)
        try:
            value = float(hours)
        except (TypeError, ValueError):
            value = 2.5
        return max(0.0, value) * 3600.0

    def _meal_dwell_seconds(self) -> dict[str, int]:
        """``{"lunch": seconds, "dinner": seconds}`` from the meal config.

        ⚠️ Uses the *sit-down* durations.  A fast-food lunch is a legitimate
        choice and this module has no way to know which the traveller wants
        before offering them somewhere; the sit-down figure is the one that
        keeps the day's arithmetic honest, and ``min_slack_hours`` absorbs the
        optimism.
        """
        meals = getattr(self._config, "meals", None)
        out: dict[str, int] = {}
        for name, attr in (("lunch", "lunch_sitdown_min"),
                           ("dinner", "dinner_sitdown_min"),
                           ("breakfast", "breakfast_sitdown_min")):
            minutes = getattr(meals, attr, None)
            try:
                out[name] = int(max(0.0, float(minutes)) * 60)
            except (TypeError, ValueError):
                continue
        return out

    def _break_duration_s(self) -> int:
        """Configured break dwell, in seconds."""
        minutes = getattr(self._config, "break_duration_min", None)
        try:
            value = float(minutes)
        except (TypeError, ValueError):
            value = 15.0
        return int(max(0.0, value) * 60)

    @staticmethod
    def _stop_to_dict(stop: Any) -> dict[str, Any]:
        """A :class:`PlanStop` in the stop-dict shape the summary consumes.

        Carries ``offset_s`` and ``source`` so a downstream reader — the
        narrative LLM, or a human — can tell a computed break from something
        that was merely suggested, and can re-derive the day's timing from the
        dwell rather than taking ``arrive_at`` on trust.
        """
        from src.llm.trip_plan import StopKind

        dwell_min = int(round(float(getattr(stop, "dwell_s", 0) or 0) / 60.0))
        lat = getattr(stop, "lat", None)
        lon = getattr(stop, "lon", None)
        kind = getattr(stop, "kind", None)
        return {
            "type": getattr(kind, "value", "rest"),
            "name": getattr(stop, "label", "") or "Stop",
            "location": (
                f"{lat:.4f},{lon:.4f}"
                if isinstance(lat, (int, float)) and isinstance(lon, (int, float))
                else ""
            ),
            "duration": f"{dwell_min} min",
            "duration_min": dwell_min,
            "notes": getattr(stop, "label", "") or "",
            "offset_s": round(float(getattr(stop, "offset_s", 0.0) or 0.0), 1),
            "source": getattr(stop, "source", "") or "",
        }

    @staticmethod
    def _reconcile_with_narrative(
        computed: dict[str, Any], narrative: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge an LLM narrative's judgement into a computed plan.

        The LLM contributes hotels, meals, and attractions — things that are
        taste, not arithmetic.  It contributes **nothing** to distance or time,
        and this method enforces that: the computed figures are written *after*
        the merge, so a model that hallucinates "4 hours, 380 miles" cannot
        overwrite a measured "5h 12m, 412 miles".

        Without this the wiring would be decorative — the numbers would still
        be the model's, just formatted more confidently.

        ⚠️ A narrative stop is **discarded, not merged**. The day *and* the
        list of suggested places are code-owned: a place the model names never
        enters ``stops``, never enters ``suggested_places``, and never shifts a
        time. Only ``_rank_places_near_day`` — whose every candidate comes from
        ``data/interstates.db`` — may add a suggestion.

        This reverses a deliberate decision. The earlier version quarantined the
        model's stops into ``suggested_places`` on the reasoning that "the
        advice is not thrown away, it is quarantined, not lost — the one thing
        a small local model can offer is a suggestion". That was correct about
        the *schedule* and said nothing about the *truth*, and it cost a
        fabricated Yosemite itinerary on a Baltimore→Washington drive. See the
        comment below for the full account.
        """
        merged = dict(narrative or {})
        # Ground truth wins on anything measurable.
        for key in (
            "total_distance_miles",
            "total_driving_hours",
            "total_driving_time",
            "days",
            "source",
            "destination_is_lodging",
            "has_overnight",
            "via_points",
        ):
            if key in computed:
                merged[key] = computed[key]

        # ── Lodging is not a matter of taste ────────────────────────────────
        # A hotel was invented for a short drive whose destination *was* a
        # hotel.  The user is already going to a bed; offering a different one
        # is answering a question nobody asked.
        #
        # So the single sufficient fact is ``destination_is_lodging``, which
        # CODE holds before the narrative is generated.
        #
        # ⚠️ ``has_overnight`` is deliberately NOT part of this test, even
        # though "the drive fits in one day" looks like the same argument.
        # It isn't: this plan covers the *driving legs*, not the visit.  A
        # 2h28m drive to Philadelphia is one day of driving and can easily be
        # the first leg of a week-long trip.  Reading a night away out of the
        # leg count suppressed the hotel for exactly the trips that need one,
        # which is the same class of mistake as inventing it for the others.
        if merged.get("destination_is_lodging"):
            dropped = merged.pop("hotel_suggestions", None) or []
            if dropped:
                logger.info(
                    "Dropped %d LLM hotel suggestion(s): destination_is_lodging",
                    len(dropped),
                )
            merged["hotel_suggestions"] = []

        # Keep the LLM's stop *narrative* strictly out of the schedule.
        #
        # ⚠️ This used to append the model's stops to ``day["stops"]``, which
        # is precisely how a Baltimore→Washington drive came back claiming a
        # 3-hour National Mall stop: the clock (``arrive_at``) is derived from
        # the stops code planned, so any stop grafted on afterwards is a stop
        # the timeline does not contain. The row then contradicted itself —
        # "arrive 09:00" beside "National Mall, 3 hours" — and no amount of
        # relabelling fixed it, because the number was already wrong.
        #
        # The schedule is therefore **code-owned, end to end**, and so is the
        # list of places.
        #
        # ⚠️ This used to *quarantine* the model's stops into
        # ``suggested_places`` — kept as "advice", never scheduled. That was
        # right about the clock and completely silent about the truth:
        # quarantine means "this may not be scheduled", not "this is real".
        #
        # Live testing on 2026-10-04 showed the cost. A Baltimore→Washington
        # drive (39.5 mi, 1h 1m, no stops) recorded *Yosemite Valley* and
        # *Mariposa* — California, ~2,700 miles away — as suggestions, and
        # ``_record_trip_page`` wrote them to the wiki, where they become
        # retrieval context for the next trip. The advisory prompt had already
        # said *"Do NOT invent a place… an empty list is a better answer than
        # a wrong name"*, and the model ignored it: it is a small local model
        # with no knowledge of the area and it was told to have an answer
        # anyway.
        #
        # Nothing here ever checked the name was *near the route*, and the one
        # component that would have — ``_rank_places_near_day``, whose every
        # candidate comes from ``data/interstates.db`` — returns early when
        # ``len(days) < 2``. So on every single-day drive the ungrounded
        # narrative was the only source of suggestions.
        #
        # So narrative places are dropped, not quarantined. **Only the exit
        # corpus may suggest a place.** A validated name the corpus can
        # corroborate is worth far more than a confident invention, and the
        # ranking step is what makes the traveller's "not Cici's" reachable.
        computed_days = computed.get("days") or []
        narrative_days = (narrative or {}).get("days") or []
        dropped_places = 0
        dropped_stops = 0
        if computed_days and isinstance(narrative_days, list):
            for index, day in enumerate(computed_days):
                if index >= len(narrative_days):
                    break
                extra = narrative_days[index]
                if not isinstance(extra, dict):
                    continue
                narrative_places = extra.get("suggested_places")
                narrative_stops = extra.get("stops")
                if isinstance(narrative_places, list):
                    dropped_places += len(narrative_places)
                if isinstance(narrative_stops, list):
                    dropped_stops += len(narrative_stops)
                # Belt and braces: never *add* narrative advice, and never let
                # it stand where ``_rank_places_near_day`` will write later.
                if narrative_places or narrative_stops:
                    existing = day.get("suggested_places")
                    if isinstance(existing, list):
                        # Anything already present came from the corpus.
                        day["suggested_places"] = [
                            p for p in existing
                            if isinstance(p, dict) and p.get("source") == "ranked"
                        ]
        if dropped_places or dropped_stops:
            logger.info(
                "Dropped %d LLM-invented place(s) and %d stop(s): only the "
                "exit corpus may suggest a place",
                dropped_places, dropped_stops,
            )
        return merged

    def _active_plan_context(self) -> dict[str, Any]:
        """The active plan's own facts, for resolving a follow-up.

        ``execute_from_query`` sends **one message** to the extractor. A
        follow-up like *"can we change that to max 6.5 hours per day"* names
        neither endpoint nor date, so the extractor had nothing to carry
        forward and filled the blanks from the schema defaults.

        Observed live 2026-10-04::

            extracted params: {'action': 'plan', 'origin': 'Baltimore MD',
                               'destination': 'Raleigh NC',
                               'travel_date': '2026-10-15',
                               'max_drive_hours_per_day': 6}      <- the default

        The 6.5 never became a parameter, the planner dutifully re-cut the
        route at **6**, and the user got a confident answer to the question
        they did not ask. Worse than useless: the wrong number looked right.

        So the fix is to hand the extractor the plan it is talking *about*.
        Everything here comes from the stored plan, never from the message.
        """
        plan = self._current_plan
        if not plan:
            self._restore_current_plan()
            plan = self._current_plan
        if not plan:
            return {}
        days = plan.get("days") or []
        origin = str(plan.get("origin") or plan.get("route_origin") or "")
        destination = str(
            plan.get("destination") or plan.get("route_destination") or ""
        )
        # ⚠️ Fall back to the ``TripPlan`` for the endpoints.  Observed live
        # 2026-10-04: after a *fresh* plan, ``_current_plan`` is the planner's
        # own dict and carries no ``origin``/``destination`` (nor
        # ``route_origin``/``route_destination``) keys at all — only the
        # ``TripPlan`` built alongside it knows the endpoints.  The context then
        # came back with dates and a cap but no origin/destination, the replan
        # was called without them, and ``_plan_trip`` returned "Both origin and
        # destination are required." with ``success: False``.  Upstream that
        # surfaced only as "no verbatim reply", so the follow-up silently fell
        # back to the generic classifier path — the exact symptom this whole
        # mechanism was built to remove.
        #
        # Read *both* sources rather than picking one: a restored plan and a
        # freshly-built one disagree about where the endpoints live, and the
        # two code paths (restore vs. plan) are independent.
        if not (origin and destination):
            trip_plan = self._current_trip_plan
            origin = origin or str(getattr(trip_plan, "route_origin", "") or "")
            destination = destination or str(
                getattr(trip_plan, "route_destination", "") or ""
            )
        context: dict[str, Any] = {"origin": origin, "destination": destination}
        # Endpoints are the one thing a replan cannot do without.  Returning a
        # partial context would produce a confident plan for the wrong trip, so
        # an incomplete one is treated as no context at all and the caller
        # falls back to the base extractor.
        if not (context["origin"] and context["destination"]):
            logger.info(
                "%s: active plan has no endpoints (origin=%r destination=%r); "
                "treating follow-up context as unavailable",
                self.name, context["origin"], context["destination"],
            )
            return {}
        if days:
            first = str(days[0].get("date") or "")
            if first:
                context["travel_date"] = first
            last = str(days[-1].get("date") or "")
            if last and last != first:
                context["return_date"] = last
        # The cap that actually produced this plan, so a follow-up that does
        # not mention one keeps the existing limit instead of the default.
        cap = self._current_daily_cap_hours()
        if cap:
            context["max_drive_hours_per_day"] = cap
        # And the departure the traveller chose, so a re-cut does not silently
        # fall back to the configured earliest-on-road and undo "leave at
        # 9:30". Read from the day that owns it, never from the message.
        first = list(getattr(self._current_trip_plan, "days", None) or [])[:1]
        chosen_start = str(getattr(first[0], "start_at", "") or "") if first else ""
        if chosen_start:
            context["start_at"] = chosen_start
        via_points = plan.get("via_points") or getattr(
            self._current_trip_plan, "model_extra", {}
        ).get("via_points", [])
        if via_points:
            context["via_points"] = list(via_points)
        return {k: v for k, v in context.items() if v}

    def _current_daily_cap_hours(self) -> float | None:
        """The driving cap the active plan was built with, if recoverable.

        Recovered from the plan rather than remembered separately: the longest
        day is the cap unless there is only one day, in which case the total is
        all we know and reporting it would overstate the limit. ``None`` means
        "unknown" — the caller must then leave the value alone rather than
        substitute a default and quietly change the trip.
        """
        plan = self._current_plan or {}
        days = plan.get("days") or []
        if not days:
            return None
        values = []
        for day in days:
            try:
                hours = float(day.get("driving_hours"))
            except (TypeError, ValueError):
                continue
            if hours > 0:
                values.append(hours)
        if not values:
            return None
        if len(days) == 1:
            return None  # a single day fits under any cap; not evidence of one
        return max(values)

    def execute_from_query(
        self, query: str, context: list[dict] | None = None
    ) -> dict[str, Any]:
        """Execute, resolving a follow-up against the active plan.

        Overrides the base implementation, which sees only the current message
        and therefore cannot expand "that". Three changes:

        1. The active plan's facts are shown to the extractor, so a message
           that names neither endpoint can still be understood as *about* it.
        2. A parameter the message does not mention is filled from that plan,
           never from the schema default — so an unmentioned cap keeps the cap
           the trip was built with.
        3. If nothing in the message maps to a change, **ask** rather than
           replanning. A confident re-plan of an unchanged trip is the failure
           this whole path exists to prevent.
        """
        # The calendar question is outstanding, so this message is its answer
        # and not a new request. Checked first — ahead of the veto, the view
        # check and the change detector — because all three would misread a
        # one-word reply: "no" is neither a view nor a change, and it names
        # nothing the extractor could act on.
        if self._is_pending_calendar_answer(query):
            return self._choose_calendar(choice=query)
        # Second, for the same reason: a graduation "no" likewise carries no
        # trip vocabulary. Only one of the two can ever be pending, so the
        # order between them is immaterial — both just run before anything
        # that reads the message as a trip instruction.
        if self._is_pending_graduation_answer(query):
            return self._choose_graduation(choice=query)
        # Ahead of everything that reads the message as a trip instruction: a
        # bare "load it" names no change the extractor could act on. See
        # ``_is_pending_prior_plan_answer`` for why the order is immaterial.
        if self._is_pending_prior_plan_answer(query):
            return self._choose_prior_plan(choice=query)
        pending_move = self._continue_pending_stop_move(query)
        if pending_move is not None:
            return pending_move

        active = self._active_plan_context()
        if not active:
            return super().execute_from_query(query, context=context)

        # ── The veto ─────────────────────────────────────────────────────
        # ⚠️ ``owns_message`` is the cheap pre-check; this is the authoritative
        # one.  It runs *after* the plugin has actually seen the message, so a
        # classifier that still sees a trip in the history cannot force a
        # recipe question through here.
        #
        # ⚠️ But it must **only** fire for a message that is plainly about
        # something else.  An earlier draft vetoed every message
        # ``owns_message`` declined, which meant *"what is the weather like"*
        # — a user whose trip is open, asking something unrelated but not
        # clearly so — got "That does not look like a road-trip question"
        # instead of the far more useful "I could not tell what to change".
        # Declining is not the same as being clearly elsewhere, so the two are
        # separated: a clear off-domain message is vetoed, and anything else
        # falls through to the ask below.
        if self._is_clearly_off_topic(query):
            logger.info(
                "road_trip_planner vetoed %r — plainly another domain", query[:60])
            return {
                "success": False,
                "not_mine": True,
                "output": "That does not look like a road-trip question.",
                "data": None,
            }

        # ── View, don't change ──────────────────────────────────────────
        # ⚠️ Added 2026-10-04.  "can I see details" names no edit at all, so it
        # fell through to the ask below and the user was told "I could not tell
        # what to change" — for a request the plugin can satisfy from the plan
        # it already holds.
        #
        # ⚠️ This check must sit **before** the ``_mentions_a_change`` branch,
        # not inside its negative.  It was originally nested there, which meant
        # any message the broad change cues matched never reached it: *"more
        # details"* matches the ``"more "`` cue, so the view branch was dead
        # code for exactly the phrasing that needed it most.
        #
        # Placed after the veto so an unrelated message is still re-dispatched
        # rather than answered with a table.
        if self._wants_detail(query):
            return self._view_render(query)

        extracted = self._parse_schedule_edit(query)
        pending_amount_date = extracted.pop("_needs_drive_increase_amount", None)
        if pending_amount_date:
            self._pending_drive_increase = {"day_date": pending_amount_date}
            return {
                "success": False,
                "output": (
                    f"How much longer should you drive on {pending_amount_date}? "
                    "Give an amount in hours or minutes."
                ),
                "data": self._current_plan,
            }
        if self._pending_drive_increase and not extracted:
            if re.search(r"\b(?:cancel|never mind|nevermind|stop)\b", query, re.I):
                self._pending_drive_increase = None
                return {
                    "success": True,
                    "output": "Okay, I left the driving schedule unchanged.",
                    "data": self._current_plan,
                }
            return {
                "success": False,
                "output": "Please give the added driving time in hours or minutes, or say 'never mind'.",
                "data": self._current_plan,
            }
        if (
            self._pending_drive_increase
            and extracted.get("action") != "increase_day_driving"
        ):
            self._pending_drive_increase = None
        if not extracted and not (
            self._mentions_a_change(query) or self._starts_a_trip(query)
        ):
            return {
                "success": False,
                "output": (
                    "I can change the current trip, but I could not tell what "
                    "to change.\n\n"
                    f"The active plan is **{active.get('origin')} → "
                    f"{active.get('destination')}** on "
                    f"{active.get('travel_date')}"
                    + (f", capped at {active['max_drive_hours_per_day']:g} hours "
                       "of driving per day." if active.get("max_drive_hours_per_day")
                       else ".")
                    + "\n\nFor example: *\"make it 6.5 hours a day\"*, "
                    "\"add a stop at the top of the pass\", or "
                    "\"make it 3 days\"."
                ),
                "data": None,
            }

        if not extracted:
            try:
                extracted = self._extract_from_query(query)
            except Exception as exc:  # noqa: BLE001 — the plan still stands
                # ⚠️ An extractor that raises must not take the trip down with it.
                logger.warning("%s: follow-up extraction failed: %s", self.name, exc)
                extracted = {}
            if (
                not extracted
                and self._starts_a_trip(query)
                and not self._mentions_a_change(query)
            ):
                # Asked to *start* a trip and extraction found no route to
                # build it from. Falling through would re-cut the trip already
                # on screen with values the traveller never gave — a confident
                # answer to a question they did not ask, which is the exact
                # failure the guard above exists to prevent.
                return {
                    "success": False,
                    "output": (
                        "I could not tell where that trip should start and "
                        "end. Give me both — for example *\"plan a trip from "
                        "Scranton to Philadelphia\"*."
                    ),
                    "data": None,
                }

        merged = dict(active)
        merged.update(extracted)
        # A departure stated in the traveller's own words wins over whatever
        # the extractor made of it. The model is asked for parameters, not for
        # clock arithmetic, and "9:30 instead of 8:00" arriving as nothing
        # would silently re-cut the plan at the old time.
        stated = stated_start_at(query)
        if stated:
            merged["start_at"] = stated
        # A follow-up is about changing the trip, so the default action is a
        # replan. A message that clearly names a different action ("add a stop
        # at…", "remove the…") is honoured instead.
        action = str(extracted.get("action") or "").strip()
        merged["action"] = action if action in _FOLLOWUP_ACTIONS else "plan"
        # Is this message *starting* a trip rather than editing the one on
        # screen? Two signals, because either alone is fooled:
        #
        # * endpoints re-stated in the message → a route was named, so a
        #   saved plan for it is worth offering. The extractor is told to
        #   omit anything the message does not mention, so these arrive only
        #   when the traveller actually typed them.
        # * no change cue at all → a message that is not an edit keeps the
        #   offer open even when the extractor adds no endpoints of its own.
        #
        # "make it 3 days" has neither, and must not be interrupted with a
        # question about a plan the traveller is already editing.
        merged["_allow_prior_offer"] = bool(
            extracted.get("origin") or extracted.get("destination")
        ) or not self._mentions_a_change(query)
        # ── Diagnostic ────────────────────────────────────────────────────
        # ⚠️ Added 2026-10-04.  A live failure produced only "no verbatim reply"
        # upstream, with no way to tell a bad merge from a failed execute.  Note
        # the cap arrives as a *string* from the extractor (the model emits
        # ``"6.5"``, not ``6.5``), which is logged with its type so that is
        # visible rather than inferred.
        logger.info(
            "%s: follow-up merge — active=%s extracted=%s merged_cap=%r (%s) action=%s",
            self.name, active, extracted,
            merged.get("max_drive_hours_per_day"),
            type(merged.get("max_drive_hours_per_day")).__name__,
            merged.get("action"),
        )
        return self.execute(**merged)

    def _parse_schedule_edit(self, query: str) -> dict[str, Any]:
        """Parse date/ordinal schedule edits whose values code can verify."""
        plan = self._current_trip_plan or self._restore_current_plan()
        if plan is None:
            return {}

        text = str(query or "").strip()
        lowered = text.casefold()
        day_date = self._schedule_day_date(text, plan)
        if day_date and re.search(
            r"\b(?:longer|farther|further|more|increase|extend|another|extra)\b",
            lowered,
        ):
            hours_more = self._parse_drive_increase_hours(lowered)
            if hours_more is not None:
                return {
                    "action": "increase_day_driving",
                    "day_date": day_date,
                    "hours_more": hours_more,
                }
            return {"_needs_drive_increase_amount": day_date}

        if self._pending_drive_increase:
            hours_more = self._parse_drive_increase_hours(lowered)
            if hours_more is not None:
                return {
                    "action": "increase_day_driving",
                    "day_date": self._pending_drive_increase["day_date"],
                    "hours_more": hours_more,
                }

        if day_date and re.search(r"\b(?:less|reduce|shorter|cut)\b", lowered):
            amount = re.search(
                r"\b(?P<hours>\d+(?:\.\d+)?)\s*(?:driving\s*)?"
                r"(?:hours?|hrs?)\b",
                lowered,
            )
            if amount:
                return {
                    "action": "reduce_day_driving",
                    "day_date": day_date,
                    "hours_less": float(amount.group("hours")),
                }

        stop_move = self._parse_stop_move_query(text, plan, day_date)
        if stop_move is not None:
            return stop_move

        night_match = re.search(
            r"\b(?P<night>first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)"
            r"[\s-]+(?:overnight|night)\b",
            lowered,
        )
        has_move_cue = re.search(
            r"\b(?:move|change|shift|stop|stay)\b", lowered
        )
        has_overnight_cue = re.search(r"\b(?:night|overnight)\b", lowered)
        location_match = re.search(
            r"\b(?:to|in|at|near|around)\s+(?P<location>[^.!?;]+)",
            text,
            re.IGNORECASE,
        )
        if has_move_cue and has_overnight_cue and location_match:
            location = re.sub(
                r"\s+(?:for|on)\s+(?:the\s+)?"
                r"(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)"
                r"[\s-]+(?:overnight|night)\b.*$",
                "",
                location_match.group("location"),
                flags=re.IGNORECASE,
            ).strip(" ,")
            if location:
                edit: dict[str, Any] = {
                    "action": "move_overnight",
                    "location": location,
                }
                if night_match:
                    ordinal = night_match.group("night")
                    edit["night_number"] = self._ordinal_number(ordinal)
                elif day_date:
                    edit["day_date"] = day_date
                else:
                    return {}
                return edit
        return {}

    def _parse_stop_move_query(
        self, text: str, plan: Any, day_date: str | None,
    ) -> dict[str, Any] | None:
        lowered = text.casefold()
        meal_match = re.search(r"\b(breakfast|lunch|dinner|snack)\b", lowered)
        has_break = bool(re.search(r"\b(?:break|rest stop|rest break)\b", lowered))
        has_push = bool(re.search(r"\bpush\s+on\b", lowered))
        named_route_place = re.search(
            r"\bthere(?:'s| is)\s+(?:a|an|the)?\s*"
            r"(?P<place>[a-z][a-z0-9'&. -]*?)\s+"
            r"\d+(?:\.\d+)?\s+miles?\s+down\b",
            lowered,
        )
        avoid_place = re.search(
            r"\b(?:don't|dont|do not)\s+want\s+to\s+stop\s+in\s+"
            r"(?P<place>[^,.;]+)",
            text,
            re.IGNORECASE,
        )
        if not (meal_match or has_break or has_push or named_route_place or avoid_place):
            return None
        if not re.search(r"\b(?:move|shift|push|stop|don't|dont|do not)\b", lowered):
            return None

        kind = "meal" if meal_match else "rest"
        direction = ""
        if re.search(r"\b(?:earlier|sooner|forward less|back)\b", lowered):
            direction = "earlier"
        elif re.search(r"\b(?:later|push\s+on|further|farther)\b", lowered):
            direction = "later"
        amount_hours = self._parse_drive_increase_hours(lowered)
        shift_minutes = None
        if amount_hours is not None:
            shift_minutes = amount_hours * 60.0
            if direction == "earlier":
                shift_minutes = -shift_minutes

        day_match = re.search(
            r"\bday\s+(first|second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th)?)\b",
            lowered,
        )
        day_number = self._ordinal_number(day_match.group(1)) if day_match else None
        stop_match = re.search(
            r"\b(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)\s+(?:rest\s+)?break\b"
            r"|\bbreak\s+(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)\b",
            lowered,
        )
        ordinal = None
        if stop_match:
            token = stop_match.group(1) or stop_match.group(2)
            ordinal = self._ordinal_number(token)

        location = ""
        if named_route_place:
            location = named_route_place.group("place").strip(" .,!?;")
            direction = direction or "later"
        elif not avoid_place:
            to_place = re.search(r"\b(?:to|at)\s+(?:the\s+)?([A-Z][^,.!?;]*)", text)
            if to_place:
                location = re.split(
                    r"\s+(?:near\b|at\s+(?:exit|the\s+exit)\b|"
                    r"\d+(?:\.\d+)?\s+miles?\s+down\b)",
                    to_place.group(1),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" ,")

        edit: dict[str, Any] = {
            "action": "move_stop_time",
            "stop_kind": kind,
            "shift_minutes": shift_minutes,
            "direction": direction,
        }
        if meal_match:
            edit["meal"] = meal_match.group(1)
        if day_date:
            edit["day_date"] = day_date
        if day_number is not None:
            edit["day"] = day_number
        if ordinal is not None:
            edit["stop_ordinal"] = ordinal
        if location:
            edit["location"] = location
        if avoid_place:
            edit["avoid_location"] = avoid_place.group("place").strip()
        return edit

    def _continue_pending_stop_move(self, query: str) -> dict[str, Any] | None:
        pending = self._pending_stop_move
        if not pending:
            return None
        text = str(query or "").strip()
        if re.search(r"\b(?:cancel|never mind|nevermind|stop)\b", text, re.I):
            self._pending_stop_move = None
            return {"success": True, "output": "Okay, I left the stops unchanged.", "data": self._current_plan}

        plan = self._current_trip_plan
        day_date = self._schedule_day_date(text, plan) if plan else None
        parsed = self._parse_stop_move_query(text, plan, day_date) if plan else None
        lowered = text.casefold()
        venue_candidates = pending.get("venue_candidates") or []
        pending_candidate_ids = pending.get("candidate_ids") or []
        is_venue_answer = any(
            str(item.get("name") or "").casefold() in lowered
            or str(item.get("exit_ref") or "").casefold() in lowered
            for item in venue_candidates
        )
        is_ordinal_answer = bool(re.fullmatch(
            r"(?:the\s+)?(?:first|second|third|fourth|fifth|\d+)(?:\s+(?:one|option|break))?",
            lowered,
        ))
        has_amount_answer = self._parse_drive_increase_hours(lowered) is not None
        has_direction_answer = bool(re.search(
            r"\b(?:earlier|sooner|back|later|push\s+on|further|farther)\b",
            lowered,
        ))
        day_answer = bool(re.fullmatch(
            r"(?:the\s+)?day\s+(?:\d+|one|two|three|four|five|first|second|third|fourth|fifth)",
            lowered,
        ))
        location_answer = bool(
            pending.get("location")
            and not venue_candidates
            and len(text.split()) <= 6
            and not has_amount_answer
        )
        if not (
            parsed or is_venue_answer or is_ordinal_answer or has_amount_answer
            or has_direction_answer or day_answer or location_answer
        ):
            self._pending_stop_move = None
            return None
        merged = {
            key: value for key, value in pending.items()
            if key not in {"candidate_ids", "venue_candidates"}
        }
        if parsed:
            merged.update({key: value for key, value in parsed.items() if value is not None})

        if pending.get("venue_candidates"):
            venue_candidates = pending["venue_candidates"]
            selected = None
            ordinal = re.fullmatch(r"(?:the\s+)?(first|second|third|fourth|fifth|\d+)(?:\s+one)?", lowered)
            if ordinal:
                index = self._ordinal_number(ordinal.group(1)) - 1
                if 0 <= index < len(venue_candidates):
                    selected = venue_candidates[index]
            if selected is None:
                selected = next((
                    item for item in venue_candidates
                    if str(item["name"]).casefold() in lowered
                    or str(item["exit_ref"]).casefold() in lowered
                ), None)
            if selected is None:
                return {"success": False, "needs_input": True,
                        "output": "Please choose one of the listed route stops.", "data": None}
            merged["location"] = selected["name"]
            merged["target_offset_s"] = selected["offset_s"]

        candidate_ids = pending.get("candidate_ids") or []
        if candidate_ids and not merged.get("stop_id"):
            selected_id = None
            ordinal = merged.get("stop_ordinal")
            if ordinal is None:
                choice = re.fullmatch(r"(?:the\s+)?(first|second|third|fourth|fifth|\d+)(?:\s+(?:one|break))?", lowered)
                if choice:
                    ordinal = self._ordinal_number(choice.group(1))
            if ordinal is not None and 0 < int(ordinal) <= len(candidate_ids):
                selected_id = candidate_ids[int(ordinal) - 1]
            if selected_id is None and day_answer and plan:
                day_number_match = re.search(r"\bday\s+(\d+|one|two|three|four|five|first|second|third|fourth|fifth)\b", lowered)
                day_number = self._ordinal_number(day_number_match.group(1)) if day_number_match else 0
                day_candidates = [
                    str(stop.stop_id)
                    for trip_day in plan.days
                    if int(trip_day.day_index) + 1 == day_number
                    for stop in trip_day.stops
                    if str(stop.stop_id) in candidate_ids
                ]
                if len(day_candidates) == 1:
                    selected_id = day_candidates[0]
            if selected_id is None and merged.get("day") is not None and plan:
                day_candidates = [
                    str(stop.stop_id)
                    for day in plan.days
                    if int(day.day_index) + 1 == int(merged["day"])
                    for stop in day.stops
                    if str(stop.stop_id) in candidate_ids
                ]
                if len(day_candidates) == 1:
                    selected_id = day_candidates[0]
            if selected_id is None:
                return {"success": False, "needs_input": True,
                        "output": "Please identify one of the listed stops by day and break number.", "data": None}
            merged["stop_id"] = selected_id

        if merged.get("shift_minutes") is None:
            amount_hours = self._parse_drive_increase_hours(lowered)
            if amount_hours is not None:
                direction = str(merged.get("direction") or "")
                if not direction:
                    if re.search(r"\b(?:earlier|sooner|back)\b", lowered):
                        direction = "earlier"
                    elif re.search(r"\b(?:later|push\s+on|further|farther)\b", lowered):
                        direction = "later"
                if direction:
                    merged["direction"] = direction
                    merged["shift_minutes"] = amount_hours * 60.0 * (-1 if direction == "earlier" else 1)

        if merged.get("shift_minutes") is not None and not merged.get("direction"):
            if re.search(r"\b(?:earlier|sooner|back)\b", lowered):
                merged["direction"] = "earlier"
            elif re.search(r"\b(?:later|push\s+on|further|farther)\b", lowered):
                merged["direction"] = "later"

        if merged.get("shift_minutes") is None and not merged.get("location"):
            self._pending_stop_move = merged | {
                key: value for key, value in pending.items()
                if key in {"candidate_ids", "venue_candidates"}
            }
            direction = str(merged.get("direction") or "")
            question = (
                f"How many minutes {direction} should I move it?"
                if direction else "How far and in which direction should I move it?"
            )
            return {"success": False, "needs_input": True, "output": question, "data": None}

        if merged.get("shift_minutes") is not None and not merged.get("direction") and not merged.get("location"):
            self._pending_stop_move = merged | {
                key: value for key, value in pending.items()
                if key in {"candidate_ids", "venue_candidates"}
            }
            return {
                "success": False,
                "needs_input": True,
                "output": "Should I move it earlier or later?",
                "data": None,
            }

        self._pending_stop_move = None
        merged.pop("action", None)
        return self.execute(action="move_stop_time", **merged)

    def has_pending_stop_move(self) -> bool:
        return self._pending_stop_move is not None

    def has_pending_drive_increase(self) -> bool:
        return self._pending_drive_increase is not None

    @staticmethod
    def _parse_drive_increase_hours(query: str) -> float | None:
        if re.search(r"\bhalf\s+(?:an\s+)?hour\b", query):
            return 0.5
        if re.search(r"\bquarter\s+(?:of\s+an?\s+)?hour\b", query):
            return 0.25
        amount = re.search(
            r"\b(?P<amount>\d+(?:\.\d+)?|a|an|another|extra|one|two|three|four|"
            r"five|six|seven|eight|nine|ten|eleven|twelve)\s*"
            r"(?P<unit>hours?|hrs?|h|minutes?|mins?|m)\b",
            query,
        )
        if not amount:
            return None
        words = {
            "a": 1.0, "an": 1.0, "another": 1.0, "extra": 1.0, "one": 1.0,
            "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
            "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
            "ten": 10.0, "eleven": 11.0, "twelve": 12.0,
        }
        token = amount.group("amount")
        if token in words:
            value = words[token]
        else:
            try:
                value = float(token)
            except ValueError:
                return None
        if value is None:
            return None
        unit = amount.group("unit")
        return value / 60.0 if unit.startswith(("m",)) else value

    def _schedule_day_date(self, query: str, plan: Any) -> str | None:
        day_date = self._date_in_query(query, plan)
        if day_date:
            return day_date
        selector = re.search(
            r"\b(?:(?P<word>first|second|third|fourth|fifth)\s+"
            r"(?:driving\s+)?day|(?P<ordinal>\d+)(?:st|nd|rd|th)\s+"
            r"(?:driving\s+)?day|day\s+(?P<number>\d+|one|two|three|four|"
            r"five|first|second|third|fourth|fifth))\b",
            query,
            re.IGNORECASE,
        )
        if not selector:
            return None
        token = selector.group("word") or selector.group("ordinal") or selector.group("number")
        day_number = self._ordinal_number(token)
        days = list(getattr(plan, "days", None) or [])
        if not 1 <= day_number <= len(days):
            return None
        selected_date = str(getattr(days[day_number - 1], "date", "") or "")[:10]
        return selected_date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", selected_date) else None

    @staticmethod
    def _ordinal_number(value: str) -> int:
        words = {
            "first": 1,
            "second": 2,
            "third": 3,
            "fourth": 4,
            "fifth": 5,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
        }
        if value.casefold() in words:
            return words[value.casefold()]
        match = re.match(r"\d+", value)
        return int(match.group()) if match else 0

    @staticmethod
    def _date_in_query(query: str, plan: Any) -> str | None:
        """Resolve an explicit calendar date against the active plan's days."""
        days = list(getattr(plan, "days", None) or [])
        dates = [str(getattr(day, "date", "") or "")[:10] for day in days]
        dates = [value for value in dates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)]
        iso = re.search(r"\b(?P<date>\d{4}-\d{2}-\d{2})\b", query)
        if iso:
            return iso.group("date") if iso.group("date") in dates else None

        months = {
            "jan": 1, "january": 1, "feb": 2, "february": 2,
            "mar": 3, "march": 3, "apr": 4, "april": 4,
            "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
            "aug": 8, "august": 8, "sep": 9, "sept": 9,
            "september": 9, "oct": 10, "october": 10,
            "nov": 11, "november": 11, "dec": 12, "december": 12,
        }
        match = re.search(
            r"\b(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
            r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
            r"dec(?:ember)?)\.?\s+(?P<day>\d{1,2})"
            r"(?:st|nd|rd|th)?(?:,?\s+(?P<year>\d{4}))?\b",
            query,
            re.IGNORECASE,
        )
        if not match:
            return None
        month = months[match.group("month").casefold()]
        day_number = int(match.group("day"))
        year = match.group("year")
        matches = [
            value for value in dates
            if int(value[5:7]) == month
            and int(value[8:10]) == day_number
            and (not year or value[:4] == year)
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _mentions_a_change(query: str) -> bool:
        """Does the message ask to alter the trip, rather than start one?

        Deliberately broad. The cost of a false positive is a replan with the
        right values; the cost of a false negative is a plan rebuilt from
        defaults while the user's actual instruction is discarded.
        """
        text = (query or "").casefold()
        cues = (
            "change", "instead", "rather than", "make it", "can we", "could we",
            "let's", "lets", "adjust", "update", "switch", "reduce", "increase",
            "shorter", "longer", "fewer", "more ", "limit", "cap",
            "max", "maximum", "per day", "split", "merge", "add ",
            "remove", "drop", "skip", "start over", "replan", "re-plan",
            "leave at", "depart at", "stay in", "overnight in", "one day",
            "two day", "three day", "1 day", "2 day", "3 day",
            # Lodging and schedule edits that have no other cue.  "hotel" is
            # safe here because a pure *view* of the hotels ("where are the
            # hotels") is caught by _wants_detail before this runs — anything
            # that reaches this point and names a hotel is asking for one to
            # be found or recorded, i.e. suggest_stay / choose_stay.
            "hotel", "motel", "lodging", "book", "extend",
            "through",
            "where should we stay", "where do we stay",
        )
        # NOTE: "hmm", "actually" and "wait" are NOT cues. They are the sound of
        # a user thinking and carry no instruction -- matching them replans a
        # trip nobody asked to change, which is the exact failure this path
        # exists to prevent. Listed because it was tried and removed.
        return any(cue in text for cue in cues) or RoadTripPlannerSkill._has_cue(
            text, ("through", "via")
        )

    @staticmethod
    def _starts_a_trip(query: str) -> bool:
        """Does the message ask to *start* a trip rather than edit this one?

        The missing half of :meth:`_mentions_a_change`. With a plan active —
        which is the normal state, because ``_active_plan_context`` restores
        the most recently saved one — the follow-up path assumed every message
        was an edit, so *"plan a trip from Scranton to Philadelphia"* fell into
        *"I could not tell what to change"*.

        It hid behind a substring accident: *"Balti**more to**"* trips the
        ``"more "`` change cue, so routes through Baltimore appeared to work
        and routes through Scranton did not.

        Cues are creation phrasing only, and deliberately exclude *"plan the
        trip"* — "plan the trip again" asks for a re-cut, which is an edit.
        """
        return RoadTripPlannerSkill._has_cue(
            (query or "").casefold(), _NEW_TRIP_CUES
        )

    def _wants_detail(self, query: str) -> bool:
        """Is this a request to *view* the plan in full, not to change it?

        ⚠️ Added 2026-10-04.  The summary reply offers *"Ask for the
        **details**"*, but there was no path that could honour it:
        ``owns_message`` did not know the word, and had it known it,
        ``_mentions_a_change`` would have been False, so the user would have
        been told *"I could not tell what to change"* — for a request whose
        answer is a single table render.

        Ordering matters: :meth:`_mentions_a_change` is deliberately broad and
        matches *"more "* , so *"more details"* trips it.  Hence the explicit
        edit check — a view word plus an edit verb is a change, and only a
        view word on its own is a view.
        """
        text = (query or "").casefold()
        if not self._has_cue(text, self._VIEW_CUES):
            return False
        return not self._has_cue(text, self._EDIT_CUES)

    @staticmethod
    def _has_cue(text: str, cues) -> bool:
        """Is any cue in *cues* present as a **word or phrase** in *text*?

        ⚠️ Added 2026-10-04.  Plain substring matching produced a live
        nonsense result: ``"eat"`` is a substring of ``"weather"``, so
        *"what is the weather like"* was read as a request for restaurants and
        answered with a table.

        Word-boundary matching costs one regex and removes the whole class.
        Multi-word cues still match, because the pattern allows spaces between
        words, so ``"things to do"`` continues to work as a phrase.
        """
        if not text:
            return False
        return any(re.search(rf"\b{re.escape(cue)}\b", text) for cue in cues)

    def _view_category(self, query: str) -> str | None:
        """Which slice of the trip is being asked about, if any.

        ``"hotels"`` and ``"restaurants"`` both count as views but want
        different answers, so :meth:`_wants_detail` cannot be the whole
        decision.  Returns ``None`` for a view with no category word
        ("details"), meaning "show the whole table".

        Multi-word cues are checked before single words, and the order below is
        deliberate: "stops" is the umbrella for every stop on the plan, so it
        must lose to a specific category even when both appear ("show me the
        stops and where to stay").
        """
        text = (query or "").casefold()
        for category, cues in self._VIEW_CATEGORIES:
            if self._has_cue(text, cues):
                return category
        return None

    def _view_render(self, query: str) -> dict[str, Any] | None:
        """Answer a view request, or return ``None`` to fall back.

        Falls back for two honest reasons: the message names no category, or it
        names one this plan has no data for.  The fallback is the full table,
        which is *more* information rather than a different question — so a
        missing category degrades into "here is everything" instead of into
        "I don't know what you mean".
        """
        category = self._view_category(query)
        if category in (None, "stops"):
            return self._get_table()

        rendered = self._render_category(category)
        return rendered if rendered is not None else self._get_table()

    def _render_category(self, category: str) -> dict[str, Any] | None:
        """Answer a category question for the active route, ranking on demand.

        ⚠️ Rewritten 2026-10-04.  The previous version only read places ranked
        at plan time, and plan-time ranking is gated on ``len(days) < 2`` — so
        every category on a one-day plan returned nothing and silently fell
        back to the full table.

        That gate is wrong for food and attractions, and the user's correction
        is the reason::

            A 6 hour drive leaving at 8:00am is 4 hours in at 12:00 — lunch
            time. You'll plan a lunch at 12:00 regardless of whether it's a
            1 day or a 12 day drive.

        Food and attractions anchor to **a point in the day**; only lodging
        anchors to an overnight.  So the search point is computed from the
        drive's own geometry (see :mod:`src.llm.route_places`) and the same
        exit corpus is queried at that offset.

        Already-ranked places still win when present: re-ranking something the
        user has already been shown would be slower and could contradict the
        list they acted on.
        """
        trip_plan = self._current_trip_plan or self._restore_current_plan()
        if trip_plan is None:
            return None

        # Prefer what the plan already carries, so a place the user has seen
        # keeps the wording it was shown with.
        lines = self._category_lines_from_places(trip_plan, category)
        if category == "lodging" and not lines:
            lines = self._overnight_lines(trip_plan)
        if lines:
            return self._category_reply(category, lines, ranked=False)

        ranked = self._rank_category_for_route(category)
        if not ranked:
            return None
        return ranked

    def _rank_category_for_route(self, category: str) -> dict[str, Any] | None:
        """Find and rank *category* at the right point on the active route.

        Returns ``None`` — the caller's cue to fall back to the table — when
        there is no route, no corpus, nothing in this category near the anchor,
        or no honest slack for an attraction.
        """
        from src.llm import route_places

        trip_plan = self._current_trip_plan
        route = getattr(trip_plan, "route", None) if trip_plan else None
        if route is None:
            return None

        try:
            total_drive_s = float(route.total_duration_s or 0.0)
        except (TypeError, ValueError):
            total_drive_s = 0.0
        if total_drive_s <= 0.0:
            return None

        # The end of the last day: for a one-day trip this *is* the
        # destination, which is exactly where lodging should be looked for.
        last_end = self._day_end_offset(
            (trip_plan.days or [None])[-1]) if getattr(trip_plan, "days", None) else 0.0

        offset, at_destination = route_places.anchor_offset_s(
            category, total_drive_s, last_end or total_drive_s)

        if category == "attraction" and not route_places.has_slack_for_attraction(
            total_drive_s, self._current_daily_cap_hours()
        ):
            logger.info(
                "road_trip_planner: no attraction suggestions — the drive "
                "fills the day (%0.1fh against a %s cap)",
                total_drive_s / 3600.0, self._current_daily_cap_hours(),
            )
            return None

        exit_ = self._exit_near(offset, within_s=route_places.ANCHOR_TOLERANCE_S)
        if exit_ is None:
            return None
        # On-request gap-fill (D4): an attraction/rest-area/gas view with an
        # empty OpenI exit fetches pit-stop once (≤3 s, filtered, cached).
        exit_ = self._maybe_enrich_category(exit_, category)

        result = route_places.rank(
            category=category,
            exit_=exit_,
            llm_call=self._llm_call,
            exclude=self._rejected_names(),
            guidance=self._preference_guidance(),
            offset_s=offset,
            at_destination=at_destination,
        )
        if not result.options:
            return None

        lines = []
        for place in result.options:
            name = str(place.get("name") or "").strip()
            if not name:
                continue
            bits = [name]
            if place.get("exit_ref"):
                bits.append(f"exit {place['exit_ref']}")
            if place.get("why"):
                bits.append(str(place["why"]))
            lines.append(" — ".join(bits))

        if not lines:
            return None
        return self._category_reply(category, lines, ranked=True,
                                    at_destination=at_destination)

    def _category_reply(
        self, category: str, lines: list[str], *, ranked: bool,
        at_destination: bool = False,
    ) -> dict[str, Any]:
        """Wrap category *lines* in the standard heading, with an honest note.

        The note matters: these are real places at a real exit, but they are
        *advice*, not part of the schedule. Saying so is what stops a list of
        three restaurants reading as three bookings.
        """
        header = {
            "lodging": "**Places to stay**",
            "food": "**Places to eat**",
            "attraction": "**Worth seeing**",
        }.get(category, "**Places**")
        body = "\n".join(f"- {line}" for line in lines)
        note = (
            "\n\n_Advice, not part of the schedule — these are real places at "
            "exits on your route. Tell me to add one and it goes in the plan._"
        )
        if at_destination:
            note = (
                "\n\n_These are at your destination. A one-day trip does not "
                "need a room unless you are staying over — ask and I will look "
                "for one._"
            ) if category == "lodging" else note
        return {
            "success": True,
            "output": f"{header}\n\n{body}{note}",
            "data": {"category": category, "lines": lines, "ranked": ranked},
        }

    def _category_lines_from_places(
        self, trip_plan: Any, category: str
    ) -> list[str]:
        """``suggested_places`` entries of *category*, as readable lines.

        Reads the ranked corpus output rather than anything the model wrote
        free-hand: these are real places at a real exit, which is the whole
        point of ``apply_ranking`` dropping invented names.

        ⚠️ Read from ``self._current_plan``'s **dicts**, not from
        ``trip_plan.days``.  ``suggested_places`` is a concern of the rendered
        dict and deliberately never reaches :class:`PlanDay` (see
        ``_remove_stop``, which says so explicitly).  An earlier draft walked
        ``trip_plan.days`` with ``getattr(day, "suggested_places", None)``,
        which is *always* ``None`` — so this returned an empty list for every
        category on every plan, and the caller silently fell back to the full
        table.  The bug was invisible precisely because the fallback is a
        reasonable answer.
        """
        out: list[str] = []
        for day in (self._current_plan or {}).get("days") or []:
            if not isinstance(day, dict):
                continue
            for place in day.get("suggested_places") or []:
                if not isinstance(place, dict):
                    continue
                if place.get("category") != category:
                    continue
                name = str(place.get("name") or "").strip()
                if not name:
                    continue
                bits = [name]
                if place.get("exit_ref"):
                    bits.append(f"exit {place['exit_ref']}")
                if place.get("why"):
                    bits.append(str(place["why"]))
                out.append(" — ".join(bits))
        return out

    def _overnight_lines(self, trip_plan: Any) -> list[str]:
        """The plan's own overnight stops, for when no hotel was ranked."""
        from src.llm.trip_plan import StopKind

        out: list[str] = []
        for day in (getattr(trip_plan, "days", None) or []):
            for stop in (getattr(day, "stops", None) or []):
                if getattr(stop, "kind", None) is not StopKind.OVERNIGHT:
                    continue
                label = str(getattr(stop, "label", "") or "").strip()
                if label:
                    out.append(label)
        return out

    def _extract_from_query(self, query: str) -> dict[str, Any]:
        """Extract parameters from the message alone, tolerating failure.

        Returns ``{}`` rather than raising: the caller merges it over the
        active plan, so an empty result means "keep everything as it is and
        apply whatever the caller supplied". The base implementation falls
        back to ``action="list"`` on a parse failure, which would replace a
        trip request with a listing — technically not an error, and completely
        the wrong answer.
        """
        try:
            schema = self.get_tool_schema()
            params = schema.parameters
            # Follow-up extraction offers ONLY the actions a follow-up may
            # request (ACTION_CATALOG with followup_eligible), with the
            # example phrasings attached.  Ineligible actions are filtered
            # out of the prompt rather than offered and then discarded by the
            # clamp — and suggest_stay is in this set, so "find a hotel near
            # Scranton" is no longer clamped back to a full replan.
            followup_catalog = [
                entry for entry in ACTION_CATALOG if entry.followup_eligible
            ]
            # Today's date, or "starting next week" cannot be resolved to an
            # ISO date — and an unresolved date is exactly how a request for
            # next week ends up inheriting the calendar of the trip on screen.
            from src.clock import now as _clock_now

            today = _clock_now().strftime("%Y-%m-%d")
            prompt = (
                f"Today's date is {today}.\n\n"
                f"Extract structured parameters from this user message for the "
                f"\"{self.name}\" skill. The user is continuing a road trip "
                f"planning conversation; the active plan already exists.\n\n"
                f"User message: \"{query}\"\n\n"
                f"Available actions (choose 'action' from these):\n"
                f"{self._format_action_catalog(followup_catalog)}\n\n"
                f"Other parameters:\n"
                + "\n".join(
                    f"  - {k}: {v.get('description', '')}"
                    for k, v in params.get("properties", {}).items()
                    if k != "action"
                )
                + "\n\n"
                "Respond with JSON only. Include 'action' and any parameter "
                "this message states. Omit any parameter it does not mention "
                "rather than guessing a value for it.\n"
            )
            # Tier-1 follow-up extraction on the ANALYSIS profile (plan
            # D-003) — shared helper on SkillPlugin; replaces the hardcoded
            # ChatAgent site.  Best-effort: a miss falls back to the plan.
            parsed = self._extract_params_via_analysis(prompt)
            if parsed:
                logger.info("%s: follow-up params: %s", self.name, parsed)
                return parsed
        except Exception as exc:  # noqa: BLE001 — fall back to the active plan
            logger.info("%s: follow-up extraction failed: %s", self.name, exc)
        return {}

    # -- Plan Generation ---------------------------------------------------

    def _generate_plan_with_llm(
        self,
        origin: str,
        destination: str,
        travel_date: str,
        return_date: str,
        max_hours: float,
        hotel_type: str,
        food_prefs: str,
        preferences: dict | None,
        measured: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Use the LLM to describe a road trip whose facts are already known.

        ⚠️ When *measured* is supplied, the schedule is **given**, not
        requested.  The model is asked to add taste — where to eat, what to
        see, which hotel — and explicitly told not to restate the arithmetic,
        because the previous prompt asked it to *"estimate driving distance and
        time for each day"* and then discarded the estimate.  That wasted a
        model call and invited a confident contradiction that had to be
        overwritten.

        The model runs on the user's own hardware (see the 8–12 GB target in
        ``notes/road_trip_llm_handoff_flow.md``), so its **knowledge of any
        particular hotel or restaurant may be absent or out of date**.  The
        prompt therefore asks for a shortlist *with the reason it was chosen*,
        not a confident assertion that a place exists — the caller verifies
        later, and an unverifiable suggestion must be visible as such rather
        than laundered into the plan as fact.
        """
        prefs_text = ""
        if preferences:
            if preferences.get("avoid_highways"):
                prefs_text += "Avoid highways. "
            if preferences.get("scenic_route"):
                prefs_text += "Prefer scenic routes. "
            if preferences.get("pet_friendly"):
                prefs_text += "Need pet-friendly hotels. "

        # -- The measured schedule, handed over ----------------------------
        facts_block = ""
        if measured:
            days = measured.get("days") or []
            rows = "\n".join(
                f"  Day {d.get('day')}: depart {d.get('depart_at') or '?'}"
                f" → arrive {d.get('arrive_at') or '?'}"
                f"  ({d.get('driving_time') or '?'} driving"
                f", {d.get('distance_miles')} mi)"
                for d in days if isinstance(d, dict)
            )
            lodging = measured.get("destination_is_lodging")
            facts_block = f"""
MEASURED BY THE ROUTING ENGINE — these are facts. Use them verbatim.
  Total distance: {measured.get('total_distance_miles')} miles
  Total driving: {measured.get('total_driving_hours')} hours
{rows}
  Destination is already somewhere to stay: {lodging}

DO NOT re-estimate, re-round or adjust any distance, duration, departure or
arrival time above. Copy them exactly. If they look wrong, still copy them —
they came from a road network, not from memory.
"""
            if lodging:
                facts_block += """
You MUST NOT include any hotel suggestion: the destination is already a hotel
or campground, so the user is going to a bed. Set "hotel_suggestions" to an
empty list.
"""
            else:
                facts_block += """
This drive is only the journey to the destination. It says nothing about how
long the user stays there, so do NOT assume a hotel is unnecessary because the
drive fits in one day. If you do suggest a hotel, name a place that is real
and well known — you are running on a small local model with a limited
knowledge of individual hotels, so a specific name you are unsure of is worse
than naming no hotel at all.
"""
        else:
            facts_block = """
No route has been measured. Give a best-effort plan and be explicit that the
distances are estimates, not measured.
"""

        prompt = f"""
{facts_block}
The schedule above is FINAL and already correct. Do NOT restate it, re-emit
it, or return any of it as JSON — the code owns it and will render it. Do not
echo dates, towns, distances or durations back: a previous version asked for
that and the model spent three 60-second timeouts copying a table it had
already been given.

Do NOT suggest attractions, restaurants or stops. Only the exit corpus is
allowed to name a place, and anything you invent for it is discarded: a
Baltimore-to-Washington drive was recorded as recommending Yosemite Valley,
because a small local model asked for places it has no knowledge of will
confidently supply some. An empty list here is the correct answer.

All you are adding is a hotel, and only if the destination is not already
somewhere to stay.

Return a JSON object with this structure and nothing else:
{{
    "hotel_suggestions": [
        {{"name": "...", "location": "...", "type": "...", "night": 1}}
    ]
}}

Do NOT invent a place. If you are not confident a place exists, name no place
at all — an empty list is a better answer than a wrong name. Return JSON only,
and keep it short.
"""
        try:
            response = self._llm_call(
                prompt,
                system="Suggest places for a road trip. Return JSON only.",
            )
            parsed = self._parse_json(response)
            if not isinstance(parsed, dict):
                return {}
            if measured:
                # The model is an *advisor* now, not an author — and the only
                # thing left it may advise on is lodging. Its schedule numbers
                # are discarded rather than trusted, so a stray
                # "driving_hours" cannot overwrite a measured one, and
                # ``total_*`` is dropped outright because the caller would
                # otherwise read a made-up distance as the trip's.
                #
                # ``days`` is deliberately NOT forwarded. The prompt no longer
                # asks for per-day places and ``_reconcile_with_narrative``
                # drops them anyway; returning them here would only suggest
                # the next caller might want them.
                return {
                    "hotel_suggestions": parsed.get("hotel_suggestions") or [],
                }
            # No measured schedule exists, so there is nothing to be advisor
            # *about*: this response is the only plan there is, and dropping its
            # totals would leave the caller with nothing to show. Degradation
            # path — an imperfect plan beats no plan.
            return parsed
        except Exception as exc:
            logger.warning("LLM plan generation failed: %s", exc)
            return {}

    def _generate_simple_plan(
        self,
        origin: str,
        destination: str,
        travel_date: str,
        max_hours: float,
    ) -> dict[str, Any]:
        """Generate a simple plan without LLM (fallback)."""
        return {
            "total_distance_miles": 0,
            "total_driving_hours": 0,
            "days": [
                {
                    "day": 1,
                    "date": travel_date or "TBD",
                    "start": origin,
                    "end": destination,
                    "driving_hours": 0,
                    "stops": [
                        {
                            "type": "rest",
                            "name": "Rest stop",
                            "location": "Halfway point",
                            "duration": "15 min",
                            "notes": "Stretch and hydrate",
                        }
                    ],
                }
            ],
            "hotel_suggestions": [],
        }

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Best-effort JSON extraction from LLM output."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines[1:] if not l.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return {}

    # -- Internal state ----------------------------------------------------

    _current_plan: dict[str, Any] | None = None
