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
import re
import uuid
from typing import Any, Callable

from src.core.contracts import SkillSchema
from src.core.progress import ProgressStage, current_set
from src.config import RoadTripPlannerConfig
from src.plugins.skills.base import SkillPlugin

logger = logging.getLogger(__name__)


# Abbreviations Nominatim/OSM use in an address, mapped to the full word so
# "Savannah GA" can be compared against "Georgia".
_STATE_ABBREV = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id",
    "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms",
    "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok",
    "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv",
    "wi", "wy", "dc",
}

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


def _wanted_regions(query: str) -> set[str]:
    """Region names/abbreviations present in *query*, lowercased."""
    tokens = set(re.findall(r"[a-z]+", (query or "").lower()))
    regions = {t for t in tokens if t in _STATE_ABBREV}
    # A bare two-letter token is assumed to be a state abbreviation.
    regions |= {t for t in tokens if len(t) == 2}
    return regions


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


_ABBREV_BY_NAME = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar",
    "california": "ca", "colorado": "co", "connecticut": "ct", "delaware": "de",
    "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne",
    "nevada": "nv", "new hampshire": "nh", "new jersey": "nj",
    "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "district of columbia": "dc",
}


def _abbrevs_for(region: str) -> set[str]:
    """Abbreviations for a spelled-out region name, plus the name itself."""
    found = {region}
    # Multi-word names are stored under their first word, so try that too.
    for candidate in (region, region.split()[0] if region else ""):
        if candidate in _ABBREV_BY_NAME:
            found.add(_ABBREV_BY_NAME[candidate])
    return found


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


#: Tokens that are two letters and therefore *look* like a state code, but are
#: street/place suffixes.  Stripping these would turn "123 Main St" into
#: "123 Main" — a different address, silently.
_NOT_A_REGION_ABBREV = {
    "st", "rd", "ave", "av", "blvd", "dr", "ln", "ct", "pl", "sq", "way",
    "hwy", "pkwy", "cir", "ter", "trl", "pk", "expy", "fwy", "n", "s",
    "e", "w", "ne", "nw", "se", "sw",
}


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


def _format_elapsed(driving_hours: Any, stops: list[dict[str, Any]]) -> str:
    """``"1 h 31 m"`` for ``driving_hours`` plus every stop's dwell.

    Recomputed from the stops actually present, so the figure cannot drift out
    of step with the stop list printed beside it.
    """
    try:
        minutes = float(driving_hours or 0.0) * 60.0
    except (TypeError, ValueError):
        minutes = 0.0
    for stop in stops or []:
        if isinstance(stop, dict):
            minutes += _parse_duration_min(stop.get("duration_min")) or \
                _parse_duration_min(stop.get("duration"))
    hours, rest = divmod(int(round(minutes)), 60)
    return f"{hours} h {rest} m" if hours else f"{rest} min"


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

    def __init__(
        self,
        llm_call: Callable[..., str] | None = None,
        config: "RoadTripPlannerConfig | None" = None,
        routing_service: Any = None,
        geocoding_service: Any = None,
        plan_store: Any = None,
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
        # Both halves of the current plan.  ``_current_plan`` is the dict the
        # LLM reconcile path and the existing actions consume; ``_current_trip_plan``
        # is the same trip as a :class:`TripPlan`, which is what ``get_table``
        # renders and what gets persisted.  They are built together in one place
        # so they cannot describe different trips.
        self._current_plan: dict[str, Any] = {}
        self._current_trip_plan: Any = None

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
        """Reload the most recent plan for this trip, e.g. after a restart.

        The skill is a singleton, so ``_current_trip_plan`` is normally already
        set — this only does anything in a *new* process, which is precisely
        the case that used to lose the plan.

        The dict form is rebuilt from the ``TripPlan`` rather than stored
        separately, because two serialisations of one plan are two things that
        can disagree, and the dict is what the actions and the summary read.
        """
        trip_plan = self._current_trip_plan
        if trip_plan is not None:
            return trip_plan
        try:
            store = self._store()
            candidates = store.list_plans(limit=1)
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not read saved trip plans: %s", exc)
            return None
        if not candidates:
            return None
        trip_plan = candidates[0]
        self._current_trip_plan = trip_plan
        self._current_plan = self._plan_dict_from(trip_plan)
        logger.info(
            "Restored trip plan %s (%s) from the store",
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
            "total_distance_miles": round(
                float(getattr(getattr(trip_plan, "route", None),
                              "total_distance_m", 0.0) or 0.0) / 1609.344, 1),
            "total_driving_hours": round(
                sum(float(d.get("driving_hours") or 0.0) for d in days), 2),
            "days": days,
            "hotel_suggestions": [],
        }

    # -- SkillPlugin interface ----------------------------------------------

    def get_tool_schema(self) -> SkillSchema:
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["plan", "add_stop", "remove_stop", "get_plan",
                                 "get_table", "create_todos", "list_plans",
                                 "load_plan", "archive_plan", "revisions"],
                        "description": (
                            "plan: create a full road trip plan. "
                            "add_stop: add a stop to an existing plan. "
                            "remove_stop: drop a stop the user no longer wants "
                            "(e.g. a place that has closed) and remember not "
                            "to suggest it again. "
                            "get_plan: retrieve the current plan. "
                            "get_table: render the plan as a day-by-day table "
                            "with dates, times, and per-day mileage. "
                            "list_plans: list saved plans, newest first. "
                            "load_plan: make a saved plan the current one. "
                            "archive_plan: snapshot a plan as a revision. "
                            "revisions: list a plan's archived revisions. "
                            "create_todos: create booking todos for the plan."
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
                    "travel_date": {
                        "type": "string",
                        "description": "ISO date of travel start",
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
                    "stop_type": {
                        "type": "string",
                        "description": "Stop category, e.g. food, gas, lodging",
                    },
                    "name": {
                        "type": "string",
                        "description": "Stop name, for add_stop / remove_stop",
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

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a road trip planning action."""
        dispatch = {
            "plan": self._plan_trip,
            "add_stop": self._add_stop,
            "remove_stop": self._remove_stop,
            "get_plan": self._get_plan,
            "get_table": self._get_table,
            "create_todos": self._create_todos,
            "list_plans": self._list_plans,
            "load_plan": self._load_plan,
            "archive_plan": self._archive_plan,
            "revisions": self._revisions,
        }
        handler = dispatch.get(action)
        if handler is None:
            return {
                "success": False,
                "output": f"Unknown action: {action!r}. Available: {', '.join(sorted(dispatch))}",
                "data": None,
            }
        try:
            return handler(**kwargs)
        except Exception as exc:
            logger.error("Road trip planner action %r failed: %s", action, exc)
            return {"success": False, "output": str(exc), "data": None}

    # -- Actions -----------------------------------------------------------

    def _plan_trip(
        self,
        origin: str = "",
        destination: str = "",
        travel_date: str = "",
        return_date: str = "",
        max_drive_hours_per_day: float | None = None,
        hotel_type: str | None = None,
        food_preferences: str = "",
        preferences: dict | None = None,
        local_currency: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Create a full road trip plan."""
        if not origin or not destination:
            return {
                "success": False,
                "output": "Both origin and destination are required.",
                "data": None,
            }

        current_set(
            ProgressStage.ROUTING, detail=f"{origin} → {destination}"
        )

        # An explicit ``None`` means "caller did not choose", so the
        # configured default applies.  A real value always wins — including 0,
        # which is a (bad but deliberate) choice the caller should be able to
        # make.  Hence the sentinel rather than a bare ``or``.
        if max_drive_hours_per_day is None:
            max_drive_hours_per_day = self._config.max_drive_hours_per_day
        if not hotel_type:
            hotel_type = self._config.default_hotel_type
        if not local_currency:
            local_currency = self._config.default_local_currency

        # Prefer measured ground truth over an invented estimate.  Computed once
        # and reused, because it is the one genuinely expensive call in this
        # path (a cached route lookup plus two geocodes).
        computed = self._build_computed_plan(
            origin, destination, travel_date, max_drive_hours_per_day
        )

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

        # Convert any costed items into the trip's local currency using the
        # currency skill's public API — a direct call, so this costs no LLM
        # time and the figures are real rates rather than model guesses.
        if local_currency:
            current_set(
                ProgressStage.FETCHING, detail="converting to local currency"
            )
        plan = self._localise_costs(plan, local_currency)

        self._current_plan = plan

        # Build summary.  When the figures were measured rather than invented,
        # say so -- a plan whose mileage came from a road network should not
        # be phrased identically to one a language model made up, because the
        # two carry very different confidence.
        total_days = len(plan.get("days", []))
        total_miles = plan.get("total_distance_miles", 0)
        total_hours = plan.get("total_driving_hours", 0)
        measured = plan.get("source") == "routing_service"

        summary = (
            f"Road trip: {origin} → {destination}\n"
            f"Distance: ~{total_miles} miles, ~{total_hours} hours driving\n"
            f"Duration: {total_days} day{'s' if total_days != 1 else ''}\n"
        )
        if measured:
            summary += (
                "Distances and times are measured from the road network, not "
                "estimated. They do not include traffic or construction.\n"
            )

        if plan.get("days"):
            for day in plan["days"]:
                day_num = day.get("day", "?")
                start = day.get("start", "?")
                end = day.get("end", "?")
                hours = day.get("driving_hours", 0)
                leg = f"{start} → {end}" if start and end else "→ (unlabelled)"
                summary += (
                    f"  Day {day_num}: {leg} — depart {day.get('depart_at') or '?'}"
                    f", arrive {day.get('arrive_at') or '?'}"
                    f" ({day.get('driving_time') or day.get('elapsed_time') or '?'}"
                    f" driving, {hours}h, {day.get('distance_miles')} mi)\n"
                )
                # ⚠️ The stop list is printed explicitly, including when it is
                # empty, and the *absence* of stops is stated as fact.
                #
                # Leaving it implicit is what produced the National Mall: the
                # summary said "(1.01h, 0 stops)" at best — or nothing at all —
                # so the model saw an unexplained gap in an otherwise complete
                # itinerary and filled it with a landmark. A blank is an
                # invitation; an explicit "no stops" is an answer.
                stops = day.get("stops") or []
                if stops:
                    for stop in stops:
                        summary += (
                            f"      stop: {stop.get('name', '?')}"
                            f" — {stop.get('duration') or stop.get('duration_min')}"
                            f" min\n"
                        )
                else:
                    summary += (
                        "      no stops on this leg — the traveller is "
                        "driving straight through\n"
                    )
                advice = day.get("suggested_places") or []
                if advice:
                    summary += (
                        "      (suggestions, NOT part of the schedule: "
                        + "; ".join(
                            str(a.get("name", "?")) for a in advice
                            if isinstance(a, dict)
                        )
                        + ")\n"
                    )
            summary += (
                "\nThe departure and arrival times above already account for "
                "every stop listed. Do not add stops, and do not restate or "
                "recompute any time.\n"
            )

        return {
            "success": True,
            "output": summary,
            "data": plan,
        }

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
        plan_day.stops.append(PlanStop(
            stop_id=f"user-{stop_type}-{int(offset)}-{len(plan_day.stops)}",
            kind=_coerce_enum(StopKind, kind_text, StopKind.TIMING),
            offset_s=offset,
            label=name or "Unnamed stop",
            dwell_s=int(round((_parse_duration_min(duration) or 0.0) * 60.0)),
            # ``user`` is the point of this: an automatic stop and a chosen one
            # must never read the same.
            source="user",
            meal="" if not location else str(location),
        ))

        # Recompute the clock so the new dwell is reflected, and persist.
        from src.llm.plan_render import _first_day_date

        start_date = _first_day_date(trip_plan) or None
        derive_days(trip_plan, config=self._config, start_date=start_date)
        self._save_current_plan(bump_revision=True)

        # And keep the dict in step, so the two really are one plan.
        self._current_plan = self._plan_dict_from(trip_plan)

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
        return {
            "success": True,
            "output": f"{len(rows)} saved plan(s):\n" + "\n".join(lines),
            "data": rows,
        }

    def _load_plan(self, plan_id: str = "", **_: Any) -> dict[str, Any]:
        """Make a saved plan the current one."""
        if not plan_id:
            return {
                "success": False,
                "output": "load_plan needs a plan_id. Use list_plans to see them.",
                "data": None,
            }
        try:
            trip_plan = self._store().get_plan(plan_id)
        except Exception as exc:  # noqa: BLE001
            logger.info("Could not load plan %s: %s", plan_id, exc)
            return {"success": False, "output": f"Could not load that plan: {exc}",
                    "data": None}
        if trip_plan is None:
            return {
                "success": False,
                "output": f"No saved plan with id {plan_id!r}.",
                "data": None,
            }
        self._current_trip_plan = trip_plan
        self._current_plan = self._plan_dict_from(trip_plan)
        return {
            "success": True,
            "output": f"Loaded plan {plan_id}: {trip_plan.name}.",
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

    def _remove_stop(
        self,
        day: int | None = None,
        name: str = "",
        remember: bool = True,
        **_: Any,
    ) -> dict[str, Any]:
        """Drop a stop the user no longer wants, e.g. a place that has closed.

        ``remember`` appends the name to the plan's ``dislikes`` so a later
        re-plan does not offer it again.  That is the difference between "not
        this time" and "never again": a place that has shut down is durable
        information, and re-suggesting it next week is the failure mode.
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
        needle = str(name).strip().lower()
        removed: list[str] = []
        for entry in self._current_plan.get("days", []):
            if day is not None and entry.get("day") != day:
                continue
            kept = []
            for stop in entry.get("stops", []) or []:
                label = str(stop.get("name", "") or "")
                if needle and needle in label.lower():
                    removed.append(label)
                else:
                    kept.append(stop)
            if removed:
                entry["stops"] = kept

        if not removed:
            where = f" on Day {day}" if day is not None else ""
            return {
                "success": False,
                "output": f"No stop matching {name!r}{where} in the current plan.",
                "data": None,
            }

        # Mirror onto the positioned plan so the table agrees with the dict.
        self._remove_stop_from_trip_plan(removed)

        if remember:
            trip_plan = self._current_trip_plan
            if trip_plan is not None:
                dislikes = list(getattr(trip_plan, "dislikes", None) or [])
                for label in removed:
                    if label not in dislikes:
                        dislikes.append(label)
                trip_plan.dislikes = dislikes
                self._save_current_plan(bump_revision=True)

        return {
            "success": True,
            "output": (
                f"Removed {len(removed)} stop(s): {', '.join(removed)}."
                + (" Won't suggest them again." if remember else "")
            ),
            "data": {"removed": removed, "remembered": bool(remember)},
        }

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
        from src.llm.geocoding import GeoError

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

        cap_s = max(0.5, float(max_hours)) * 3600.0
        total_s = float(route.total_duration_s)
        total_m = float(route.total_distance_m)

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
            day.stops.extend(self._plan_stops_for_leg(
                route, day.start_offset_s, day.end_offset_s,
            ))

        trip_plan = TripPlan(
            plan_id=uuid.uuid4().hex[:12],
            trip_id=_trip_id_for(origin_label, destination_label),
            name=f"{origin_label} to {destination_label}",
            route=route,
            route_origin=origin_label,
            route_destination=destination_label,
            route_provider=str(getattr(route, "provider", "") or ""),
            days=days,
        )
        derive_days(
            trip_plan, config=self._config, start_date=travel_date or None,
        )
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
                # Only the first day has a known starting town; intermediate
                # days are "wherever the previous one ended", which is a fact
                # about the route rather than a name we know.  The summary
                # renders this as "(onward)" rather than leaving a bare arrow.
                "start": origin_label if i == 0 else "(onward)",
                "end": destination_label if is_last else "(overnight)",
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
            })

        return {
            "total_distance_miles": round(total_m / 1609.344, 1),
            "total_driving_hours": round(total_s / 3600.0, 2),
            "total_driving_time": format_hours(total_s),
            "days": out_days,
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

        ⚠️ A narrative stop is **descriptive, never load-bearing**.  The day's
        arrival was derived from ``depart + wheel + the computed stops``, so a
        stop added here cannot be counted into it without invalidating the
        clock.  Rather than let the row contradict itself, every merged stop is
        re-labelled ``suggested`` and the elapsed total is recomputed from the
        stops actually shown.  The alternative — quietly pretending a 30-minute
        stop fits in a timeline built without it — is the bug this guards.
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
        # The schedule is therefore **code-owned, end to end**. A place the
        # model names is *advice*, kept under ``suggested_places`` so it is
        # visible and can be promoted with ``add_stop``, but it never appears in
        # ``stops``, never shifts a time, and is never rendered as part of the
        # itinerary. The user picks what they actually do; our job is to tell
        # them where they will be and when.
        computed_days = computed.get("days") or []
        narrative_days = (narrative or {}).get("days") or []
        dropped_stops = 0
        if computed_days and isinstance(narrative_days, list):
            for index, day in enumerate(computed_days):
                if index >= len(narrative_days):
                    break
                extra = narrative_days[index]
                if not isinstance(extra, dict):
                    continue
                narrative_stops = extra.get("stops")
                if not isinstance(narrative_stops, list) or not narrative_stops:
                    continue
                # Keep the advice, quarantine it out of the timeline.
                advice: list[dict[str, Any]] = list(day.get("suggested_places") or [])
                for stop in narrative_stops:
                    if not isinstance(stop, dict):
                        continue
                    dropped_stops += 1
                    tagged = dict(stop)
                    tagged["source"] = "suggested"
                    minutes = tagged.get("duration_min")
                    if not isinstance(minutes, (int, float)):
                        minutes = _parse_duration_min(tagged.get("duration"))
                    tagged["duration_min"] = minutes
                    advice.append(tagged)
                day["suggested_places"] = advice
                # The clock was built from ``stops`` alone. Recompute elapsed
                # from exactly those, so it can never drift from the row.
                day["elapsed_time"] = _format_elapsed(
                    day.get("driving_hours"), day.get("stops") or []
                )
        if dropped_stops:
            logger.info(
                "Quarantined %d LLM-invented stop(s) into suggested_places; "
                "the schedule is derived from measured legs only",
                dropped_stops,
            )
        return merged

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
Plan a road trip from {origin} to {destination}.

Travel date: {travel_date or 'flexible'}
Return date: {return_date or 'one-way trip'}
Max driving per day: {max_hours} hours
Hotel type: {hotel_type}
Food preferences: {food_prefs or 'no preference'}
Preferences: {prefs_text or 'none specified'}
{facts_block}
Do NOT invent stops, restaurants, gas stations or attractions. This is a
driving plan: the route, the departure time and the arrival time above are the
whole itinerary, and nothing may be added to them. If you want to mention a
place the traveller might enjoy, put it in "suggested_places" with a one-line
reason — a separate field that is advice, not schedule. Never present a
suggested place as something the plan stops at, and never give it a duration.

Return a JSON object with this structure:
{{
    "total_distance_miles": number,
    "total_driving_hours": number,
    "days": [
        {{
            "day": 1,
            "date": "YYYY-MM-DD",
            "start": "city",
            "end": "city",
            "driving_hours": number,
            "stops": [],
            "suggested_places": [
                {{"name": "name", "location": "address/city", "reason": "why"}}
            ]
        }}
    ],
    "hotel_suggestions": [
        {{"name": "...", "location": "...", "type": "...", "night": 1}}
    ]
}}

"stops" is always an empty list. Return JSON only.
"""
        try:
            response = self._llm_call(
                prompt,
                system="Plan a road trip. Return JSON only.",
            )
            return self._parse_json(response)
        except Exception as exc:
            logger.warning("LLM plan generation failed: %s", exc)
            return self._generate_simple_plan(origin, destination, travel_date, max_hours)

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
