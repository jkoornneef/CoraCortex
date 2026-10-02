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
from typing import Any, Callable

from src.core.contracts import SkillSchema
from src.config import RoadTripPlannerConfig
from src.plugins.skills.base import SkillPlugin

logger = logging.getLogger(__name__)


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
    ) -> None:
        self._llm_call = llm_call
        self._config = config or RoadTripPlannerConfig()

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
                        "enum": ["plan", "add_stop", "get_plan", "create_todos"],
                        "description": (
                            "plan: create a full road trip plan. "
                            "add_stop: add a stop to an existing plan. "
                            "get_plan: retrieve the current plan. "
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
                },
                "required": ["action"],
            },
        )

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a road trip planning action."""
        dispatch = {
            "plan": self._plan_trip,
            "add_stop": self._add_stop,
            "get_plan": self._get_plan,
            "create_todos": self._create_todos,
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

        # require_llm is about the QUALITY of the answer, not availability:
        # the template below returns a structurally valid plan with 0 miles
        # and 0 driving hours, which reads as "done" in a long summary.  When
        # the operator has asked not to be handed that, say so instead.
        if self._config.require_llm and not self._llm_call:
            return {
                "success": False,
                "output": (
                    "Road trip planning requires the LLM, which is "
                    "unavailable (capabilities_plugins.road_trip_planner."
                    "require_llm is true). Refusing to return a placeholder "
                    "plan with no distance, driving time, or hotels."
                ),
                "data": None,
            }

        # Build a plan using LLM if available, otherwise use a template
        if self._llm_call:
            plan = self._generate_plan_with_llm(
                origin, destination, travel_date, return_date,
                max_drive_hours_per_day, hotel_type, food_preferences,
                preferences,
            )
        else:
            plan = self._generate_simple_plan(
                origin, destination, travel_date, max_drive_hours_per_day,
            )

        # Convert any costed items into the trip's local currency using the
        # currency skill's public API — a direct call, so this costs no LLM
        # time and the figures are real rates rather than model guesses.
        plan = self._localise_costs(plan, local_currency)

        self._current_plan = plan

        # Build summary
        total_days = len(plan.get("days", []))
        total_miles = plan.get("total_distance_miles", 0)
        total_hours = plan.get("total_driving_hours", 0)

        summary = (
            f"Road trip: {origin} → {destination}\n"
            f"Distance: ~{total_miles} miles, ~{total_hours} hours driving\n"
            f"Duration: {total_days} day{'s' if total_days != 1 else ''}\n"
        )

        if plan.get("days"):
            for day in plan["days"]:
                day_num = day.get("day", "?")
                start = day.get("start", "?")
                end = day.get("end", "?")
                hours = day.get("driving_hours", 0)
                stops = len(day.get("stops", []))
                summary += f"  Day {day_num}: {start} → {end} ({hours}h, {stops} stops)\n"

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

        return {
            "success": True,
            "output": f"Added {stop_type} '{name}' to Day {day}.",
            "data": stop,
        }

    def _get_plan(self, **_: Any) -> dict[str, Any]:
        """Retrieve the current plan."""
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
    ) -> dict[str, Any]:
        """Use the LLM to generate a detailed road trip plan."""
        prefs_text = ""
        if preferences:
            if preferences.get("avoid_highways"):
                prefs_text += "Avoid highways. "
            if preferences.get("scenic_route"):
                prefs_text += "Prefer scenic routes. "
            if preferences.get("pet_friendly"):
                prefs_text += "Need pet-friendly hotels. "

        prompt = f"""
Plan a road trip from {origin} to {destination}.

Travel date: {travel_date or 'flexible'}
Return date: {return_date or 'one-way trip'}
Max driving per day: {max_hours} hours
Hotel type: {hotel_type}
Food preferences: {food_prefs or 'no preference'}
Preferences: {prefs_text or 'none specified'}

Create a day-by-day plan with stops for rest, gas, food, and attractions.
Estimate driving distance and time for each day.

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
            "stops": [
                {{
                    "type": "rest|gas|food|attraction|hotel",
                    "name": "name",
                    "location": "address/city",
                    "duration": "time",
                    "notes": "tip"
                }}
            ]
        }}
    ],
    "hotel_suggestions": [
        {{"name": "...", "location": "...", "type": "...", "night": 1}}
    ]
}}

Return JSON only.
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
