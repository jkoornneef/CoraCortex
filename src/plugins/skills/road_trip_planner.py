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
    """

    name = "road_trip_planner"
    description = (
        "Plan a road trip with route, rest stops, gas stations, meal stops, "
        "and overnight stays. Use when the user wants to plan a drive."
    )

    def __init__(self, llm_call: Callable[..., str] | None = None) -> None:
        self._llm_call = llm_call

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
                        "description": "Maximum driving hours per day (default: 8)",
                    },
                    "hotel_type": {
                        "type": "string",
                        "enum": ["budget", "mid-range", "luxury"],
                        "description": "Preferred hotel type",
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
        max_drive_hours_per_day: float = 8,
        hotel_type: str = "mid-range",
        food_preferences: str = "",
        preferences: dict | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Create a full road trip plan."""
        if not origin or not destination:
            return {
                "success": False,
                "output": "Both origin and destination are required.",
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
        """Add a stop to an existing plan."""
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

        # Find the right day and add the stop
        for day in self._current_plan.get("days", []):
            if day.get("day") == day:
                day.setdefault("stops", []).append(stop)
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
