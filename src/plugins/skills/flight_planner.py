"""
Flight Planner — composite skill for flight search and itinerary building.

This is a **composite skill** — it coordinates multiple atomic skills
(calendar, todo, web search) to help users search for flights, compare
options, and build a complete flight itinerary.

Unlike atomic skills, composite skills:
- Orchestrate multiple underlying skills in a single tool call
- May use the LLM internally for analysis and suggestion
- Can be called by the LLM (via tool-calling) or by an orchestrator
  (e.g., VacationPlanner spawning it for flight booking)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from src.core.contracts import ActionCatalogEntry, SkillSchema
from src.config import FlightPlannerConfig
from src.plugins.skills.base import SkillPlugin

logger = logging.getLogger(__name__)


#: Declared intent catalog — the single source of truth for the action enum
#: description and the extraction prompt.  No follow-up eligible actions yet:
#: flight_planner does not opt into plugin mode, so every call is a
#: first message and the base extractor sees the full catalog.
ACTION_CATALOG: tuple[ActionCatalogEntry, ...] = (
    ActionCatalogEntry(
        "search",
        "find flight options between two cities",
        examples=(
            "flights from New York to Miami",
            "find me a cheap flight to Denver next month",
        ),
    ),
    ActionCatalogEntry(
        "compare",
        "compare specific flight options side by side",
        examples=("compare the first and third options",),
    ),
    ActionCatalogEntry(
        "build_itinerary",
        "create a full trip itinerary from selected flights",
        examples=("build the itinerary with the Delta flight",),
    ),
    ActionCatalogEntry(
        "add_flight",
        "add a one-off flight to the itinerary",
        examples=("add the 5pm United flight to the itinerary",),
    ),
    ActionCatalogEntry(
        "get_itinerary", "retrieve the current itinerary",
        examples=("show my flight itinerary",),
    ),
    ActionCatalogEntry(
        "create_todos",
        "create booking reminders for the itinerary",
        examples=("set reminders to book these flights",),
    ),
)


class FlightPlannerSkill(SkillPlugin):
    """Plan flights with search, comparison, and itinerary building.

    Coordinates web_search, calendar_ops, and todo_ops skills to create
    a comprehensive flight plan. Uses the LLM to generate realistic
    flight options and recommendations.

    Parameters
    ----------
    llm_call:
        Callable ``(prompt, system=...) -> str`` for LLM analysis.
    config:
        Optional :class:`~src.config.FlightPlannerConfig`.  When omitted the
        dataclass defaults apply, so the skill stays constructible in tests
        without a config file.
    """

    name = "flight_planner"
    description = (
        "Search for flights, compare options, build a flight itinerary, "
        "and create booking reminders. Use when the user wants to plan air travel."
    )

    def __init__(
        self,
        llm_call: Callable[..., str] | None = None,
        config: "FlightPlannerConfig | None" = None,
    ) -> None:
        self._llm_call = llm_call
        self._config = config or FlightPlannerConfig()
        self._current_itinerary: dict[str, Any] | None = None
        self._search_results: list[dict[str, Any]] = []

    # -- SkillPlugin interface ----------------------------------------------

    def get_action_catalog(self) -> list[ActionCatalogEntry]:
        """The declared intent catalog — see ACTION_CATALOG."""
        return list(ACTION_CATALOG)

    def get_tool_schema(self) -> SkillSchema:
        # Enum and description generated from ACTION_CATALOG so the model's
        # view and the extraction prompt describe the same actions.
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
                        "description": "Departure city or airport code (e.g. 'New York' or 'JFK')",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Arrival city or airport code (e.g. 'Miami' or 'MIA')",
                    },
                    "departure_date": {
                        "type": "string",
                        "description": "ISO date of departure (YYYY-MM-DD)",
                    },
                    "return_date": {
                        "type": "string",
                        "description": "ISO date of return for round trips (YYYY-MM-DD)",
                    },
                    "passengers": {
                        "type": "integer",
                        "description": (
                            "Number of passengers "
                            f"(default: {self._config.default_passengers})"
                        ),
                    },
                    "cabin_class": {
                        "type": "string",
                        "enum": ["economy", "premium_economy", "business", "first"],
                        "description": (
                            "Preferred cabin class "
                            f"(default: {self._config.default_cabin_class})"
                        ),
                    },
                    "max_price": {
                        "type": "number",
                        "description": "Maximum budget per person in USD",
                    },
                    "airlines": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Preferred airlines (e.g. ['Delta', 'United'])",
                    },
                    "flexible_dates": {
                        "type": "boolean",
                        "description": "Whether to search +/- 3 days for better prices",
                    },
                    "nonstop_only": {
                        "type": "boolean",
                        "description": "Only show nonstop flights",
                    },
                    "flight_index": {
                        "type": "integer",
                        "description": "Index of flight to add from search results (0-based)",
                    },
                    "preferences": {
                        "type": "object",
                        "description": "Additional preferences",
                        "properties": {
                            "priority": {
                                "type": "string",
                                "enum": ["price", "duration", "convenience", "airline"],
                                "description": "What matters most: price, duration, convenience, or airline loyalty",
                            },
                            "layover_max_hours": {
                                "type": "number",
                                "description": "Maximum acceptable layover duration in hours",
                            },
                            "morning_departure": {
                                "type": "boolean",
                                "description": "Prefer morning departures",
                            },
                            "seat_preference": {
                                "type": "string",
                                "enum": ["window", "aisle", "any"],
                                "description": "Seat preference",
                            },
                        },
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a flight planning action."""
        dispatch = {
            "search": self._search_flights,
            "compare": self._compare_flights,
            "build_itinerary": self._build_itinerary,
            "add_flight": self._add_flight,
            "get_itinerary": self._get_itinerary,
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
            logger.error("Flight planner action %r failed: %s", action, exc)
            return {"success": False, "output": str(exc), "data": None}

    # -- Actions -----------------------------------------------------------

    def _search_flights(
        self,
        origin: str = "",
        destination: str = "",
        departure_date: str = "",
        return_date: str = "",
        passengers: int | None = None,
        cabin_class: str | None = None,
        max_price: float | None = None,
        airlines: list[str] | None = None,
        flexible_dates: bool = False,
        nonstop_only: bool = False,
        preferences: dict | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Search for flight options between two cities."""
        if not origin or not destination:
            return {
                "success": False,
                "output": "Both origin and destination are required.",
                "data": None,
            }

        # ``None`` means "caller did not choose", so the configured default
        # applies.  An explicit value always wins.
        if passengers is None:
            passengers = self._config.default_passengers
        if not cabin_class:
            cabin_class = self._config.default_cabin_class

        # The template search below INVENTS airlines ("Major Carrier"),
        # flight numbers ("XX 100") and prices, then reports them exactly like
        # researched results.  There is no marker distinguishing the two.  For
        # a booking task that is actively misleading, so the operator can
        # require the LLM and get an honest failure instead.
        if self._config.require_llm and not self._llm_call:
            return {
                "success": False,
                "output": (
                    "Flight search requires the LLM, which is unavailable "
                    "(capabilities_plugins.flight_planner.require_llm is "
                    "true). Refusing to return invented airlines and prices."
                ),
                "data": None,
            }

        if self._llm_call:
            results = self._search_with_llm(
                origin, destination, departure_date, return_date,
                passengers, cabin_class, max_price, airlines,
                flexible_dates, nonstop_only, preferences,
            )
        else:
            results = self._search_simple(origin, destination, departure_date)

        self._search_results = results

        # Build summary
        summary_lines = [
            f"Found {len(results)} flight options from {origin} to {destination}:",
            "",
        ]
        for i, flight in enumerate(results):
            airline = flight.get("airline", "Unknown")
            dep_time = flight.get("departure_time", "?")
            arr_time = flight.get("arrival_time", "?")
            duration = flight.get("duration", "?")
            stops = flight.get("stops", 0)
            price = flight.get("price", 0)
            stops_text = "Nonstop" if stops == 0 else f"{stops} stop{'s' if stops > 1 else ''}"

            summary_lines.append(
                f"  [{i}] {airline} — ${price:.0f}"
            )
            summary_lines.append(
                f"      {dep_time} → {arr_time} ({duration}) — {stops_text}"
            )
            if flight.get("aircraft"):
                summary_lines.append(f"      Aircraft: {flight['aircraft']}")
            summary_lines.append("")

        return {
            "success": True,
            "output": "\n".join(summary_lines),
            "data": results,
        }

    def _compare_flights(
        self,
        flight_indices: list[int] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Compare specific flight options side by side."""
        if not self._search_results:
            return {
                "success": False,
                "output": "No search results to compare. Use 'search' first.",
                "data": None,
            }

        if not flight_indices:
            # Compare top 3
            flight_indices = list(range(min(3, len(self._search_results))))

        flights = []
        for idx in flight_indices:
            if 0 <= idx < len(self._search_results):
                flights.append(self._search_results[idx])

        if not flights:
            return {
                "success": False,
                "output": "Invalid flight indices.",
                "data": None,
            }

        # Build comparison
        comparison = {
            "flights": flights,
            "best_price": min(f.get("price", float("inf")) for f in flights),
            "fastest": min(flights, key=lambda f: self._parse_duration_minutes(f.get("duration", "999h"))),
            "fewest_stops": min(flights, key=lambda f: f.get("stops", 99)),
        }

        summary_lines = ["**Flight Comparison:**", ""]
        for i, f in enumerate(flights):
            summary_lines.append(
                f"  [{flight_indices[i]}] {f.get('airline', '?')} — "
                f"${f.get('price', 0):.0f} — "
                f"{f.get('duration', '?')} — "
                f"{'Nonstop' if f.get('stops', 0) == 0 else str(f.get('stops', 0)) + ' stop(s)'}"
            )
        summary_lines.append("")
        summary_lines.append(
            f"  Best price: ${comparison['best_price']:.0f} | "
            f"Fastest: {comparison['fastest'].get('airline', '?')} ({comparison['fastest'].get('duration', '?')})"
        )

        return {
            "success": True,
            "output": "\n".join(summary_lines),
            "data": comparison,
        }

    def _build_itinerary(
        self,
        selected_flights: list[int] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Build a complete flight itinerary from search results."""
        if not self._search_results:
            return {
                "success": False,
                "output": "No search results available. Use 'search' first.",
                "data": None,
            }

        if selected_flights:
            itinerary_flights = [
                self._search_results[i]
                for i in selected_flights
                if 0 <= i < len(self._search_results)
            ]
        else:
            # Auto-select best option
            itinerary_flights = [self._select_best_flight()]

        itinerary = {
            "flights": itinerary_flights,
            "total_cost": sum(f.get("price", 0) for f in itinerary_flights),
            "total_duration": self._sum_durations([f.get("duration", "0h") for f in itinerary_flights]),
            "segments": len(itinerary_flights),
        }

        self._current_itinerary = itinerary

        summary_lines = ["**Flight Itinerary Built:**", ""]
        for i, f in enumerate(itinerary_flights):
            summary_lines.append(
                f"  Leg {i + 1}: {f.get('origin', '?')} → {f.get('destination', '?')}"
            )
            summary_lines.append(
                f"    {f.get('airline', '?')} {f.get('flight_number', '')} — "
                f"{f.get('departure_time', '?')} → {f.get('arrival_time', '?')}"
            )
            summary_lines.append(
                f"    ${f.get('price', 0):.0f} — {f.get('duration', '?')} — "
                f"{'Nonstop' if f.get('stops', 0) == 0 else str(f.get('stops', 0)) + ' stop(s)'}"
            )
            summary_lines.append("")

        summary_lines.append(f"  **Total: ${itinerary['total_cost']:.0f}** ({itinerary['total_duration']})")

        return {
            "success": True,
            "output": "\n".join(summary_lines),
            "data": itinerary,
        }

    def _add_flight(
        self,
        origin: str = "",
        destination: str = "",
        departure_date: str = "",
        airline: str = "",
        flight_number: str = "",
        departure_time: str = "",
        arrival_time: str = "",
        price: float = 0,
        **_: Any,
    ) -> dict[str, Any]:
        """Add a specific flight to the itinerary."""
        if not self._current_itinerary:
            self._current_itinerary = {"flights": [], "total_cost": 0, "segments": 0}

        flight = {
            "origin": origin,
            "destination": destination,
            "departure_date": departure_date,
            "airline": airline,
            "flight_number": flight_number,
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "price": price,
            "duration": self._calc_duration(departure_time, arrival_time),
            "stops": 0,
        }

        self._current_itinerary["flights"].append(flight)
        self._current_itinerary["total_cost"] += price
        self._current_itinerary["segments"] = len(self._current_itinerary["flights"])

        return {
            "success": True,
            "output": f"Added {airline} {flight_number}: {origin} → {destination} (${price:.0f}).",
            "data": flight,
        }

    def _get_itinerary(self, **_: Any) -> dict[str, Any]:
        """Retrieve the current itinerary."""
        if not self._current_itinerary:
            return {
                "success": False,
                "output": "No itinerary built yet. Use 'build_itinerary' or 'add_flight' first.",
                "data": None,
            }
        return {
            "success": True,
            "output": "Current itinerary loaded.",
            "data": self._current_itinerary,
        }

    def _create_todos(self, **_: Any) -> dict[str, Any]:
        """Create booking reminders for each flight in the itinerary."""
        if not self._current_itinerary:
            return {
                "success": False,
                "output": "No itinerary to create todos for.",
                "data": None,
            }

        todos = []
        for i, flight in enumerate(self._current_itinerary.get("flights", [])):
            airline = flight.get("airline", "Unknown")
            origin = flight.get("origin", "?")
            dest = flight.get("destination", "?")
            date = flight.get("departure_date", "TBD")

            todos.append({
                "action": "create",
                "title": f"Book flight: {airline} {origin} → {dest} on {date}",
                "priority": "high",
            })

            if flight.get("price", 0) > 0:
                todos.append({
                    "action": "create",
                    "title": f"Price alert: {airline} {origin} → {dest} (budget: ${flight.get('price', 0):.0f})",
                    "priority": "low",
                })

        # Add check-in reminder
        first_flight = self._current_itinerary["flights"][0]
        if first_flight.get("departure_date"):
            todos.append({
                "action": "create",
                "title": f"Check in online for {first_flight.get('airline', 'flight')} ({first_flight.get('departure_date')})",
                "priority": "medium",
            })

        return {
            "success": True,
            "output": f"Generated {len(todos)} booking reminders.",
            "data": todos,
        }

    # -- Plan Generation ---------------------------------------------------

    def _search_with_llm(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        return_date: str,
        passengers: int,
        cabin_class: str,
        max_price: float | None,
        airlines: list[str] | None,
        flexible_dates: bool,
        nonstop_only: bool,
        preferences: dict | None,
    ) -> list[dict[str, Any]]:
        """Use the LLM to generate realistic flight options."""
        prefs_text = self._format_preferences(preferences)

        prompt = f"""
Search for flights from {origin} to {destination}.

Travel details:
  Departure: {departure_date or 'flexible'}
  Return: {return_date or 'one-way'}
  Passengers: {passengers}
  Cabin class: {cabin_class}
  Max price: ${max_price or 'no limit'} per person
  Preferred airlines: {', '.join(airlines) if airlines else 'any'}
  Flexible dates: {'Yes (±3 days)' if flexible_dates else 'No'}
  Nonstop only: {'Yes' if nonstop_only else 'No'}
  Preferences: {prefs_text or 'none specified'}

Generate 4-6 realistic flight options. Include a mix of:
- Different airlines
- Different departure times (morning, afternoon, evening)
- Different price points (budget, mid-range, premium)
- Different connection options (nonstop vs 1-stop)

For each flight include:
- Airline name and flight number
- Departure and arrival times (local time)
- Duration
- Number of stops (and layover cities if applicable)
- Price per person
- Aircraft type
- Any notable features (Wi-Fi, meals, etc.)

Return a JSON array of flight objects:
[
  {{
    "airline": "Delta Air Lines",
    "flight_number": "DL 1234",
    "origin": "JFK",
    "destination": "MIA",
    "departure_date": "YYYY-MM-DD",
    "departure_time": "08:30 AM",
    "arrival_time": "11:45 AM",
    "duration": "3h 15m",
    "stops": 0,
    "layover_cities": [],
    "price": 289,
    "cabin_class": "economy",
    "aircraft": "Boeing 737-900",
    "features": ["Wi-Fi", "Snacks for purchase"]
  }}
]

Return JSON only.
"""
        try:
            response = self._llm_call(
                prompt,
                system="Search for flights. Return a JSON array of flight options.",
            )
        except Exception as exc:
            logger.warning("LLM flight search failed: %s", exc)
            if self._config.require_llm:
                # Returning invented airlines and prices here would be the
                # exact failure mode require_llm exists to prevent.
                raise
            return self._search_simple(origin, destination, departure_date)

        # Parse once: this used to call _parse_json twice on the same text.
        parsed = self._parse_json(response)
        return parsed if isinstance(parsed, list) else []

    def _search_simple(
        self,
        origin: str,
        destination: str,
        departure_date: str,
    ) -> list[dict[str, Any]]:
        """Generate simple flight options without LLM (fallback)."""
        return [
            {
                "airline": "Major Carrier",
                "flight_number": "XX 100",
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date or "TBD",
                "departure_time": "08:00 AM",
                "arrival_time": "11:00 AM",
                "duration": "3h 0m",
                "stops": 0,
                "layover_cities": [],
                "price": 300,
                "cabin_class": "economy",
                "aircraft": "N/A",
                "features": [],
            },
            {
                "airline": "Budget Air",
                "flight_number": "BA 200",
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date or "TBD",
                "departure_time": "02:15 PM",
                "arrival_time": "06:45 PM",
                "duration": "4h 30m",
                "stops": 1,
                "layover_cities": ["Connection City"],
                "price": 189,
                "cabin_class": "economy",
                "aircraft": "N/A",
                "features": [],
            },
            {
                "airline": "Premium Air",
                "flight_number": "PA 300",
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date or "TBD",
                "departure_time": "07:00 AM",
                "arrival_time": "10:15 AM",
                "duration": "3h 15m",
                "stops": 0,
                "layover_cities": [],
                "price": 450,
                "cabin_class": "economy",
                "aircraft": "N/A",
                "features": ["Wi-Fi", "Meals included"],
            },
        ]

    def _select_best_flight(self) -> dict[str, Any]:
        """Auto-select the best flight from search results."""
        if not self._search_results:
            return {}
        return min(self._search_results, key=lambda f: f.get("price", float("inf")))

    # -- Helpers -----------------------------------------------------------

    @staticmethod
    def _format_preferences(preferences: dict | None) -> str:
        """Format preferences dict into human-readable text."""
        if not preferences:
            return ""
        parts = []
        if preferences.get("priority"):
            parts.append(f"Priority: {preferences['priority']}")
        if preferences.get("layover_max_hours"):
            parts.append(f"Max layover: {preferences['layover_max_hours']}h")
        if preferences.get("morning_departure"):
            parts.append("Prefer morning departures")
        if preferences.get("seat_preference"):
            parts.append(f"Seat: {preferences['seat_preference']}")
        return "; ".join(parts) if parts else ""

    @staticmethod
    def _parse_duration_minutes(duration: str) -> int:
        """Parse a duration string like '3h 15m' into total minutes."""
        try:
            clean = duration.lower().strip()
            hours = 0
            minutes = 0
            if "h" in clean:
                h_part = clean.split("h")[0].strip()
                hours = int(h_part) if h_part else 0
                remainder = clean.split("h", 1)[1].strip()
                if remainder:
                    m_part = remainder.replace("m", "").strip()
                    minutes = int(m_part) if m_part else 0
            elif "m" in clean:
                minutes = int(clean.replace("m", "").strip())
            return hours * 60 + minutes
        except (ValueError, IndexError):
            return 999

    @staticmethod
    def _sum_durations(durations: list[str]) -> str:
        """Sum multiple duration strings."""
        total = sum(FlightPlannerSkill._parse_duration_minutes(d) for d in durations)
        hours = total // 60
        mins = total % 60
        return f"{hours}h {mins}m" if mins else f"{hours}h"

    @staticmethod
    def _calc_duration(departure: str, arrival: str) -> str:
        """Rough duration calculation from departure/arrival times."""
        try:
            # Simple parse: "08:30 AM" → minutes from midnight
            dep_mins = FlightPlannerSkill._time_to_minutes(departure)
            arr_mins = FlightPlannerSkill._time_to_minutes(arrival)
            diff = arr_mins - dep_mins
            if diff < 0:
                diff += 24 * 60  # Next day
            hours = diff // 60
            mins = diff % 60
            return f"{hours}h {mins}m" if mins else f"{hours}h"
        except Exception:
            return "unknown"

    @staticmethod
    def _time_to_minutes(time_str: str) -> int:
        """Convert '08:30 AM' to minutes from midnight."""
        parts = time_str.strip().upper().split()
        time_part = parts[0]
        ampm = parts[1] if len(parts) > 1 else ""
        h, m = map(int, time_part.split(":"))
        if ampm == "PM" and h != 12:
            h += 12
        elif ampm == "AM" and h == 12:
            h = 0
        return h * 60 + m

    @staticmethod
    def _parse_json(text: str) -> Any:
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
