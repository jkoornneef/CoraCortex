"""
Tests for the FlightPlannerSkill composite skill.

Tests cover:
- Skill interface contract (name, description, schema)
- All 6 actions: search, compare, build_itinerary, add_flight, get_itinerary, create_todos
- LLM-powered plan generation
- Fallback simple plan generation
- JSON parsing robustness
- Helper utilities (duration parsing, time conversion)
"""

from __future__ import annotations

import json

import pytest

from src.plugins.skills.flight_planner import FlightPlannerSkill


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def skill():
    """FlightPlannerSkill with no LLM (uses fallback templates)."""
    return FlightPlannerSkill(llm_call=None)


@pytest.fixture
def skill_with_llm():
    """FlightPlannerSkill with a mock LLM."""
    def mock_llm(prompt: str, system: str = "") -> str:
        return json.dumps([
            {
                "airline": "Delta Air Lines",
                "flight_number": "DL 1234",
                "origin": "JFK",
                "destination": "MIA",
                "departure_date": "2026-12-15",
                "departure_time": "08:30 AM",
                "arrival_time": "11:45 AM",
                "duration": "3h 15m",
                "stops": 0,
                "layover_cities": [],
                "price": 289,
                "cabin_class": "economy",
                "aircraft": "Boeing 737-900",
                "features": ["Wi-Fi", "Snacks for purchase"],
            },
            {
                "airline": "JetBlue",
                "flight_number": "B6 567",
                "origin": "JFK",
                "destination": "MIA",
                "departure_date": "2026-12-15",
                "departure_time": "02:15 PM",
                "arrival_time": "05:30 PM",
                "duration": "3h 15m",
                "stops": 0,
                "layover_cities": [],
                "price": 199,
                "cabin_class": "economy",
                "aircraft": "Airbus A320",
                "features": ["Free Wi-Fi", "Legroom"],
            },
            {
                "airline": "American Airlines",
                "flight_number": "AA 890",
                "origin": "JFK",
                "destination": "MIA",
                "departure_date": "2026-12-15",
                "departure_time": "06:00 PM",
                "arrival_time": "10:15 PM",
                "duration": "4h 15m",
                "stops": 1,
                "layover_cities": ["Charlotte"],
                "price": 159,
                "cabin_class": "economy",
                "aircraft": "Boeing 737 MAX 8",
                "features": [],
            },
        ])

    return FlightPlannerSkill(llm_call=mock_llm)


# ---------------------------------------------------------------------------
# Skill Interface Contract
# ---------------------------------------------------------------------------

class TestFlightPlannerInterface:
    def test_name(self, skill):
        assert skill.name == "flight_planner"

    def test_description(self, skill):
        assert "flight" in skill.description.lower()
        assert len(skill.description) > 20

    def test_tool_schema(self, skill):
        schema = skill.get_tool_schema()
        assert schema.name == "flight_planner"
        assert "action" in schema.parameters["properties"]
        assert schema.parameters["required"] == ["action"]

    def test_tool_schema_enums(self, skill):
        schema = skill.get_tool_schema()
        actions = schema.parameters["properties"]["action"]["enum"]
        expected = {"search", "compare", "build_itinerary", "add_flight", "get_itinerary", "create_todos"}
        assert set(actions) == expected

    def test_to_openai_tool_format(self, skill):
        schema = skill.get_tool_schema()
        tool = schema.to_openai_tool()
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "flight_planner"
        assert "parameters" in tool["function"]


# ---------------------------------------------------------------------------
# Search Action
# ---------------------------------------------------------------------------

class TestSearchFlights:
    def test_search_requires_origin_and_destination(self, skill):
        result = skill.execute(action="search")
        assert result["success"] is False
        assert "origin" in result["output"].lower() or "required" in result["output"].lower()

    def test_search_requires_both_params(self, skill):
        result = skill.execute(action="search", origin="JFK")
        assert result["success"] is False

    def test_search_simple_fallback(self, skill):
        result = skill.execute(
            action="search",
            origin="New York",
            destination="Miami",
            departure_date="2026-12-15",
        )
        assert result["success"] is True
        assert len(result["data"]) >= 1
        assert "New York" in result["output"] or "NYC" in result["output"]

    def test_search_with_llm(self, skill_with_llm):
        result = skill_with_llm.execute(
            action="search",
            origin="JFK",
            destination="MIA",
            departure_date="2026-12-15",
        )
        assert result["success"] is True
        assert len(result["data"]) == 3
        assert "Delta" in result["output"]
        assert "JetBlue" in result["output"]

    def test_search_stores_results(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        assert len(skill._search_results) >= 1

    def test_search_round_trip(self, skill):
        result = skill.execute(
            action="search",
            origin="LAX",
            destination="SFO",
            departure_date="2026-12-20",
            return_date="2026-12-27",
        )
        assert result["success"] is True


# ---------------------------------------------------------------------------
# Compare Action
# ---------------------------------------------------------------------------

class TestCompareFlights:
    def test_compare_no_results(self, skill):
        result = skill.execute(action="compare")
        assert result["success"] is False
        assert "no search results" in result["output"].lower()

    def test_compare_top_3(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        result = skill.execute(action="compare")
        assert result["success"] is True
        assert "comparison" in result["output"].lower() or "best price" in result["output"].lower()

    def test_compare_specific_indices(self, skill_with_llm):
        skill_with_llm.execute(action="search", origin="JFK", destination="MIA")
        result = skill_with_llm.execute(action="compare", flight_indices=[0, 2])
        assert result["success"] is True
        assert result["data"]["best_price"] > 0

    def test_compare_invalid_indices(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        result = skill.execute(action="compare", flight_indices=[99])
        assert result["success"] is False


# ---------------------------------------------------------------------------
# Build Itinerary Action
# ---------------------------------------------------------------------------

class TestBuildItinerary:
    def test_build_no_results(self, skill):
        result = skill.execute(action="build_itinerary")
        assert result["success"] is False

    def test_build_auto_select_best(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        result = skill.execute(action="build_itinerary")
        assert result["success"] is True
        assert result["data"]["total_cost"] > 0
        assert result["data"]["segments"] >= 1

    def test_build_with_selected_flights(self, skill_with_llm):
        skill_with_llm.execute(action="search", origin="JFK", destination="MIA")
        result = skill_with_llm.execute(action="build_itinerary", selected_flights=[1, 2])
        assert result["success"] is True
        assert result["data"]["segments"] == 2

    def test_build_stores_itinerary(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        skill.execute(action="build_itinerary")
        assert skill._current_itinerary is not None


# ---------------------------------------------------------------------------
# Add Flight Action
# ---------------------------------------------------------------------------

class TestAddFlight:
    def test_add_flight_to_new_itinerary(self, skill):
        result = skill.execute(
            action="add_flight",
            origin="JFK",
            destination="LHR",
            departure_date="2026-12-15",
            airline="British Airways",
            flight_number="BA 178",
            departure_time="07:00 PM",
            arrival_time="07:00 AM",
            price=650,
        )
        assert result["success"] is True
        assert "British Airways" in result["output"]
        assert skill._current_itinerary["total_cost"] == 650

    def test_add_multiple_flights(self, skill):
        skill.execute(action="add_flight", origin="JFK", destination="LHR",
                      airline="BA", flight_number="BA 178",
                      departure_time="07:00 PM", arrival_time="07:00 AM", price=650)
        skill.execute(action="add_flight", origin="LHR", destination="CDG",
                      airline="AF", flight_number="AF 123",
                      departure_time="10:00 AM", arrival_time="12:30 PM", price=150)
        assert skill._current_itinerary["total_cost"] == 800
        assert skill._current_itinerary["segments"] == 2


# ---------------------------------------------------------------------------
# Get Itinerary Action
# ---------------------------------------------------------------------------

class TestGetItinerary:
    def test_get_empty(self, skill):
        result = skill.execute(action="get_itinerary")
        assert result["success"] is False
        assert "no itinerary" in result["output"].lower()

    def test_get_after_build(self, skill):
        skill.execute(action="search", origin="JFK", destination="MIA")
        skill.execute(action="build_itinerary")
        result = skill.execute(action="get_itinerary")
        assert result["success"] is True
        assert "flights" in result["data"]


# ---------------------------------------------------------------------------
# Create Todos Action
# ---------------------------------------------------------------------------

class TestCreateTodos:
    def test_create_todos_no_itinerary(self, skill):
        result = skill.execute(action="create_todos")
        assert result["success"] is False

    def test_create_todos_with_itinerary(self, skill_with_llm):
        skill_with_llm.execute(action="search", origin="JFK", destination="MIA")
        skill_with_llm.execute(action="build_itinerary")
        result = skill_with_llm.execute(action="create_todos")
        assert result["success"] is True
        assert len(result["data"]) >= 2  # At least book + check-in todos

    def test_create_todos_from_manual_flight(self, skill):
        skill.execute(
            action="add_flight",
            origin="JFK", destination="MIA",
            airline="Delta", flight_number="DL 100",
            departure_time="08:00 AM", arrival_time="11:00 AM", price=300,
        )
        result = skill.execute(action="create_todos")
        assert result["success"] is True
        # Should have: book flight todo + price alert todo + check-in reminder
        assert len(result["data"]) >= 2


# ---------------------------------------------------------------------------
# Unknown Action
# ---------------------------------------------------------------------------

class TestUnknownAction:
    def test_unknown_action(self, skill):
        result = skill.execute(action="nonexistent")
        assert result["success"] is False
        assert "unknown action" in result["output"].lower()


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_parse_duration_minutes(self):
        assert FlightPlannerSkill._parse_duration_minutes("3h 15m") == 195
        assert FlightPlannerSkill._parse_duration_minutes("1h 0m") == 60
        assert FlightPlannerSkill._parse_duration_minutes("45m") == 45  # minutes only → 0*60+45
        assert FlightPlannerSkill._parse_duration_minutes("bad") == 0  # no h/m → 0 minutes

    def test_sum_durations(self):
        result = FlightPlannerSkill._sum_durations(["3h 15m", "2h 45m"])
        assert result == "6h"

    def test_sum_durations_single(self):
        result = FlightPlannerSkill._sum_durations(["5h 30m"])
        assert result == "5h 30m"

    def test_calc_duration(self):
        result = FlightPlannerSkill._calc_duration("08:00 AM", "11:00 AM")
        assert result == "3h"

    def test_calc_duration_with_minutes(self):
        result = FlightPlannerSkill._calc_duration("08:30 AM", "11:45 AM")
        assert result == "3h 15m"

    def test_calc_duration_crosses_midnight(self):
        result = FlightPlannerSkill._calc_duration("10:00 PM", "06:00 AM")
        assert result == "8h"

    def test_time_to_minutes(self):
        assert FlightPlannerSkill._time_to_minutes("12:00 AM") == 0
        assert FlightPlannerSkill._time_to_minutes("08:30 AM") == 510
        assert FlightPlannerSkill._time_to_minutes("12:00 PM") == 720
        assert FlightPlannerSkill._time_to_minutes("11:59 PM") == 1439

    def test_parse_json_clean(self):
        assert FlightPlannerSkill._parse_json('{"key": "value"}') == {"key": "value"}

    def test_parse_json_with_fences(self):
        text = '```json\n{"key": "value"}\n```'
        assert FlightPlannerSkill._parse_json(text) == {"key": "value"}

    def test_parse_json_invalid(self):
        assert FlightPlannerSkill._parse_json("not json") == {}

    def test_format_preferences_empty(self):
        assert FlightPlannerSkill._format_preferences(None) == ""
        assert FlightPlannerSkill._format_preferences({}) == ""

    def test_format_preferences_full(self):
        prefs = {
            "priority": "price",
            "layover_max_hours": 3,
            "morning_departure": True,
            "seat_preference": "window",
        }
        result = FlightPlannerSkill._format_preferences(prefs)
        assert "price" in result
        assert "3" in result
        assert "morning" in result.lower()
        assert "window" in result
