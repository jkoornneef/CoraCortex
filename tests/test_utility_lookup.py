"""Clock / unit / currency questions are answered by code, not by an LLM."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.clock import freeze_time
from src.query import utility_lookup as ul
from src.query.action_classifier import ActionClassifier


@pytest.fixture(autouse=True)
def _frozen():
    freeze_time(datetime(2026, 10, 27, 19, 5, tzinfo=timezone.utc))


class TestSanitize:
    def test_rejects_unknown_tool(self):
        assert ul.sanitize({"tool": "run_command", "args": {}}) is None

    def test_rejects_non_dict(self):
        assert ul.sanitize("get_current_time") is None

    def test_units_needs_all_three(self):
        assert ul.sanitize({"tool": "convert_units", "args": {"value": 2, "from_unit": "lb"}}) is None

    def test_numeric_strings_are_coerced_and_bool_rejected(self):
        ok = ul.sanitize({"tool": "convert_units", "args": {"value": "2", "from_unit": "lb", "to_unit": "kg"}})
        assert ok["args"]["value"] == 2.0
        assert ul.sanitize({"tool": "convert_units", "args": {"value": True, "from_unit": "lb", "to_unit": "kg"}}) is None

    def test_currency_needs_amount_and_target(self):
        assert ul.sanitize({"tool": "convert_currency", "args": {"amount": 5}}) is None


class TestAnswers:
    def test_time_in_named_zone(self):
        reply = ul.answer({"tool": "get_current_time", "args": {"timezone": "Europe/London"}})
        assert reply == "It is 7:05 PM on Tuesday, October 27, 2026 in Europe/London (GMT)."

    def test_time_with_unknown_zone_declines(self):
        assert ul.answer({"tool": "get_current_time", "args": {"timezone": "Mars/Base"}}) is None

    def test_time_defaults_to_machine_zone(self, monkeypatch):
        monkeypatch.setattr("src.llm.time_awareness.get_timezone", lambda: "America/New_York")
        reply = ul.answer({"tool": "get_current_time", "args": {}})
        assert "3:05 PM" in reply and "America/New_York" in reply

    def test_units(self):
        reply = ul.answer({"tool": "convert_units", "args": {"value": 2, "from_unit": "lb", "to_unit": "kg"}})
        assert reply == "2 lb = 0.9072 kg"

    def test_incompatible_units_decline(self):
        assert ul.answer({"tool": "convert_units", "args": {"value": 2, "from_unit": "lb", "to_unit": "meter"}}) is None

    def test_currency_renders_backend_numbers(self, monkeypatch):
        def fake(amount, to, frm=None, **_):
            return {"amount": amount, "from": frm, "to": to, "rate": 1.386, "result": 6.93,
                    "as_of": "2026-10-27", "age_hours": 1.0, "stale": False}
        monkeypatch.setattr("src.llm.currency.convert_currency", fake)
        reply = ul.answer({"tool": "convert_currency",
                           "args": {"amount": 5, "from_currency": "USD", "to_currency": "CAD"}})
        assert reply == "5.00 USD = 6.93 CAD (reference rate 1.386, as of 2026-10-27)"

    def test_currency_failure_declines(self, monkeypatch):
        from src.llm.currency import RateError

        def boom(*a, **k):
            raise RateError("offline")
        monkeypatch.setattr("src.llm.currency.convert_currency", boom)
        assert ul.answer({"tool": "convert_currency", "args": {"amount": 5, "to_currency": "CAD"}}) is None


class TestClassifierCarriesUtility:
    def _classify(self, payload):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        clf = ActionClassifier(_router_with_fake(FakeModel(json.dumps(payload))))
        return clf.classify("what time is it", [])

    def test_utility_forces_no_search_and_no_skills(self):
        plan = self._classify({
            "intent": "question", "search_type": "web_search",
            "relevant_skills": [], "context_sources": [],
            "utility": {"tool": "get_current_time", "args": {}},
        })
        assert plan.utility == {"tool": "get_current_time", "args": {}}
        assert plan.search_type == "none"

    def test_utility_remains_code_owned_with_activation_disabled(self):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        payload = {
            "intent": "question",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": None,
            "utility": {"tool": "convert_units", "args": {
                "value": 2,
                "from_unit": "lb",
                "to_unit": "kg",
            }},
        }
        clf = ActionClassifier(
            _router_with_fake(FakeModel(json.dumps(payload)))
        )
        plan = clf.classify("what is 2 lb in kg", [], allow_orchestrator_activation=False)

        assert plan.search_type == "none"
        assert plan.activate_orchestrator is None
        assert plan.suggest_expert is None
        assert plan.utility["tool"] == "convert_units"

    def test_bad_utility_is_dropped(self):
        plan = self._classify({
            "intent": "question", "search_type": "web_search",
            "relevant_skills": [], "context_sources": [],
            "utility": {"tool": "delete_file", "args": {"path": "x"}},
        })
        assert plan.utility is None
        assert plan.search_type == "web_search"
