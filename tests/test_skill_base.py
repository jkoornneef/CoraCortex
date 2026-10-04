"""Tests for :meth:`SkillPlugin.execute_from_query` in ``src/plugins/skills/base.py``.

⚠️ Why this file exists at all
------------------------------
This method had **zero** test coverage while containing a crash on its success
path.  It called ``logger.info(...)`` in a module that never imported
``logging``.  Because the skill was perfectly functional up to that line, every
test of the *skill* passed, and the whole road-trip planner looked healthy —
while every actual invocation from the app died with::

    Skill road_trip_planner failed: name 'logger' is not defined

The failure was doubly confusing: the ``NameError`` escaped the ``try`` body,
and the ``except`` handler then raised the *same* ``NameError`` again from
``logger.warning``, so the user saw a logging failure rather than the successful
plan that had just been computed.

The lesson these tests encode: **a shared base-class code path that the app
calls but no test touches is invisible.**  The skill-level tests all passed;
the bug lived one level up, in the thing that invokes them.

No network, and no real LLM: ``ChatAgent.run`` is stubbed.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.plugins.skills.base import SkillPlugin
from src.core.contracts import SkillSchema


class _Skill(SkillPlugin):
    """Minimal concrete skill that records what it was asked to do."""

    name = "probe"
    description = "test skill"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get_tool_schema(self) -> SkillSchema:
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "the action"},
                    "target": {"type": "string", "description": "a target"},
                },
                "required": ["action"],
            },
        )

    def execute(self, action: str = "", target: str = "", **_: Any) -> dict[str, Any]:
        self.calls.append({"action": action, "target": target})
        return {"success": True, "output": f"{action}:{target}", "data": None}


@pytest.fixture
def stub_llm(monkeypatch):
    """Replace the extraction LLM call with a scripted response.

    Returns a setter so a test can choose what the "model" says — including
    invalid JSON, which is the branch that used to mask the original error.
    """
    from src.llm.llmrequest import ChatAgent

    state: dict[str, Any] = {"response": json.dumps({"action": "go"})}

    def fake_run(self, prompt, temperature=0.1, **kwargs):
        state["prompts"] = state.get("prompts", []) + [prompt]
        value = state["response"]
        if isinstance(value, Exception):
            raise value
        return (value, None)

    monkeypatch.setattr(ChatAgent, "run", fake_run)

    def setter(value):
        state["response"] = value

    setter.state = state  # type: ignore[attr-defined]
    return setter


class TestExecuteFromQuery:
    """The default plugin-first entry point used by ``main.py``."""

    def test_the_module_defines_a_logger(self):
        """The regression, stated as the smallest possible test.

        Every other failure here was a *symptom*; this is the cause.  It is
        cheap, it cannot rot, and it will fail loudly if the import is ever
        removed by a well-meaning cleanup.
        """
        import src.plugins.skills.base as base

        assert hasattr(base, "logger"), (
            "src/plugins/skills/base.py uses logger but does not define it; "
            "execute_from_query will raise NameError on its success path"
        )

    def test_extracted_params_reach_execute(self, stub_llm):
        stub_llm(json.dumps({"action": "plan", "target": "Baltimore"}))
        result = _Skill().execute_from_query("plan a drive", context=[])

        assert result["success"] is True
        assert result["output"] == "plan:Baltimore"

    def test_the_extraction_prompt_carries_the_parameters(self, stub_llm):
        stub_llm(json.dumps({"action": "plan"}))
        setter = stub_llm
        _Skill().execute_from_query("plan a drive", context=[])

        prompt = setter.state["prompts"][0]
        assert "plan a drive" in prompt
        assert "target" in prompt, "the model must be told the parameters exist"

    def test_invalid_json_degrades_to_list(self, stub_llm):
        """A model that returns prose must not raise.

        This is the branch that *masked* the original NameError: the handler
        itself threw, so the user saw a logging failure instead of "extraction
        failed".  The fallback has to be observable, not silent.
        """
        stub_llm("I think you should plan a road trip.")
        result = _Skill().execute_from_query("plan a drive", context=[])

        assert result["success"] is True
        # The default action is "list", so the skill must have been called.
        assert result["output"] == "list:"

    def test_an_llm_outage_degrades_to_list(self, stub_llm):
        stub_llm(RuntimeError("ollama is down"))
        result = _Skill().execute_from_query("plan a drive", context=[])

        assert result["success"] is True
        assert result["output"] == "list:"

    def test_json_that_is_not_an_object_degrades(self, stub_llm):
        # A bare list or string parses fine but is unusable as **kwargs.
        stub_llm(json.dumps(["plan", "Baltimore"]))
        result = _Skill().execute_from_query("plan a drive", context=[])

        assert result["success"] is True
        assert result["output"] == "list:"

    def test_context_is_accepted_and_ignored(self, stub_llm):
        stub_llm(json.dumps({"action": "plan"}))
        result = _Skill().execute_from_query(
            "plan", context=[{"content": "some evidence"}],
        )
        assert result["success"] is True


class TestExecuteFromQueryCallsRealSkills:
    """The base-class path, exercised against the actual road trip skill."""

    def test_the_road_trip_skill_plans_from_a_natural_query(self, stub_llm):
        """The exact call ``main.py`` makes, and the one that crashed.

        Reproduces the reported failure end to end: the extraction succeeds,
        the skill plans, and the caller gets a result instead of a NameError.
        """
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo, _StubRouting

        stub_llm(json.dumps({
            "action": "plan",
            "origin": "Baltimore MD",
            "destination": "Washington DC",
            "travel_date": "2026-10-15",
        }))

        skill = RoadTripPlannerSkill(
            routing_service=_StubRouting(), geocoding_service=_StubGeo(),
        )
        result = skill.execute_from_query(
            "Plan me a drive from Baltimore MD to Washington DC on 2026-10-15",
            context=[],
        )

        assert result["success"] is True, (
            f"execute_from_query failed: {result.get('output')}"
        )
        assert "measured from the road network" in result["output"]

    def test_the_schema_advertises_every_action(self):
        """The extraction prompt is built from the schema, so an action missing
        from it is an action the model can never choose."""
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

        schema = RoadTripPlannerSkill().get_tool_schema()
        actions = schema.parameters["properties"]["action"]["enum"]
        for expected in ("plan", "add_stop", "get_plan", "get_table"):
            assert expected in actions, f"{expected} missing from the schema"