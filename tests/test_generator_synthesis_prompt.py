"""Tests for the synthesis answer path's system prompt.

Why this file exists
--------------------
`ResponseGenerator._generate_with_calculate` is the real user-facing
answer path, and it had **no test coverage**.  That is how a regression
slipped in: when skill routing was added here, the routed branch replaced
the whole system prompt instead of extending it, silently dropping the
grounding and citation conventions that every RAG answer depends on.  The
full suite stayed green because nothing asserted on that prompt.

These tests pin the invariant directly: **whichever branch runs, the
answer is grounded and cited.**  A skill supplies the procedure; the
grounding supplies the framing.  Both must be present.
"""

from __future__ import annotations

import pytest

from src.response.generator import (
    _SYNTHESIS_GROUNDING,
    ResponseGenerator,
)


class _FakeModel:
    """Stands in for the RoutedModel; records the prompts it was given."""

    def __init__(self, reply: str = "answer"):
        self.reply = reply
        self.calls: list[dict] = []

    def generate_with_tools(self, prompt, *, system=None, tools=None,
                            handlers=None, **kwargs):
        self.calls.append({
            "prompt": prompt, "system": system, "tools": tools,
            "handlers": handlers,
        })
        return self.reply, []

    def generate(self, prompt, system=None):
        self.calls.append({"prompt": prompt, "system": system,
                           "tools": None, "handlers": None})
        return self.reply


class _FakeRouter:
    """Minimal stand-in exposing what `_generate_with_calculate` touches.

    ``_configured_route`` is here because the synthesis path now goes
    through ``llm_call``, which resolves the route from
    ``model_category`` rather than being handed a pre-built model. These
    tests assert prompt content, not route selection, so any route will do.
    """

    def __init__(self, model):
        self._model_obj = model
        self._capability_resolver = None

    def _model(self, route, **kwargs):
        # ``**kwargs``: llm_call passes ``profile=`` (model-optimizer work);
        # the stub only decides which fake model to hand back.
        return self._model_obj

    def _configured_route(self, name):
        return _route(("calculate",))


def _schemas(*names):
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} description",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _handlers(*names):
    return {n: (lambda a: {"ok": True}) for n in names}


def _generator(model):
    """Build a ResponseGenerator with only the attributes this path uses."""
    gen = ResponseGenerator.__new__(ResponseGenerator)
    gen.model_router = _FakeRouter(model)
    gen.rag_search = None
    return gen


def _route(allowed):
    class R:
        tools_enabled = True
        tools_disallowed = ()

        def effective_tools(self):
            return tuple(allowed)

    return R()


class TestGroundingSurvivesRouting:
    """The invariant: a routed answer is still grounded and cited."""

    def _run(self, routable_skill, monkeypatch, allowed=("calculate",)):
        model = _FakeModel("The answer is 42.")

        gen = _generator(model)
        monkeypatch.setattr(
            gen, "_synthesis_route", lambda *a, **k: _route(allowed),
            raising=False,
        )
        monkeypatch.setattr(
            gen, "_route_tools",
            lambda route: (_schemas(*allowed), _handlers(*allowed)),
            raising=False,
        )
        monkeypatch.setattr(
            gen, "_synthesis_model", lambda *a, **k: model, raising=False,
        )

        # Force a skill to be selected without needing a real model.
        from src.llm import llm_call as llm_call_mod
        from src.skills.prompts import execution_system_prompt

        # Build the prompt the same way production does, so the assertion
        # about tool discipline is testing the real composition.
        skill_prompt = (
            execution_system_prompt("SKILL BODY HERE", "")
            if routable_skill
            else None
        )

        def fake_resolve(routed_model, prompt, **kwargs):
            return routable_skill, skill_prompt

        monkeypatch.setattr(
            llm_call_mod, "resolve_skill_for_prompt", fake_resolve,
        )
        return gen, model

    def test_routed_prompt_keeps_grounding_and_citations(self, monkeypatch):
        gen, model = self._run("some-skill", monkeypatch)
        gen._generate_with_calculate("q", "How many?")

        assert model.calls, "the model should have been called"
        system = model.calls[0]["system"]
        assert system is not None
        # The skill's procedure is present.
        assert "SKILL BODY HERE" in system
        # The grounding is present too — this is the regression guard.
        assert _SYNTHESIS_GROUNDING in system
        lowered = system.lower()
        assert "ground" in lowered
        assert "citation" in lowered
        assert "personal documents" in lowered

    def test_unrouted_prompt_has_the_same_grounding(self, monkeypatch):
        """Both branches share one constant, so they cannot drift."""
        gen, model = self._run(None, monkeypatch)
        gen._generate_with_calculate("q", "How many?")

        system = model.calls[0]["system"]
        assert _SYNTHESIS_GROUNDING in system
        assert "personal documents" in system.lower()
        assert "citation" in system.lower()

    def test_routed_prompt_still_states_the_tool_rule(self, monkeypatch):
        """Grounding is added, not substituted for tool discipline."""
        gen, model = self._run("some-skill", monkeypatch)
        gen._generate_with_calculate("q", "How many?")
        system = model.calls[0]["system"]
        # Phrase comes from execution_system_prompt's TOOL_DISCIPLINE.
        assert "Never compute a result from memory" in system
        assert _SYNTHESIS_GROUNDING in system

    def test_pure_question_skips_hidden_skill_routing(self, monkeypatch):
        """A document question keeps direct tools but does not probe SKILL.md."""
        model = _FakeModel("The answer is grounded.")
        gen = _generator(model)
        allowed = ("calculate", "convert_units", "convert_currency", "load_skill")
        monkeypatch.setattr(
            gen, "_synthesis_route", lambda *a, **k: _route(allowed),
            raising=False,
        )
        monkeypatch.setattr(
            gen, "_route_tools",
            lambda route: (_schemas(*allowed), _handlers(*allowed)),
            raising=False,
        )

        from src.llm import llm_call as llm_call_mod

        def unexpected_resolve(*args, **kwargs):
            raise AssertionError("hidden skill routing should be skipped")

        monkeypatch.setattr(
            llm_call_mod, "resolve_skill_for_prompt", unexpected_resolve,
        )

        gen._generate_with_calculate(
            "q",
            "A grounded question.",
            skill_routing_enabled=False,
        )

        assert model.calls
        tools = model.calls[0]["tools"]
        tool_names = [t["function"]["name"] for t in tools]
        assert "load_skill" not in tool_names
        assert "calculate" in tool_names
        assert "convert_units" in tool_names
        assert "convert_currency" in tool_names

    def test_load_skill_is_stripped_from_the_execution_tool_set(
        self, monkeypatch
    ):
        """A skill must not re-load itself mid-execution."""
        gen, model = self._run(
            "some-skill", monkeypatch,
            allowed=("calculate", "load_skill"),
        )
        gen._generate_with_calculate("q", "How many?")
        names = {t["function"]["name"] for t in model.calls[0]["tools"]}
        assert "load_skill" not in names
        assert "calculate" in names

    def test_unrouted_prompt_does_not_advertise_load_skill(self, monkeypatch):
        """Naming load_skill told the model to call it for arithmetic."""
        gen, model = self._run(
            None, monkeypatch, allowed=("calculate", "load_skill"),
        )
        gen._generate_with_calculate("q", "How many?")
        system = model.calls[0]["system"]
        # It is in the tool set (config allows it)...
        names = {t["function"]["name"] for t in model.calls[0]["tools"]}
        assert "load_skill" in names
        # ...but the arithmetic instruction must not name it.
        arithmetic_line = next(
            ln for ln in system.splitlines() if "MUST call" in ln
        )
        assert "load_skill" not in arithmetic_line
        assert "`calculate`" in arithmetic_line


class TestGroundingConstant:
    def test_constant_states_all_three_requirements(self):
        low = _SYNTHESIS_GROUNDING.lower()
        assert "ground" in low
        assert "citation" in low
        assert "personal documents" in low