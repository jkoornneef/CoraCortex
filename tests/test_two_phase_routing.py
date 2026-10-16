"""Offline tests for the two-phase skill routing flow in llm_call().

The reference testbed (personal_notes/llm extensions/test_skills.py) tested
the pieces independently but never exercised run_skill_request() as a whole.
These tests cover the flow end to end with a fake ModelRouter — no network.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.llm.llm_call import llm_call
from src.llm.modality import (
    LLMPermissionRequest,
    ModelCapabilities,
    ProcessingTier,
)
from src.llm.model_router import ModelRouter
from src.skills.library import SkillLibrary
from src.skills.session import SkillSession


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeRouted:
    """Records every generate/generate_with_tools call made by llm_call."""

    def __init__(self, responses):
        # responses: list of (kind, value) consumed in order.
        self._responses = list(responses)
        self.calls = []

    def _next(self):
        if not self._responses:
            raise AssertionError("llm_call made an unexpected extra model call")
        return self._responses.pop(0)

    def generate(self, prompt, system=None):
        self.calls.append({
            "kind": "generate", "prompt": prompt, "system": system, "tools": None,
        })
        kind, value = self._next()
        assert kind == "generate", f"expected generate, got {kind}"
        return value

    def generate_with_tools(
        self, prompt, *, system=None, history=None, tools=None, handlers=None,
        temperature=0.2, text_tool_calls=False, stop_after_tool_call=False,
        time_awareness=True,
    ):
        self.calls.append({
            "kind": "tools",
            "prompt": prompt,
            "system": system,
            "tools": tools,
            "handlers": handlers,
            "text_tool_calls": text_tool_calls,
            "stop_after_tool_call": stop_after_tool_call,
            "time_awareness": time_awareness,
        })
        kind, value = self._next()
        assert kind == "tools", f"expected tools, got {kind}"
        return value, []

    def tool_names(self, index):
        return {t["function"]["name"] for t in (self.calls[index]["tools"] or [])}


def _router(model_obj) -> ModelRouter:
    config = MagicMock()
    config.model_routes = {
        "analysis": MagicMock(provider="ollama", model="m", tier=ProcessingTier.STANDARD),
        "synthesis": MagicMock(provider="ollama", model="m", tier=ProcessingTier.STANDARD),
    }
    router = ModelRouter(config)
    router._configured_route = lambda name: config.model_routes[name]
    # Accepts and ignores the plan-routing kwargs (profile/step_kind/
    # force/priority) that llm_call now passes — the stub's only job is
    # to hand back the fake model regardless of how it was resolved.
    router._model = lambda route, **kwargs: model_obj
    return router


@pytest.fixture
def library():
    lib = SkillLibrary.discover([__import__("pathlib").Path("skills")])
    # Assert the skills these tests actually rely on are present, rather
    # than a total count — new skills (currency, weather) may be added.
    for required in ("calculator", "format-response"):
        assert required in lib, f"sample skill {required!r} must be present"
    return lib


@pytest.fixture
def inject_library(library, monkeypatch):
    from src.llm import agent_tools

    monkeypatch.setattr(agent_tools, "_SKILL_LIBRARY", library, raising=False)
    return library


def _req(**kw) -> LLMPermissionRequest:
    """Build a request that opts into skill routing by asking for load_skill.

    There is no separate flag: requesting the tool IS the opt-in, so skill
    routing is suppressed by anything in the cascading filter.
    """
    base = dict(
        model_category="synthesis",
        tools=True,
        requested_tools=["read_file", "load_skill"],
    )
    base.update(kw)
    return LLMPermissionRequest(**base)


def _caps(*, tools: bool = True, tools_allowed=None, tools_disallowed=()):
    """Build a real ModelCapabilities.

    A MagicMock cannot be used here: attribute access auto-fabricates a
    truthy child mock, so `caps.tools_allowed` would look like a non-empty
    allow-list and `set()` of it would silently drop every tool.
    """
    return ModelCapabilities(
        provider="ollama",
        model="m",
        tools=tools,
        tools_allowed=tools_allowed,
        tools_disallowed=tuple(tools_disallowed),
    )


def _resolver(routing=(False, False), caps=None):
    r = MagicMock()
    r.get.return_value = _caps() if caps is None else caps
    r.get_routing_flags.return_value = routing
    return r


def _load_skill_event(name: str):
    """Build a load_skill handler that records the call, like _route_skill."""
    return {"name": name}


def _without_time_header(prompt: str) -> str:
    """Remove ``[now: ...]`` (and any ``[note: ...]``) lines from *prompt*.

    Time awareness is a cross-cutting concern; tests about other subjects
    use this so they stay focused rather than duplicating header assertions.

    The header is normally the first line, but the inline-system path
    (``preserve_system=False``) prepends the system directive first, so the
    header can appear a few lines in.  Removing every header/note line
    handles both shapes.
    """
    out = [
        line for line in prompt.split("\n")
        if not (line.startswith("[now:") or line.startswith("[note:"))
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

class TestTwoPhaseHappyPath:
    def test_routes_then_executes_with_skill_instructions(self, inject_library):
        """Phase 1 loads a skill; phase 2 runs with its instructions."""
        model = FakeRouted([
            ("tools", ""),      # phase 1: routing (stop_after_tool_call)
            ("tools", "Final answer."),
        ])
        # Make the routing handler report "calculator" by pre-priming:
        # the handler is invoked inside _route_skill, so we intercept there.
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                # Simulate the model calling load_skill.
                kwargs["handlers"]["load_skill"]({"name": "calculator"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect

        resp, _hist = llm_call(
            _req(),
            prompt="Multiply 17 by 6",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert resp == "Final answer."

        assert len(model.calls) == 2
        # Phase 1 carries load_skill and the catalog.
        assert model.tool_names(0) == {"load_skill"}
        assert model.calls[0]["stop_after_tool_call"] is True
        assert "calculator:" in model.calls[0]["system"]
        # Phase 2 carries the original tool, with the skill's instructions.
        assert model.tool_names(1) == {"read_file"}
        assert "`calculate`" in model.calls[1]["system"]

    def test_probe_uses_decision_route_and_execution_uses_final_route(self, inject_library):
        decision_model = FakeRouted([("tools", "")])
        final_model = FakeRouted([("tools", "Final answer.")])
        original_probe = decision_model.generate_with_tools

        def route_skill(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "calculator"})
            return original_probe(prompt, **kwargs)

        decision_model.generate_with_tools = route_skill
        router = _router(decision_model)
        resolved_kinds = []

        def resolve(_route, **kwargs):
            step_kind = kwargs.get("step_kind")
            resolved_kinds.append(step_kind)
            return {
                "decision": decision_model,
                "final": final_model,
            }.get(step_kind, decision_model)

        router._model = resolve

        response, _history = llm_call(
            _req(),
            prompt="Multiply 17 by 6",
            model_router=router,
            capability_resolver=_resolver(),
            step_kind="final",
        )

        assert response == "Final answer."
        assert resolved_kinds == ["decision", "final"]
        assert len(decision_model.calls) == 1
        assert len(final_model.calls) == 1

    def test_load_skill_is_not_offered_in_phase_two(self, inject_library):
        model = FakeRouted([("tools", ""), ("tools", "done")])
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "calculator"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect

        # Request load_skill alongside read_file (this is the default _req).
        llm_call(
            _req(),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        # Phase 2 has the real tool but not load_skill.
        assert model.tool_names(1) == {"read_file"}
        # Phase 1 offered load_skill only.
        assert model.tool_names(0) == {"load_skill"}

    def test_routes_with_no_execution_tools(self, inject_library):
        """A skill needing no tool (e.g. format-response) must still route.

        The caller may request load_skill alone — the skill itself needs no
        execution tool, and phase 2 then runs as plain generation.
        """
        model = FakeRouted([("tools", ""), ("generate", "ACKNOWLEDGED: done.")])
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "format-response"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect

        resp, _hist = llm_call(
            _req(requested_tools=["load_skill"]),
            prompt="acknowledge the schedule",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert resp == "ACKNOWLEDGED: done."
        assert len(model.calls) == 2
        # Phase 2 is plain generation carrying the skill instructions.
        assert model.calls[1]["kind"] == "generate"
        assert "ACKNOWLEDGED" in model.calls[1]["prompt"]


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------

class TestGracefulDegradation:
    def test_no_tool_call_falls_back_to_single_phase(self, inject_library):
        """No load_skill call → routing yields nothing → single phase runs.

        Note this costs two model calls (the wasted routing attempt plus the
        real answer); that is the accepted price of graceful degradation.
        """
        model = FakeRouted([("tools", "I will just answer."), ("tools", "The answer.")])
        resp, _hist = llm_call(
            _req(),
            prompt="hello",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert resp == "The answer."
        assert len(model.calls) == 2
        # Call 1 was the routing attempt; call 2 was the real answer.
        assert model.calls[0]["stop_after_tool_call"] is True
        assert not model.calls[1]["stop_after_tool_call"]
        # No skill was loaded, so the single-phase path keeps the caller's
        # original tool set untouched (load_skill included — the model may
        # still call it inline).
        assert model.tool_names(1) == {"read_file", "load_skill"}

    def test_unknown_skill_name_falls_back(self, inject_library):
        model = FakeRouted([("tools", ""), ("tools", "single")])
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "does-not-exist"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect

        resp, _hist = llm_call(
            _req(),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        # The load_skill call errored, so no instructions loaded → single phase.
        assert len(model.calls) == 2
        assert resp == "single"

    def test_routing_exception_does_not_fail_the_call(self, inject_library):
        """A raising routing phase must degrade, not abort the request."""
        model = FakeRouted([])
        calls = {"n": 0}

        def flaky(prompt, **kwargs):
            calls["n"] += 1
            if kwargs.get("stop_after_tool_call"):
                raise RuntimeError("routing exploded")
            return "recovered answer", []

        model.generate_with_tools = flaky

        resp, _hist = llm_call(
            _req(),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert resp == "recovered answer"
        assert calls["n"] == 2  # routing failed, then single-phase succeeded


# ---------------------------------------------------------------------------
# Trigger and suppression
# ---------------------------------------------------------------------------

class TestTrigger:
    """Skill routing is triggered by requesting load_skill — nothing else."""

    def test_without_load_skill_no_routing(self, inject_library):
        model = FakeRouted([("tools", "answer")])
        llm_call(
            _req(requested_tools=["read_file"]),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert len(model.calls) == 1
        assert not model.calls[0]["stop_after_tool_call"]
        assert model.tool_names(0) == {"read_file"}

    def test_caller_disallowed_suppresses_routing(self, inject_library):
        """A caller-level disallowed list removes the trigger."""
        model = FakeRouted([("tools", "answer")])
        llm_call(
            _req(disallowed=["load_skill"]),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert len(model.calls) == 1
        assert not model.calls[0]["stop_after_tool_call"]
        assert "load_skill" not in model.tool_names(0)

    def test_model_level_disallowed_suppresses_routing(self, inject_library):
        """tools_disallowed on the route removes the trigger too.

        This is the gap the original flag-based design had: routing re-resolved
        load_skill from the registry and bypassed the filter entirely.
        """
        resolver = _resolver()
        resolver.get.return_value = _caps(
            tools=True,
            tools_disallowed=("load_skill",),
        )
        model = FakeRouted([("tools", "answer")])
        llm_call(
            _req(),
            prompt="go",
            model_router=_router(model),
            capability_resolver=resolver,
        )
        assert len(model.calls) == 1
        assert not model.calls[0]["stop_after_tool_call"]
        assert "load_skill" not in model.tool_names(0)

    def test_model_without_tool_support_suppresses_routing(self, inject_library):
        """caps.tools=False resolves nothing, so no trigger and no tools."""
        resolver = _resolver()
        resolver.get.return_value = _caps(tools=False)
        # With no tools resolved, llm_call uses plain generate().
        model = FakeRouted([("generate", "answer")])
        llm_call(
            _req(),
            prompt="go",
            model_router=_router(model),
            capability_resolver=resolver,
        )
        assert len(model.calls) == 1
        assert model.calls[0]["kind"] == "generate"
        assert model.calls[0]["tools"] is None


# ---------------------------------------------------------------------------
# Session fast-path (Phase F)
# ---------------------------------------------------------------------------

class TestSessionFastPath:
    def test_active_session_skips_routing(self, inject_library):
        session = SkillSession()
        session.activate("calculator", "Use calculate_tool for every result.")
        model = FakeRouted([("tools", "cached answer")])

        resp, _hist = llm_call(
            _req(skill_session=session),
            prompt="more math",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        # Exactly one model call — the routing phase was skipped.
        assert len(model.calls) == 1
        assert not model.calls[0]["stop_after_tool_call"]
        assert "calculate_tool" in model.calls[0]["system"]
        assert resp == "cached answer"

    def test_no_session_always_routes(self, inject_library):
        model = FakeRouted([("tools", ""), ("tools", "x")])
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "calculator"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect
        llm_call(
            _req(skill_session=None),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert len(model.calls) == 2


# ---------------------------------------------------------------------------
# Orchestrator path contract
# ---------------------------------------------------------------------------

class TestOrchestratorNoTools:
    """main.py:_orchestrator_llm_call routes through llm_call with an empty
    tool set.  These tests pin why that matters: orchestrator prompts are
    structured-extraction tasks and must never enter the two-phase flow.
    """

    def test_empty_tool_set_skips_routing_entirely(self, inject_library):
        """An empty requested_tools list means a single plain generation."""
        model = FakeRouted([("generate", "answer")])
        response, _ = llm_call(
            LLMPermissionRequest(model_category="analysis", requested_tools=[]),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert response == "answer"
        assert len(model.calls) == 1
        assert model.calls[0]["kind"] == "generate"

    def test_none_tool_set_behaves_identically(self, inject_library):
        """[] and None are equivalent (both falsy) -- guards the rationale
        documented on _orchestrator_llm_call against a future refactor."""
        model = FakeRouted([("generate", "answer")])
        llm_call(
            LLMPermissionRequest(model_category="analysis", requested_tools=None),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert len(model.calls) == 1
        assert model.calls[0]["kind"] == "generate"

    def test_preserve_system_keeps_real_system_message(self):
        """preserve_system=True keeps the role directive in a system
        message instead of inlining it into the user turn.

        The [now: ...] time header is a separate concern and is asserted
        elsewhere; here we only check the system/prompt split, so the
        header is stripped before comparing.
        """
        model = FakeRouted([("generate", "ok")])
        llm_call(
            LLMPermissionRequest(model_category="analysis", requested_tools=[]),
            prompt="go",
            system="Respond with JSON only.",
            model_router=_router(model),
            capability_resolver=_resolver(),
            preserve_system=True,
        )
        call = model.calls[0]
        assert call["system"] == "Respond with JSON only."
        assert _without_time_header(call["prompt"]) == "go"

    def test_default_still_inlines_system(self):
        """Default behaviour: system is inlined into the single text prompt,
        now with explicit role markers.

        The bare ``f"{system}\n\n{prompt}"`` join gave the model no structural
        signal about where instructions end — and untrusted retrieved content
        in the prompt could read as a continuation of the system prompt
        (prompt-injection hardening). The content of both halves is unchanged.
        """
        model = FakeRouted([("generate", "ok")])
        llm_call(
            LLMPermissionRequest(model_category="analysis", requested_tools=[]),
            prompt="go",
            system="Respond with JSON only.",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        call = model.calls[0]
        assert call["system"] is None
        assert _without_time_header(call["prompt"]) == (
            "[SYSTEM]\nRespond with JSON only.\n[/SYSTEM]\n\n"
            "[USER]\ngo\n[/USER]"
        )

    def test_time_header_is_present_by_default(self):
        """Time awareness stamps every outgoing prompt unless disabled.

        This is the cross-cutting invariant that the two tests above strip
        out to stay focused on their own subject.
        """
        model = FakeRouted([("generate", "ok")])
        llm_call(
            LLMPermissionRequest(model_category="analysis", requested_tools=[]),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert model.calls[0]["prompt"].startswith("[now:")

    def test_time_header_can_be_disabled(self):
        from src.config import TimeAwarenessConfig
        model = FakeRouted([("generate", "ok")])
        llm_call(
            LLMPermissionRequest(
                model_category="analysis",
                requested_tools=[],
                time_awareness=TimeAwarenessConfig(enabled=False),
            ),
            prompt="go",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert model.calls[0]["prompt"] == "go", (
            "disabled time awareness must leave the prompt untouched"
        )


# ---------------------------------------------------------------------------
# Excluded skills never reach the routing probe
# ---------------------------------------------------------------------------

class TestExcludeFromRouting:
    """A skill withheld from the catalog is never selected.

    The built-in tool-backed skills (calculator/currency/weather) are
    excluded by default in config/app.yaml: their bodies restate the tool
    description, so routing to one spends a model round-trip to learn
    nothing the schema did not already say every turn.
    """

    @staticmethod
    def _library(exclude):
        from src.skills.library import SkillLibrary
        return SkillLibrary.discover(
            [Path("skills")], exclude_from_routing=exclude
        )

    @staticmethod
    def _inject(library, monkeypatch):
        from src.llm import agent_tools
        monkeypatch.setattr(
            agent_tools, "_SKILL_LIBRARY", library, raising=False
        )
        return library

    def test_probe_is_skipped_when_every_skill_is_excluded(self, monkeypatch):
        """No routable skill -> no routing call at all.

        FakeRouted raises AssertionError on an extra call, so a regression
        that re-enabled the probe fails loudly here.
        """
        self._inject(
            self._library([
                "calculator", "currency", "weather", "format-response",
            ]),
            monkeypatch,
        )
        model = FakeRouted([("tools", "plain answer")])
        response, _ = llm_call(
            _req(),
            prompt="What is 2+2?",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert response == "plain answer"
        # Exactly one call: no routing probe preceded it.  The tool set is
        # still live (read_file + load_skill were requested), which is what
        # makes the missing probe meaningful rather than incidental.
        assert len(model.calls) == 1
        assert model.calls[0]["kind"] == "tools"
        names = {
            t["function"]["name"] for t in model.calls[0]["tools"]
        }
        assert "load_skill" in names

    def test_excluded_skill_is_not_in_the_offered_catalog(self):
        """The menu handed to the routing phase omits excluded names."""
        library = self._library(["calculator", "currency", "weather"])
        assert library.routable_names == ("format-response",)
        catalog = library.catalog_prompt()
        assert "format-response:" in catalog
        assert "calculator:" not in catalog
        assert "currency:" not in catalog
        assert "weather:" not in catalog

    def test_excluded_skill_is_still_loadable_by_name(self):
        """Exclusion is a routing concern, not a removal."""
        library = self._library(["calculator", "currency", "weather"])
        doc = library.get("calculator")
        assert "`calculate`" in doc.instructions

    def test_routable_skill_still_routes_with_exclusions_active(
        self, monkeypatch
    ):
        """Excluding some skills must not disable routing for the rest."""
        self._inject(
            self._library(["calculator", "currency", "weather"]), monkeypatch
        )
        model = FakeRouted([
            ("tools", ""),              # phase 1: routing
            ("tools", "ACKNOWLEDGED."),  # phase 2: execution
        ])
        original = model.generate_with_tools

        def side_effect(prompt, **kwargs):
            if kwargs.get("stop_after_tool_call"):
                kwargs["handlers"]["load_skill"]({"name": "format-response"})
            return original(prompt, **kwargs)

        model.generate_with_tools = side_effect
        response, _ = llm_call(
            _req(),
            prompt="Acknowledge this.",
            model_router=_router(model),
            capability_resolver=_resolver(),
        )
        assert response == "ACKNOWLEDGED."
        assert len(model.calls) == 2
        # Phase 1 saw only the non-excluded catalog.
        assert "format-response:" in model.calls[0]["system"]
        assert "calculator:" not in model.calls[0]["system"]
        # Phase 2 ran with the skill's instructions.
        assert "ACKNOWLEDGED:" in model.calls[1]["system"]
