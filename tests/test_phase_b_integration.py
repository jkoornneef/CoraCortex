"""Tests for Phase B — ActionClassifier, RoutedModel.generate_with_tools,
ResponseGenerator.generate_with_tools, and SkillRegistry integration.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.core.contracts import (
    ActionPlan,
    Evidence,
    EvidenceType,
    IntentType,
    SkillCapability,
    SkillSchema,
)
from src.core.registry import AppRegistry
from src.llm.modality import (
    ExecutionPlan,
    InputModality,
    InteractionMode,
    ModelRoute,
    ProcessingTier,
)
from src.llm.model_router import ModelRouter
from src.query.action_classifier import ActionClassifier
from src.response.generator import ResponseGenerator


# ---------------------------------------------------------------------------
# Fake model helpers
# ---------------------------------------------------------------------------

class FakeModel:
    """Minimal model stub for testing."""

    def __init__(self, response: str):
        self.response = response
        self.prompts: list[str] = []
        self.last_tools: list | None = None

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response

    def generate_with_tools(
        self, prompt: str, *, system=None, history=None,
        tools=None, handlers=None, temperature=0.2,
        text_tool_calls=False, stop_after_tool_call=False,
        time_awareness=True,
    ) -> tuple[str, list]:
        self.prompts.append(prompt)
        self.last_tools = tools
        return self.response, []


class FakeToolModel:
    """Model that issues a tool call on first iteration, then returns text."""

    def __init__(self, tool_call: dict, final_answer: str):
        self._tool_call = tool_call
        self._final_answer = final_answer
        self.prompts: list[str] = []
        self.last_tools: list | None = None
        self.last_handlers: dict | None = None

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._final_answer

    def generate_with_tools(
        self, prompt: str, *, system=None, history=None,
        tools=None, handlers=None, temperature=0.2,
        text_tool_calls=False, stop_after_tool_call=False,
        time_awareness=True,
    ) -> tuple[str, list]:
        self.prompts.append(prompt)
        self.last_tools = tools
        self.last_handlers = handlers

        # Simulate: if tools + handlers provided, execute the tool and return
        if tools and handlers:
            for t in tools:
                fname = t.get("function", {}).get("name", "")
                if fname in handlers:
                    args = self._tool_call.get("arguments", {})
                    result = handlers[fname](args)
                    return f"Tool result: {json.dumps(result)}\n\nFinal answer.", []
        return self._final_answer, []


def _routed_config() -> AppConfig:
    from src.config import AppConfig
    return AppConfig(model_routes={
        "analysis": ModelRoute("fake", "quick", ProcessingTier.FAST),
        "synthesis": ModelRoute("fake", "strong", ProcessingTier.STANDARD),
        "vision": ModelRoute("fake", "vision", ProcessingTier.COMPLEX),
        "speech": ModelRoute("fake", "speech", ProcessingTier.COMPLEX),
        "video": ModelRoute("fake", "video", ProcessingTier.COMPLEX),
    })


def _router_with_fake(fake_model: FakeModel | FakeToolModel) -> ModelRouter:
    config = _routed_config()
    return ModelRouter(config, fake_models={
        ("fake", "quick"): fake_model,
        ("fake", "strong"): fake_model,
    })


# ---------------------------------------------------------------------------
# ActionClassifier tests
# ---------------------------------------------------------------------------

class TestActionClassifier:
    def _make_classifier(self, llm_response: dict) -> tuple[ActionClassifier, FakeModel]:
        fake = FakeModel(json.dumps(llm_response))
        router = _router_with_fake(fake)
        return ActionClassifier(router), fake

    def test_question_intent(self):
        classifier, fake = self._make_classifier({
            "intent": "question",
            "search_type": "document_search",
            "relevant_skills": [],
            "context_sources": [],
            "reasoning": "user asks a question",
            "keywords_to_search": ["aruba"],
        })
        caps = [SkillCapability(skill_name="calendar_ops", provides_context=True, context_description="calendar")]
        plan = classifier.classify("When did we visit Aruba?", caps)

        assert plan.intent == IntentType.QUESTION
        assert plan.search_type == "document_search"
        assert plan.relevant_skills == ()
        assert plan.reasoning == "user asks a question"

    def test_action_intent(self):
        classifier, fake = self._make_classifier({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": ["calendar_ops"],
            "context_sources": [],
            "reasoning": "user wants to create event",
        })
        caps = [SkillCapability(skill_name="calendar_ops", has_side_effects=True, context_description="calendar")]
        plan = classifier.classify("I have a haircut tomorrow at 2pm", caps)

        assert plan.intent == IntentType.ACTION
        assert plan.search_type == "none"
        assert "calendar_ops" in plan.relevant_skills

    def test_both_intent(self):
        classifier, fake = self._make_classifier({
            "intent": "both",
            "search_type": "hybrid",
            "relevant_skills": ["calendar_ops", "todo_ops"],
            "context_sources": ["calendar_ops", "todo_ops"],
            "reasoning": "needs info and wants action",
        })
        caps = [
            SkillCapability(skill_name="calendar_ops", provides_context=True, has_side_effects=True, context_description="calendar"),
            SkillCapability(skill_name="todo_ops", provides_context=True, has_side_effects=True, context_description="todos"),
        ]
        plan = classifier.classify("When is my next dentist appointment and book a follow-up?", caps)

        assert plan.intent == IntentType.BOTH
        assert plan.search_type == "hybrid"
        assert len(plan.relevant_skills) == 2
        assert len(plan.context_sources) == 2

    def test_unknown_skill_filtered(self):
        classifier, fake = self._make_classifier({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": ["calendar_ops", "nonexistent_skill"],
            "context_sources": [],
            "reasoning": "test",
        })
        caps = [SkillCapability(skill_name="calendar_ops", has_side_effects=True, context_description="calendar")]
        plan = classifier.classify("test", caps)

        # nonexistent_skill should be filtered out
        assert plan.relevant_skills == ("calendar_ops",)

    def test_json_parse_failure_fallback(self):
        classifier, fake = self._make_classifier("not json at all")
        caps = [SkillCapability(skill_name="test", context_description="test")]
        plan = classifier.classify("hello", caps)

        # Should fall back to question/document_search
        assert plan.intent == IntentType.QUESTION
        assert plan.search_type == "document_search"
        assert plan.relevant_skills == ()

    def test_fenced_json_response_is_parsed(self):
        fake = FakeModel(
            '```json\n{"intent":"question","search_type":"web_search",'
            '"relevant_skills":[],"context_sources":[]}\n```'
        )
        classifier = ActionClassifier(_router_with_fake(fake))
        plan = classifier.classify("where is yyz located", [])

        assert plan.intent == IntentType.QUESTION
        assert plan.search_type == "web_search"

    def test_invalid_intent_fallback(self):
        classifier, fake = self._make_classifier({
            "intent": "banana",
            "search_type": "document_search",
        })
        caps = []
        plan = classifier.classify("test", caps)
        assert plan.intent == IntentType.QUESTION  # falls back

    def test_invalid_search_type_fallback(self):
        classifier, fake = self._make_classifier({
            "intent": "question",
            "search_type": "banana_search",
        })
        caps = []
        plan = classifier.classify("test", caps)
        assert plan.search_type == "document_search"  # falls back

    def test_format_capabilities(self):
        caps = [
            SkillCapability(skill_name="cal", provides_context=True, has_side_effects=True, context_description="Calendar events"),
            SkillCapability(skill_name="todo", context_description="Todo items"),
        ]
        text = ActionClassifier._format_capabilities(caps)
        assert "cal" in text
        assert "[context, action]" in text
        assert "todo" in text

    def test_classifier_goes_through_llm_call_and_requests_no_tools(self):
        """Phase 2.1: the classifier must use the shared LLM path, tool-free.

        It used to call ``RoutedModel.generate()`` directly, which bypassed
        capability checks, the resource lock, and time awareness. It is also
        the first code to touch raw user input, so no tool schemas may reach
        the model even if the analysis route's allow-list changes later.
        """
        from unittest.mock import patch

        classifier, fake = self._make_classifier({
            "intent": "question",
            "search_type": "document_search",
            "relevant_skills": [],
            "context_sources": [],
        })

        with patch("src.llm.llm_call.llm_call") as spy:
            spy.return_value = (json.dumps({
                "intent": "question", "search_type": "document_search",
                "relevant_skills": [], "context_sources": [],
            }), [])
            classifier.classify("When did we visit Aruba?", [])

        assert spy.called, "classifier must route through llm_call"
        request = spy.call_args.args[0]
        assert request.model_category == "analysis"
        assert request.requested_tools == [], "classifier must request no tools"
        assert not request.tools

    def test_classifier_never_reaches_generate_with_tools(self):
        """The tool-aware entry point must stay unused by classification."""
        classifier, fake = self._make_classifier({
            "intent": "question", "search_type": "document_search",
            "relevant_skills": [], "context_sources": [],
        })
        classifier.classify("When did we visit Aruba?", [])
        # last_tools stays None — generate_with_tools was never entered.
        assert fake.last_tools is None

    def test_format_capabilities_empty(self):
        text = ActionClassifier._format_capabilities([])
        assert "no skills" in text.lower()


# ---------------------------------------------------------------------------
# ActionPlan contract tests
# ---------------------------------------------------------------------------

class TestActionPlan:
    def test_basic(self):
        plan = ActionPlan(
            intent=IntentType.QUESTION,
            search_type="document_search",
            relevant_skills=("cal",),
            context_sources=("todo",),
            reasoning="test",
            keywords_to_search=("k1",),
        )
        assert plan.intent == IntentType.QUESTION
        assert plan.relevant_skills == ("cal",)

    def test_invalid_search_type(self):
        with pytest.raises(ValueError, match="Unsupported search type"):
            ActionPlan(intent=IntentType.QUESTION, search_type="banana")

    def test_invalid_intent_normalised(self):
        plan = ActionPlan(intent="question", search_type="none")
        assert plan.intent == IntentType.QUESTION


# ---------------------------------------------------------------------------
# RoutedModel.generate_with_tools tests
# ---------------------------------------------------------------------------

class TestRoutedModelGenerateWithTools:
    def test_generate_with_tools_delegates(self):
        from src.llm.model_router import RoutedModel
        fake = FakeModel("hello")
        config = _routed_config()
        router = ModelRouter(config, fake_models={
            ("fake", "quick"): fake,
            ("fake", "strong"): fake,
        })
        routed = router._model(ModelRoute("fake", "strong", ProcessingTier.STANDARD))

        result, history = routed.generate_with_tools(
            "test prompt",
            system="system prompt",
            tools=[{"type": "function", "function": {"name": "test_fn"}}],
            handlers={"test_fn": lambda args: {"ok": True}},
        )
        assert result == "hello"
        assert fake.last_tools is not None

    def test_generate_with_tools_no_tools(self):
        from src.llm.model_router import RoutedModel
        fake = FakeModel("no tools")
        config = _routed_config()
        router = ModelRouter(config, fake_models={
            ("fake", "quick"): fake,
            ("fake", "strong"): fake,
        })
        routed = router._model(ModelRoute("fake", "strong", ProcessingTier.STANDARD))

        result, _ = routed.generate_with_tools("prompt")
        assert result == "no tools"


# ---------------------------------------------------------------------------
# AppRegistry SkillRegistry integration tests
# ---------------------------------------------------------------------------

class TestAppRegistrySkillIntegration:
    def test_register_skill_plugin(self):
        from src.plugins.skills.base import SkillPlugin
        from src.core.contracts import SkillSchema as SS

        class TestSkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "test_skill"

            @property
            def description(self) -> str:
                return "Test"

            def get_tool_schema(self) -> SS:
                return SS(name="test_skill", description="Test")

            def execute(self, **kwargs) -> dict:
                return {"ok": True}

        reg = AppRegistry()
        skill = TestSkill()
        reg.register_skill("test_skill", skill)

        # Should be in both legacy dict and structured registry
        assert "test_skill" in reg.skills
        assert reg.skill_registry.has("test_skill")

    def test_register_non_plugin_skill(self):
        """Plain objects should only go into the legacy dict."""
        reg = AppRegistry()
        plain_skill = {"name": "plain"}
        reg.register_skill("plain", plain_skill)

        assert "plain" in reg.skills
        assert not reg.skill_registry.has("plain")

    def test_skill_registry_schemas(self):
        from src.plugins.skills.base import SkillPlugin
        from src.core.contracts import SkillSchema as SS

        class MySkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "my_skill"

            @property
            def description(self) -> str:
                return "My skill"

            def get_tool_schema(self) -> SS:
                return SS(name="my_skill", description="My skill")

            def execute(self, **kwargs) -> dict:
                return {}

        reg = AppRegistry()
        reg.register_skill("my_skill", MySkill())

        schemas = reg.skill_registry.all_schemas()
        assert len(schemas) == 1
        assert schemas[0].name == "my_skill"
