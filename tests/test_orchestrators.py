"""Tests for the OrchestratorPlugin ABC and OrchestratorRegistry."""

from __future__ import annotations

import pytest

from src.plugins.orchestrators.base import (
    OrchestratorPlugin,
    OrchestratorResponse,
    OrchestratorStatus,
)
from src.plugins.orchestrators.registry import OrchestratorRegistry


# ---------------------------------------------------------------------------
# Helper: minimal concrete orchestrator for testing
# ---------------------------------------------------------------------------

class StubOrchestrator(OrchestratorPlugin):
    """Minimal orchestrator for testing the ABC and registry."""

    def __init__(self, name: str = "test_orch"):
        self._name = name
        self._phase = "idle"
        self._status = OrchestratorStatus.ACTIVE
        self._handle_calls: list[tuple] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "A test orchestrator"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def status(self) -> OrchestratorStatus:
        return self._status

    def get_context(self) -> list[dict] | None:
        return [{"source": "test", "content": "stub context"}]

    def handle_message(self, message, history, *, llm_call, rag_search, skill_registry, now_iso):
        self._handle_calls.append((message, history))
        return OrchestratorResponse(message=f"Echo: {message}")

    def suspend(self):
        self._status = OrchestratorStatus.PAUSED

    def resume(self):
        self._status = OrchestratorStatus.ACTIVE


# ---------------------------------------------------------------------------
# OrchestratorPlugin ABC
# ---------------------------------------------------------------------------

class TestOrchestratorPlugin:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            OrchestratorPlugin()  # type: ignore[abstract]

    def test_stub_implements_interface(self):
        orch = StubOrchestrator()
        assert orch.name == "test_orch"
        assert orch.description == "A test orchestrator"
        assert orch.phase == "idle"
        assert orch.status == OrchestratorStatus.ACTIVE
        assert orch.get_context() == [{"source": "test", "content": "stub context"}]

    def test_can_handle_default(self):
        orch = StubOrchestrator()
        assert orch.can_handle("hello", []) is True
        orch.suspend()
        assert orch.can_handle("hello", []) is False
        orch.resume()
        assert orch.can_handle("hello", []) is True

    def test_handle_message(self):
        orch = StubOrchestrator()
        response = orch.handle_message(
            "test message",
            [],
            llm_call=lambda p, **kw: "llm response",
            rag_search=lambda q, **kw: [],
            skill_registry=None,
            now_iso="2026-09-13T12:00:00",
        )
        assert response.message == "Echo: test message"
        assert orch._handle_calls == [("test message", [])]

    def test_default_expert_workspace_contract(self):
        orch = StubOrchestrator()
        assert orch.get_workspace() is None
        assert orch.refresh_workspace() == {}
        result = orch.handle_workspace_action("unknown", {})
        assert result["success"] is False


# ---------------------------------------------------------------------------
# OrchestratorResponse
# ---------------------------------------------------------------------------

class TestOrchestratorResponse:
    def test_defaults(self):
        r = OrchestratorResponse(message="hello")
        assert r.message == "hello"
        assert r.actions_taken == []
        assert r.needs_input is False
        assert r.context_for_llm == ""

    def test_full(self):
        r = OrchestratorResponse(
            message="done",
            actions_taken=["Created event"],
            needs_input=True,
            context_for_llm="some context",
        )
        assert r.actions_taken == ["Created event"]
        assert r.needs_input is True


# ---------------------------------------------------------------------------
# OrchestratorRegistry
# ---------------------------------------------------------------------------

class TestOrchestratorRegistry:
    def test_register_and_get(self):
        reg = OrchestratorRegistry()
        orch = StubOrchestrator("a")
        reg.register(orch)
        assert reg.get("a") is orch
        assert reg.has("a") is True
        assert "a" in reg
        assert len(reg) == 1

    def test_list_all(self):
        reg = OrchestratorRegistry()
        reg.register(StubOrchestrator("a"))
        reg.register(StubOrchestrator("b"))
        names = reg.names
        assert names == ["a", "b"]
        assert len(reg.list_all()) == 2

    def test_unregister(self):
        reg = OrchestratorRegistry()
        reg.register(StubOrchestrator("a"))
        removed = reg.unregister("a")
        assert removed is not None
        assert reg.has("a") is False
        assert reg.unregister("nonexistent") is None

    def test_activate_and_get_active(self):
        reg = OrchestratorRegistry()
        orch = StubOrchestrator("a")
        reg.register(orch)
        result = reg.activate("a")
        assert result is orch
        assert reg.get_active() is orch

    def test_activate_unknown_returns_none(self):
        reg = OrchestratorRegistry()
        assert reg.activate("nonexistent") is None
        assert reg.get_active() is None

    def test_activate_deactivates_previous(self):
        reg = OrchestratorRegistry()
        a = StubOrchestrator("a")
        b = StubOrchestrator("b")
        reg.register(a)
        reg.register(b)
        reg.activate("a")
        assert reg.get_active() is a
        reg.activate("b")
        assert reg.get_active() is b
        assert a.status == OrchestratorStatus.PAUSED

    def test_deactivate(self):
        reg = OrchestratorRegistry()
        orch = StubOrchestrator("a")
        reg.register(orch)
        reg.activate("a")
        deactivated = reg.deactivate()
        assert deactivated is orch
        assert reg.get_active() is None
        assert orch.status == OrchestratorStatus.PAUSED

    def test_switching_experts_suspends_previous_and_resumes_next(self):
        reg = OrchestratorRegistry()
        vacation = StubOrchestrator("a")
        shopping = StubOrchestrator("b")
        reg.register(vacation)
        reg.register(shopping)

        reg.activate("a")
        reg.activate("b")

        assert reg.get_active() is shopping
        assert vacation.status is OrchestratorStatus.PAUSED
        assert shopping.status is OrchestratorStatus.ACTIVE

    def test_deactivate_when_none_active(self):
        reg = OrchestratorRegistry()
        assert reg.deactivate() is None

    def test_get_active_after_unregister(self):
        reg = OrchestratorRegistry()
        orch = StubOrchestrator("a")
        reg.register(orch)
        reg.activate("a")
        reg.unregister("a")
        assert reg.get_active() is None

    def test_replace_existing(self):
        reg = OrchestratorRegistry()
        a1 = StubOrchestrator("a")
        a2 = StubOrchestrator("a")
        reg.register(a1)
        reg.register(a2)
        assert reg.get("a") is a2
        assert len(reg) == 1
