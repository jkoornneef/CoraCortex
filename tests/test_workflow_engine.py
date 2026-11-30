from __future__ import annotations

import sqlite3

import pytest

from src.plugins.orchestrators.shopping.store import ShoppingStore
from src.plugins.orchestrators.shopping.coordinator import ShoppingCoordinator
from src.plugins.orchestrators.vacation.store import TripStore
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.workflows.engine import (
    WorkflowEngine,
    WorkflowStatus,
    WorkflowStepStatus,
)


class FakeSkills:
    def __init__(self) -> None:
        self.skills: dict[str, object] = {}

    def register(self, name: str, skill: object) -> None:
        self.skills[name] = skill

    def get(self, name: str) -> object | None:
        return self.skills.get(name)


class EchoSkill:
    def execute(self, value: str) -> dict[str, str]:
        return {"value": value}


class FailingSkill:
    def execute(self) -> dict[str, str]:
        raise RuntimeError("skill failed")


def test_workflow_lifecycle_and_step_ledger(tmp_path):
    conn = sqlite3.connect(tmp_path / "workflow.db")
    conn.row_factory = sqlite3.Row
    engine = WorkflowEngine(conn, "test_workflow")

    instance = engine.sync(
        "test:1",
        status=WorkflowStatus.ACTIVE,
        phase="collect",
        context={"item": "laptop"},
    )
    assert instance.status is WorkflowStatus.ACTIVE
    assert instance.phase == "collect"

    engine.pause("test:1", "collect", {"item": "laptop"})
    paused = engine.store.get_instance("test:1")
    assert paused is not None
    assert paused.status is WorkflowStatus.PAUSED

    engine.resume("test:1", "research", {"item": "laptop"})
    resumed = engine.store.get_instance("test:1")
    assert resumed is not None
    assert resumed.status is WorkflowStatus.ACTIVE
    assert resumed.phase == "research"

    engine.complete("test:1", "completed", {"item": "laptop"})
    completed = engine.store.get_instance("test:1")
    assert completed is not None
    assert completed.status is WorkflowStatus.COMPLETED
    assert completed.completed_at is not None


def test_execute_skill_tracks_success_and_failure(tmp_path):
    conn = sqlite3.connect(tmp_path / "workflow.db")
    conn.row_factory = sqlite3.Row
    engine = WorkflowEngine(conn, "test_workflow")
    engine.sync("test:1", status=WorkflowStatus.ACTIVE, phase="work")
    skills = FakeSkills()
    skills.register("echo", EchoSkill())

    result = engine.execute_skill(
        "test:1",
        "echo_value",
        skills,
        "echo",
        {"value": "hello"},
    )
    assert result == {"value": "hello"}

    steps = engine.store.list_steps("test:1")
    assert len(steps) == 1
    assert steps[0].status is WorkflowStepStatus.COMPLETED
    assert steps[0].result == {"value": "hello"}

    skills.register("failing", FailingSkill())
    with pytest.raises(RuntimeError, match="skill failed"):
        engine.execute_skill("test:1", "fail_value", skills, "failing")

    steps = engine.store.list_steps("test:1")
    assert steps[-1].status is WorkflowStepStatus.FAILED
    assert steps[-1].error == "skill failed"


def test_registered_orchestrators_attach_workflow_engine(tmp_path):
    shopping = ShoppingCoordinator(ShoppingStore(tmp_path / "shopping.db"))
    vacation = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))

    assert shopping.workflow_engine is not None
    assert shopping.workflow_engine.workflow_type == "shopping_coordinator"
    assert vacation.workflow_engine is not None
    assert vacation.workflow_engine.workflow_type == "vacation_planner"
