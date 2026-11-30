"""Persistent workflow lifecycle, step ledger, and skill dispatch.

Orchestrators keep domain state in their existing SQLite stores.  This engine
adds the shared, provider-independent workflow contract: lifecycle status,
phase transitions, resumable steps, result/error records, and SkillPlugin
dispatch.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkflowStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class WorkflowStepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class WorkflowInstance:
    workflow_id: str
    workflow_type: str
    status: WorkflowStatus
    phase: str
    context: dict[str, Any]
    started_at: str
    updated_at: str
    completed_at: str | None = None


@dataclass(frozen=True)
class WorkflowStep:
    step_id: int
    workflow_id: str
    name: str
    status: WorkflowStepStatus
    skill_name: str | None
    input: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    attempts: int
    started_at: str
    completed_at: str | None


class WorkflowStore:
    """SQLite-backed workflow ledger sharing an orchestrator connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflow_instances (
                workflow_id TEXT PRIMARY KEY,
                workflow_type TEXT NOT NULL,
                status TEXT NOT NULL,
                phase TEXT NOT NULL,
                context_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS workflow_steps (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                skill_name TEXT,
                input_json TEXT NOT NULL,
                result_json TEXT,
                error TEXT,
                attempts INTEGER NOT NULL DEFAULT 1,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY(workflow_id)
                    REFERENCES workflow_instances(workflow_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_workflow_steps_workflow
                ON workflow_steps(workflow_id, step_id);
            """
        )
        self._conn.commit()

    def sync_instance(
        self,
        workflow_id: str,
        workflow_type: str,
        *,
        status: WorkflowStatus,
        phase: str,
        context: dict[str, Any] | None = None,
    ) -> WorkflowInstance:
        now = _now_iso()
        context_json = json.dumps(context or {}, sort_keys=True)
        existing = self._conn.execute(
            "SELECT started_at FROM workflow_instances WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchone()
        started_at = str(existing["started_at"]) if existing else now
        terminal = status in {WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED, WorkflowStatus.FAILED}
        completed_at = now if terminal else None
        self._conn.execute(
            """
            INSERT INTO workflow_instances (
                workflow_id, workflow_type, status, phase, context_json,
                started_at, updated_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(workflow_id) DO UPDATE SET
                workflow_type = excluded.workflow_type,
                status = excluded.status,
                phase = excluded.phase,
                context_json = excluded.context_json,
                updated_at = excluded.updated_at,
                completed_at = CASE
                    WHEN excluded.status IN ('completed', 'cancelled', 'failed')
                    THEN excluded.completed_at
                    ELSE NULL
                END
            """,
            (
                workflow_id,
                workflow_type,
                status.value,
                phase,
                context_json,
                started_at,
                now,
                completed_at,
            ),
        )
        self._conn.commit()
        return self.get_instance(workflow_id)

    def get_instance(self, workflow_id: str) -> WorkflowInstance | None:
        row = self._conn.execute(
            "SELECT * FROM workflow_instances WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchone()
        if row is None:
            return None
        return WorkflowInstance(
            workflow_id=str(row["workflow_id"]),
            workflow_type=str(row["workflow_type"]),
            status=WorkflowStatus(str(row["status"])),
            phase=str(row["phase"]),
            context=json.loads(str(row["context_json"] or "{}")),
            started_at=str(row["started_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=row["completed_at"],
        )

    def begin_step(
        self,
        workflow_id: str,
        name: str,
        *,
        skill_name: str | None = None,
        input: dict[str, Any] | None = None,
    ) -> WorkflowStep:
        now = _now_iso()
        cursor = self._conn.execute(
            """
            INSERT INTO workflow_steps (
                workflow_id, name, status, skill_name, input_json,
                result_json, error, attempts, started_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 1, ?, NULL)
            """,
            (
                workflow_id,
                name,
                WorkflowStepStatus.RUNNING.value,
                skill_name,
                json.dumps(input or {}, sort_keys=True),
                now,
            ),
        )
        self._conn.commit()
        step = self.get_step(int(cursor.lastrowid))
        if step is None:
            raise RuntimeError("Workflow step was not persisted")
        return step

    def finish_step(
        self,
        step_id: int,
        *,
        result: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """
            UPDATE workflow_steps
            SET status = ?, result_json = ?, error = NULL, completed_at = ?
            WHERE step_id = ?
            """,
            (
                WorkflowStepStatus.COMPLETED.value,
                json.dumps(result or {}, sort_keys=True),
                _now_iso(),
                step_id,
            ),
        )
        self._conn.commit()

    def fail_step(self, step_id: int, error: str) -> None:
        self._conn.execute(
            """
            UPDATE workflow_steps
            SET status = ?, error = ?, completed_at = ?
            WHERE step_id = ?
            """,
            (WorkflowStepStatus.FAILED.value, error, _now_iso(), step_id),
        )
        self._conn.commit()

    def cancel_step(self, step_id: int) -> None:
        self._conn.execute(
            """
            UPDATE workflow_steps
            SET status = ?, completed_at = ?
            WHERE step_id = ?
            """,
            (WorkflowStepStatus.CANCELLED.value, _now_iso(), step_id),
        )
        self._conn.commit()

    def get_step(self, step_id: int) -> WorkflowStep | None:
        row = self._conn.execute(
            "SELECT * FROM workflow_steps WHERE step_id = ?",
            (step_id,),
        ).fetchone()
        if row is None:
            return None
        return WorkflowStep(
            step_id=int(row["step_id"]),
            workflow_id=str(row["workflow_id"]),
            name=str(row["name"]),
            status=WorkflowStepStatus(str(row["status"])),
            skill_name=row["skill_name"],
            input=json.loads(str(row["input_json"] or "{}")),
            result=(
                json.loads(str(row["result_json"]))
                if row["result_json"]
                else None
            ),
            error=row["error"],
            attempts=int(row["attempts"]),
            started_at=str(row["started_at"]),
            completed_at=row["completed_at"],
        )

    def list_steps(self, workflow_id: str) -> list[WorkflowStep]:
        rows = self._conn.execute(
            """
            SELECT * FROM workflow_steps
            WHERE workflow_id = ?
            ORDER BY step_id
            """,
            (workflow_id,),
        ).fetchall()
        steps: list[WorkflowStep] = []
        for row in rows:
            step = self.get_step(int(row["step_id"]))
            if step is not None:
                steps.append(step)
        return steps


class WorkflowEngine:
    """Generic workflow coordination for orchestrators and future services."""

    def __init__(self, conn: sqlite3.Connection, workflow_type: str) -> None:
        self.workflow_type = workflow_type
        self.store = WorkflowStore(conn)

    def sync(
        self,
        workflow_id: str,
        *,
        status: WorkflowStatus,
        phase: str,
        context: dict[str, Any] | None = None,
    ) -> WorkflowInstance:
        return self.store.sync_instance(
            workflow_id,
            self.workflow_type,
            status=status,
            phase=phase,
            context=context,
        )

    def pause(self, workflow_id: str, phase: str, context: dict[str, Any] | None = None) -> WorkflowInstance:
        return self.sync(workflow_id, status=WorkflowStatus.PAUSED, phase=phase, context=context)

    def resume(self, workflow_id: str, phase: str, context: dict[str, Any] | None = None) -> WorkflowInstance:
        return self.sync(workflow_id, status=WorkflowStatus.ACTIVE, phase=phase, context=context)

    def complete(self, workflow_id: str, phase: str, context: dict[str, Any] | None = None) -> WorkflowInstance:
        return self.sync(workflow_id, status=WorkflowStatus.COMPLETED, phase=phase, context=context)

    def cancel(self, workflow_id: str, phase: str, context: dict[str, Any] | None = None) -> WorkflowInstance:
        return self.sync(workflow_id, status=WorkflowStatus.CANCELLED, phase=phase, context=context)

    def fail(self, workflow_id: str, phase: str, context: dict[str, Any] | None = None) -> WorkflowInstance:
        return self.sync(workflow_id, status=WorkflowStatus.FAILED, phase=phase, context=context)

    def execute_skill(
        self,
        workflow_id: str,
        step_name: str,
        skill_registry: Any,
        skill_name: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Run a registered SkillPlugin as a tracked workflow step."""
        step = self.store.begin_step(
            workflow_id,
            step_name,
            skill_name=skill_name,
            input=params,
        )
        skill = skill_registry.get(skill_name) if skill_registry is not None else None
        if skill is None:
            error = f"Unknown workflow skill: {skill_name}"
            self.store.fail_step(step.step_id, error)
            raise KeyError(error)
        try:
            result = skill.execute(**(params or {}))
        except Exception as exc:
            self.store.fail_step(step.step_id, str(exc))
            raise
        result_dict = result if isinstance(result, dict) else {"value": result}
        self.store.finish_step(step.step_id, result=result_dict)
        return result
