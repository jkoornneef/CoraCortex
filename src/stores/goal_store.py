"""
SQLite-backed goal store.

Provides CRUD operations for :class:`Goal` and :class:`GoalStep`
instances, plus progress computation and dashboard queries.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.contracts import Goal, GoalStatus, GoalStep, StepStatus

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GoalStore:
    """Persistent store for goals and their steps backed by SQLite.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  If the file does not exist it
        will be created along with the required schema.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    # -- connection management ----------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> GoalStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- schema -------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS goals (
                goal_id       TEXT PRIMARY KEY,
                title         TEXT NOT NULL,
                description   TEXT DEFAULT '',
                target_date   TEXT,
                status        TEXT DEFAULT 'active',
                tags          TEXT DEFAULT '[]',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS goal_steps (
                step_id        TEXT PRIMARY KEY,
                goal_id        TEXT NOT NULL,
                title          TEXT NOT NULL,
                description    TEXT DEFAULT '',
                due_date       TEXT,
                status         TEXT DEFAULT 'pending',
                sort_order     INTEGER DEFAULT 0,
                linked_todo_id TEXT,
                linked_event_id TEXT,
                created_at     TEXT NOT NULL,
                updated_at     TEXT NOT NULL,
                FOREIGN KEY (goal_id) REFERENCES goals(goal_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_goals_status
                ON goals(status);
            CREATE INDEX IF NOT EXISTS idx_goals_target
                ON goals(target_date);
            CREATE INDEX IF NOT EXISTS idx_goal_steps_goal
                ON goal_steps(goal_id);
            CREATE INDEX IF NOT EXISTS idx_goal_steps_due
                ON goal_steps(due_date);
            """
        )
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.commit()

    # -- Goal CRUD ----------------------------------------------------------

    def create_goal(
        self,
        title: str,
        *,
        description: str = "",
        target_date: str | None = None,
        status: GoalStatus = GoalStatus.ACTIVE,
        tags: tuple[str, ...] = (),
    ) -> Goal:
        now = _now_iso()
        goal_id = f"goal_{uuid.uuid4().hex[:12]}"
        goal = Goal(
            goal_id=goal_id,
            title=title,
            description=description,
            target_date=target_date,
            status=status,
            tags=tags,
            created_at=now,
            updated_at=now,
        )
        self.conn.execute(
            """
            INSERT INTO goals
                (goal_id, title, description, target_date, status, tags,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                goal.goal_id,
                goal.title,
                goal.description,
                goal.target_date,
                goal.status.value,
                json.dumps(list(goal.tags)),
                goal.created_at,
                goal.updated_at,
            ),
        )
        self.conn.commit()
        logger.debug("Created goal: %s (%s)", goal.title, goal_id)
        return goal

    def get_goal(self, goal_id: str) -> Goal | None:
        row = self.conn.execute(
            "SELECT * FROM goals WHERE goal_id = ?", (goal_id,)
        ).fetchone()
        return self._row_to_goal(row) if row else None

    def update_goal(self, goal_id: str, **fields: Any) -> Goal | None:
        allowed = {"title", "description", "target_date", "status", "tags"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_goal(goal_id)

        if "tags" in updates and isinstance(updates["tags"], (list, tuple)):
            updates["tags"] = json.dumps(list(updates["tags"]))
        if "status" in updates and isinstance(updates["status"], GoalStatus):
            updates["status"] = updates["status"].value

        updates["updated_at"] = _now_iso()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [goal_id]

        self.conn.execute(
            f"UPDATE goals SET {set_clause} WHERE goal_id = ?", values
        )
        self.conn.commit()
        return self.get_goal(goal_id)

    def delete_goal(self, goal_id: str) -> bool:
        # Steps are cascade-deleted by FK constraint
        cursor = self.conn.execute(
            "DELETE FROM goals WHERE goal_id = ?", (goal_id,)
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def list_goals(
        self,
        *,
        status: GoalStatus | None = None,
        include_completed: bool = False,
        limit: int = 100,
    ) -> list[Goal]:
        clauses: list[str] = []
        params: list[Any] = []

        if status:
            clauses.append("status = ?")
            params.append(status.value)
        else:
            if not include_completed:
                clauses.append("status NOT IN (?, ?)")
                params.append(GoalStatus.COMPLETED.value)
                clauses.append("status != ?")
                params.append(GoalStatus.CANCELLED.value)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)

        rows = self.conn.execute(
            f"SELECT * FROM goals{where} ORDER BY target_date ASC NULLS LAST LIMIT ?",
            params,
        ).fetchall()

        return [self._row_to_goal(r) for r in rows]

    def search_goals(self, query: str, *, limit: int = 20) -> list[Goal]:
        pattern = f"%{query}%"
        rows = self.conn.execute(
            "SELECT * FROM goals WHERE title LIKE ? OR description LIKE ? "
            "ORDER BY updated_at DESC LIMIT ?",
            (pattern, pattern, limit),
        ).fetchall()
        return [self._row_to_goal(r) for r in rows]

    # -- GoalStep CRUD ------------------------------------------------------

    def add_step(
        self,
        goal_id: str,
        title: str,
        *,
        description: str = "",
        due_date: str | None = None,
        status: StepStatus = StepStatus.PENDING,
        sort_order: int = 0,
        linked_todo_id: str | None = None,
        linked_event_id: str | None = None,
    ) -> GoalStep | None:
        """Add a step to a goal.  Returns None if goal doesn't exist."""
        if not self.get_goal(goal_id):
            return None

        now = _now_iso()
        step_id = f"step_{uuid.uuid4().hex[:12]}"

        # Auto-assign sort_order if not specified
        if sort_order == 0:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(sort_order), 0) + 1 FROM goal_steps WHERE goal_id = ?",
                (goal_id,),
            ).fetchone()
            sort_order = row[0] if row else 1

        step = GoalStep(
            step_id=step_id,
            goal_id=goal_id,
            title=title,
            description=description,
            due_date=due_date,
            status=status,
            sort_order=sort_order,
            linked_todo_id=linked_todo_id,
            linked_event_id=linked_event_id,
            created_at=now,
            updated_at=now,
        )
        self.conn.execute(
            """
            INSERT INTO goal_steps
                (step_id, goal_id, title, description, due_date, status,
                 sort_order, linked_todo_id, linked_event_id,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                step.step_id,
                step.goal_id,
                step.title,
                step.description,
                step.due_date,
                step.status.value,
                step.sort_order,
                step.linked_todo_id,
                step.linked_event_id,
                step.created_at,
                step.updated_at,
            ),
        )
        self.conn.commit()
        logger.debug("Added step: %s to goal %s", step.title, goal_id)
        return step

    def get_step(self, step_id: str) -> GoalStep | None:
        row = self.conn.execute(
            "SELECT * FROM goal_steps WHERE step_id = ?", (step_id,)
        ).fetchone()
        return self._row_to_step(row) if row else None

    def update_step(self, step_id: str, **fields: Any) -> GoalStep | None:
        allowed = {
            "title", "description", "due_date", "status",
            "sort_order", "linked_todo_id", "linked_event_id",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_step(step_id)

        if "status" in updates and isinstance(updates["status"], StepStatus):
            updates["status"] = updates["status"].value

        updates["updated_at"] = _now_iso()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [step_id]

        self.conn.execute(
            f"UPDATE goal_steps SET {set_clause} WHERE step_id = ?", values
        )
        self.conn.commit()
        return self.get_step(step_id)

    def complete_step(self, step_id: str) -> GoalStep | None:
        return self.update_step(step_id, status=StepStatus.COMPLETED)

    def delete_step(self, step_id: str) -> bool:
        cursor = self.conn.execute(
            "DELETE FROM goal_steps WHERE step_id = ?", (step_id,)
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def get_steps_for_goal(self, goal_id: str) -> list[GoalStep]:
        rows = self.conn.execute(
            "SELECT * FROM goal_steps WHERE goal_id = ? ORDER BY sort_order",
            (goal_id,),
        ).fetchall()
        return [self._row_to_step(r) for r in rows]

    # -- Progress computation -----------------------------------------------

    def goal_progress(self, goal_id: str) -> float:
        """Return 0.0–1.0 progress for a goal based on completed steps."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS done "
            "FROM goal_steps WHERE goal_id = ?",
            (goal_id,),
        ).fetchone()
        if not row or row["total"] == 0:
            return 0.0
        return row["done"] / row["total"]

    # -- Dashboard queries --------------------------------------------------

    def steps_due_today(self) -> list[GoalStep]:
        """Return goal steps due today (across all active goals)."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = self.conn.execute(
            """
            SELECT gs.* FROM goal_steps gs
            JOIN goals g ON gs.goal_id = g.goal_id
            WHERE g.status = 'active'
              AND gs.status NOT IN ('completed', 'skipped')
              AND gs.due_date IS NOT NULL
              AND gs.due_date <= ?
            ORDER BY gs.due_date ASC
            """,
            (today + "T23:59:59",),
        ).fetchall()
        return [self._row_to_step(r) for r in rows]

    def steps_due_soon(self, *, days: int = 30) -> list[GoalStep]:
        """Return goal steps due within the next N days."""
        cutoff = datetime.now(timezone.utc).replace(
            hour=23, minute=59, second=59
        )
        from datetime import timedelta
        cutoff = (cutoff + timedelta(days=days)).isoformat()
        today = datetime.now(timezone.utc).isoformat()

        rows = self.conn.execute(
            """
            SELECT gs.* FROM goal_steps gs
            JOIN goals g ON gs.goal_id = g.goal_id
            WHERE g.status = 'active'
              AND gs.status NOT IN ('completed', 'skipped')
              AND gs.due_date IS NOT NULL
              AND gs.due_date > ?
              AND gs.due_date <= ?
            ORDER BY gs.due_date ASC
            """,
            (today, cutoff),
        ).fetchall()
        return [self._row_to_step(r) for r in rows]

    def active_goals_with_steps(self) -> list[tuple[Goal, list[GoalStep], float]]:
        """Return all active goals with their steps and progress.

        Returns a list of (goal, steps, progress) tuples ordered by
        target_date (goals without a target date come last).
        """
        goals = self.list_goals(status=GoalStatus.ACTIVE)
        result = []
        for goal in goals:
            steps = self.get_steps_for_goal(goal.goal_id)
            progress = self.goal_progress(goal.goal_id)
            result.append((goal, steps, progress))
        return result

    # -- Internal -----------------------------------------------------------

    @staticmethod
    def _row_to_goal(row: sqlite3.Row) -> Goal:
        tags_raw = row["tags"]
        try:
            tags = tuple(json.loads(tags_raw)) if tags_raw else ()
        except (json.JSONDecodeError, TypeError):
            tags = ()

        try:
            status = GoalStatus(row["status"])
        except (ValueError, TypeError):
            status = GoalStatus.ACTIVE

        return Goal(
            goal_id=row["goal_id"],
            title=row["title"],
            description=row["description"] or "",
            target_date=row["target_date"],
            status=status,
            tags=tags,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_step(row: sqlite3.Row) -> GoalStep:
        try:
            status = StepStatus(row["status"])
        except (ValueError, TypeError):
            status = StepStatus.PENDING

        return GoalStep(
            step_id=row["step_id"],
            goal_id=row["goal_id"],
            title=row["title"],
            description=row["description"] or "",
            due_date=row["due_date"],
            status=status,
            sort_order=row["sort_order"],
            linked_todo_id=row["linked_todo_id"],
            linked_event_id=row["linked_event_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
