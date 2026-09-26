"""
SQLite-backed todo store.

Provides CRUD operations, filtering, and search for :class:`TodoItem`
instances.  The store owns its own SQLite connection and creates the
``todos`` table on first use.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.core.store_events import ChangeTracked

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TodoStore(ChangeTracked):
    """Persistent store for user-facing to-do items backed by SQLite.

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

    def __enter__(self) -> TodoStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- schema -------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS todos (
                todo_id         TEXT PRIMARY KEY,
                title           TEXT NOT NULL,
                description     TEXT DEFAULT '',
                priority        TEXT DEFAULT 'medium',
                status          TEXT DEFAULT 'open',
                due_date        TEXT,
                due_date_all_day INTEGER DEFAULT 1,
                tags            TEXT DEFAULT '[]',
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                completed_at    TEXT,
                external_id     TEXT,
                external_source TEXT,
                scope           TEXT NOT NULL DEFAULT 'user',
                target_list     TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_todos_due
                ON todos(due_date);
            CREATE INDEX IF NOT EXISTS idx_todos_status
                ON todos(status);
            CREATE INDEX IF NOT EXISTS idx_todos_priority
                ON todos(priority);

            -- Pending provider deletions.  A row is written here whenever a
            -- todo that lives in an external provider (Google Tasks,
            -- Microsoft To-Do, ...) is deleted locally, so the sync
            -- services can propagate the deletion upstream.
            CREATE TABLE IF NOT EXISTS todo_tombstones (
                todo_id         TEXT PRIMARY KEY,
                external_id     TEXT NOT NULL,
                external_source TEXT NOT NULL,
                deleted_at      TEXT NOT NULL
            );
            """
        )
        self.conn.commit()
        # Migrate databases created before scope/target_list existed
        for ddl in (
            "ALTER TABLE todos ADD COLUMN scope TEXT NOT NULL DEFAULT 'user'",
            "ALTER TABLE todos ADD COLUMN target_list TEXT",
        ):
            try:
                self.conn.execute(ddl)
                self.conn.commit()
            except sqlite3.OperationalError:
                pass  # column already exists

    # -- CRUD ---------------------------------------------------------------

    def create(
        self,
        title: str,
        *,
        description: str = "",
        priority: TodoPriority = TodoPriority.MEDIUM,
        status: TodoStatus = TodoStatus.OPEN,
        due_date: str | None = None,
        due_date_all_day: bool = True,
        tags: tuple[str, ...] = (),
        external_id: str | None = None,
        external_source: str | None = None,
        scope: str = "user",
        target_list: str | None = None,
    ) -> TodoItem:
        """Create and persist a new todo item.

        Returns the created :class:`TodoItem`.
        """
        now = _now_iso()
        todo_id = f"todo_{uuid.uuid4().hex[:12]}"
        item = TodoItem(
            todo_id=todo_id,
            title=title,
            description=description,
            priority=priority,
            status=status,
            due_date=due_date,
            due_date_all_day=due_date_all_day,
            tags=tags,
            created_at=now,
            updated_at=now,
            external_id=external_id,
            external_source=external_source,
            scope=scope,
            target_list=target_list,
        )
        self.conn.execute(
            """
            INSERT INTO todos
                (todo_id, title, description, priority, status, due_date,
                 due_date_all_day, tags, created_at, updated_at, completed_at,
                 external_id, external_source, scope, target_list)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.todo_id,
                item.title,
                item.description,
                item.priority.value,
                item.status.value,
                item.due_date,
                int(item.due_date_all_day),
                json.dumps(list(item.tags)),
                item.created_at,
                item.updated_at,
                item.completed_at,
                item.external_id,
                item.external_source,
                item.scope,
                item.target_list,
            ),
        )
        self.conn.commit()
        self._bump()
        logger.debug("Created todo: %s (%s)", item.title, todo_id)
        return item

    def get(self, todo_id: str) -> TodoItem | None:
        """Return a single todo by ID, or ``None``."""
        row = self.conn.execute(
            "SELECT * FROM todos WHERE todo_id = ?", (todo_id,)
        ).fetchone()
        return self._row_to_item(row) if row else None

    def update(self, todo_id: str, **fields: Any) -> TodoItem | None:
        """Update one or more fields on an existing todo.

        Returns the updated item, or ``None`` if not found.
        """
        allowed = {
            "title", "description", "priority", "status", "due_date",
            "due_date_all_day", "tags", "completed_at",
            "external_id", "external_source", "scope", "target_list",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get(todo_id)

        # Normalise special fields
        if "tags" in updates and isinstance(updates["tags"], (list, tuple)):
            updates["tags"] = json.dumps(list(updates["tags"]))
        if "due_date_all_day" in updates:
            updates["due_date_all_day"] = int(updates["due_date_all_day"])
        if "priority" in updates and isinstance(updates["priority"], TodoPriority):
            updates["priority"] = updates["priority"].value
        if "status" in updates and isinstance(updates["status"], TodoStatus):
            updates["status"] = updates["status"].value

        updates["updated_at"] = _now_iso()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [todo_id]

        self.conn.execute(
            f"UPDATE todos SET {set_clause} WHERE todo_id = ?", values
        )
        self.conn.commit()
        self._bump()
        return self.get(todo_id)

    def delete(self, todo_id: str, *, tombstone: bool = True) -> bool:
        """Delete a todo by ID.  Returns ``True`` if a row was removed.

        Parameters
        ----------
        tombstone:
            When ``True`` (default) and the todo is synced with an external
            provider (it carries an ``external_id``), a tombstone is recorded
            so the matching sync service can delete it upstream too.
            Pass ``False`` when the deletion originated upstream — the
            provider already knows and must not be told again.
        """
        row = self.conn.execute(
            "SELECT external_id, external_source FROM todos WHERE todo_id = ?",
            (todo_id,),
        ).fetchone()

        if (
            tombstone
            and row is not None
            and row["external_id"]
            and row["external_source"]
            and row["external_source"] != "internal"
        ):
            self.conn.execute(
                """
                INSERT OR REPLACE INTO todo_tombstones
                    (todo_id, external_id, external_source, deleted_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    todo_id,
                    row["external_id"],
                    row["external_source"],
                    _now_iso(),
                ),
            )

        cursor = self.conn.execute(
            "DELETE FROM todos WHERE todo_id = ?", (todo_id,)
        )
        self.conn.commit()
        self._bump()
        return cursor.rowcount > 0

    def complete(self, todo_id: str) -> TodoItem | None:
        """Mark a todo as completed.

        Sets ``status`` to ``COMPLETED`` and records ``completed_at``.
        Returns the updated item, or ``None`` if not found.
        """
        return self.update(
            todo_id,
            status=TodoStatus.COMPLETED,
            completed_at=_now_iso(),
        )

    # -- queries ------------------------------------------------------------

    def list(
        self,
        *,
        status: TodoStatus | None = None,
        priority: TodoPriority | None = None,
        due_before: str | None = None,
        due_after: str | None = None,
        tags: list[str] | None = None,
        include_completed: bool = False,
        limit: int = 100,
    ) -> list[TodoItem]:
        """Return todos matching the given filters.

        Parameters are all optional; omitted filters are not applied.
        By default completed and cancelled todos are excluded — pass
        ``include_completed=True`` to include them.
        """
        clauses: list[str] = []
        params: list[Any] = []

        if status:
            clauses.append("status = ?")
            params.append(status.value)
        else:
            # Exclude terminal states by default
            if not include_completed:
                clauses.append("status NOT IN (?, ?)")
                params.append(TodoStatus.COMPLETED.value)
                params.append(TodoStatus.CANCELLED.value)
        if priority:
            clauses.append("priority = ?")
            params.append(priority.value)
        if due_before:
            clauses.append("due_date IS NOT NULL AND due_date <= ?")
            params.append(due_before)
        if due_after:
            clauses.append("due_date IS NOT NULL AND due_date >= ?")
            params.append(due_after)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)

        rows = self.conn.execute(
            f"SELECT * FROM todos{where} ORDER BY "
            "CASE priority "
            "  WHEN 'urgent' THEN 0 "
            "  WHEN 'high' THEN 1 "
            "  WHEN 'medium' THEN 2 "
            "  WHEN 'low' THEN 3 "
            "END, "
            "due_date ASC NULLS LAST "
            "LIMIT ?",
            params,
        ).fetchall()

        items = [self._row_to_item(r) for r in rows]

        # Post-filter by tags (JSON array search is awkward in SQLite)
        if tags:
            tag_set = set(tags)
            items = [i for i in items if tag_set.intersection(i.tags)]

        return items

    def open_todos(self, *, limit: int = 50) -> list[TodoItem]:
        """Return all open (non-completed, non-cancelled) todos."""
        return self.list(status=TodoStatus.OPEN, limit=limit)

    def overdue(self) -> list[TodoItem]:
        """Return open todos whose due date has passed."""
        now_str = datetime.now(timezone.utc).isoformat()
        return [
            item
            for item in self.list(
                status=TodoStatus.OPEN, due_before=now_str, limit=200
            )
            if item.is_overdue
        ]

    def find_by_external_id(
        self, external_id: str, external_source: str
    ) -> TodoItem | None:
        """Return a todo matching the given external provider ID.

        Parameters
        ----------
        external_id:
            The ID from the external provider (e.g. Google Tasks task ID).
        external_source:
            The provider name (e.g. ``"google_tasks"``).
        """
        row = self.conn.execute(
            "SELECT * FROM todos WHERE external_id = ? AND external_source = ?",
            (external_id, external_source),
        ).fetchone()
        return self._row_to_item(row) if row else None

    def upsert_by_external_id(
        self,
        external_id: str,
        external_source: str,
        **fields: Any,
    ) -> TodoItem:
        """Create or update a todo by its external provider ID.

        If a todo with the given ``external_id`` and ``external_source``
        already exists, it is updated.  Otherwise a new item is created.

        Returns the created or updated :class:`TodoItem`.
        """
        existing = self.find_by_external_id(external_id, external_source)
        if existing:
            return self.update(existing.todo_id, **fields) or existing
        return self.create(
            external_id=external_id,
            external_source=external_source,
            **fields,
        )

    def list_by_external_source(
        self, external_source: str, *, limit: int = 500
    ) -> list[TodoItem]:
        """Return all todos synced from a given external source."""
        clauses = ["external_source = ?"]
        params: list[Any] = [external_source, limit]
        rows = self.conn.execute(
            "SELECT * FROM todos WHERE external_source = ? ORDER BY created_at LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def list_pending_push(self, *, limit: int = 500) -> list[TodoItem]:
        """Return local, user-scoped todos not yet mirrored to a provider.

        These are the rows a sync push must flush: ``scope='user'``
        (system items never leave SQLite) and no provider owns them yet
        (``external_id`` unset, ``external_source`` NULL/``"internal"``).
        """
        rows = self.conn.execute(
            """
            SELECT * FROM todos
            WHERE scope = 'user'
              AND external_id IS NULL
              AND (external_source IS NULL OR external_source = 'internal')
            ORDER BY created_at
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def list_tombstones(
        self, external_source: str | None = None
    ) -> list[dict[str, str]]:
        """Return pending upstream deletions recorded by :meth:`delete`.

        Each entry is ``{"todo_id", "external_id", "external_source",
        "deleted_at"}``.  Optionally filtered by provider.
        """
        query = (
            "SELECT todo_id, external_id, external_source, deleted_at "
            "FROM todo_tombstones"
        )
        params: tuple[Any, ...] = ()
        if external_source:
            query += " WHERE external_source = ?"
            params = (external_source,)
        rows = self.conn.execute(query + " ORDER BY deleted_at", params).fetchall()
        return [dict(r) for r in rows]

    def drop_tombstone(self, todo_id: str) -> None:
        """Forget a pending deletion once the provider confirmed it."""
        self.conn.execute(
            "DELETE FROM todo_tombstones WHERE todo_id = ?", (todo_id,)
        )
        self.conn.commit()

    def search(self, query: str, *, limit: int = 20) -> list[TodoItem]:
        """Simple keyword search across title and description."""
        pattern = f"%{query}%"
        rows = self.conn.execute(
            """
            SELECT * FROM todos
            WHERE title LIKE ? OR description LIKE ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (pattern, pattern, limit),
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def count(self) -> int:
        """Return total number of todos."""
        row = self.conn.execute("SELECT COUNT(*) FROM todos").fetchone()
        return row[0] if row else 0

    def count_by_status(self) -> dict[str, int]:
        """Return a ``{status: count}`` breakdown."""
        rows = self.conn.execute(
            "SELECT status, COUNT(*) as cnt FROM todos GROUP BY status"
        ).fetchall()
        return {row["status"]: row["cnt"] for row in rows}

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> TodoItem:
        """Convert a database row to a :class:`TodoItem`."""
        tags_raw = row["tags"]
        try:
            tags = tuple(json.loads(tags_raw)) if tags_raw else ()
        except (json.JSONDecodeError, TypeError):
            tags = ()

        try:
            priority = TodoPriority(row["priority"])
        except (ValueError, TypeError):
            priority = TodoPriority.MEDIUM

        try:
            status = TodoStatus(row["status"])
        except (ValueError, TypeError):
            status = TodoStatus.OPEN

        return TodoItem(
            todo_id=row["todo_id"],
            title=row["title"],
            description=row["description"] or "",
            priority=priority,
            status=status,
            due_date=row["due_date"],
            due_date_all_day=bool(row["due_date_all_day"]),
            tags=tags,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
            external_id=row["external_id"],
            external_source=row["external_source"],
            scope=row["scope"] if "scope" in row.keys() else "user",
            target_list=(
                row["target_list"] if "target_list" in row.keys() else None
            ),
        )
