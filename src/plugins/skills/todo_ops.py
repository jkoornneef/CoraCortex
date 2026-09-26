"""
Todo Operations Skill — LLM tool-calling interface for to-do items.

Exposes list, search, create, update, delete, and complete operations to
the LLM through the standard :class:`SkillPlugin` interface.

The LLM can invoke any action via a single ``execute()`` call:

.. code-block:: json

    {
        "action": "create",
        "title": "Buy groceries",
        "priority": "medium",
        "due_date": "2026-09-12"
    }

Context provider
----------------
When the ``ActionClassifier`` lists ``todo_ops`` as a context source,
:meth:`get_context` queries the store for open todos due within the next
7 days and returns them as :class:`Evidence` items the synthesis LLM can
cite.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from src.core.contracts import (
    Evidence,
    EvidenceType,
    SkillCapability,
    SkillSchema,
    TodoPriority,
    TodoStatus,
)
from src.plugins.skills.base import SkillPlugin
from src.stores.todo_store import TodoStore

logger = logging.getLogger(__name__)


class TodoOpsSkill(SkillPlugin):
    """LLM-callable skill for to-do item management.

    Parameters
    ----------
    store:
        A :class:`TodoStore` instance for persistence.
    """

    def __init__(self, store: TodoStore) -> None:
        self._store = store

    # -- SkillPlugin interface ----------------------------------------------

    @property
    def name(self) -> str:
        return "todo_ops"

    @property
    def description(self) -> str:
        return (
            "List, search, create, update, delete, or complete to-do items. "
            "Actions: list, search, create, update, delete, complete."
        )

    def get_tool_schema(self) -> SkillSchema:
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "search", "create", "update", "delete", "complete"],
                        "description": "The operation to perform",
                    },
                    "title": {
                        "type": "string",
                        "description": "Todo title (for create/update)",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description (for create/update)",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Priority level (for create/update)",
                    },
                    "due_date": {
                        "type": "string",
                        "description": (
                            "ISO date or datetime for when the todo is due. "
                            "Examples: '2026-09-12', '2026-09-12T14:00:00'"
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["user", "system"],
                        "description": (
                            "'user' (default) = a todo for the person — it syncs to "
                            "their provider task list. 'system' = an internal "
                            "app-reminder that never syncs."
                        ),
                    },
                    "target_list": {
                        "type": "string",
                        "description": (
                            "Provider task list to file this todo under (for "
                            "create/update), e.g. 'Shopping' or 'Trip'. The sync "
                            "finds that list on Google or Microsoft (creating it "
                            "if no provider has it)."
                        ),
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags for categorisation (for create/update)",
                    },
                    "todo_id": {
                        "type": "string",
                        "description": "Todo ID (required for update/delete/complete)",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search keyword (for search/list)",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["open", "in_progress", "completed", "cancelled"],
                        "description": "Filter by status (for list)",
                    },
                    "due_before": {
                        "type": "string",
                        "description": "ISO date — only return todos due before this date (for list)",
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, action: str = "list", **kwargs: Any) -> dict[str, Any]:
        """Dispatch to the appropriate action handler."""
        handlers = {
            "list": self._handle_list,
            "search": self._handle_search,
            "create": self._handle_create,
            "update": self._handle_update,
            "delete": self._handle_delete,
            "complete": self._handle_complete,
        }
        handler = handlers.get(action)
        if handler is None:
            return {"error": f"Unknown action: {action}", "success": False}
        try:
            return handler(**kwargs)
        except Exception as exc:
            logger.error("TodoOpsSkill.%s failed: %s", action, exc)
            return {"error": str(exc), "success": False}

    def get_context(self, query: str) -> list[Evidence] | None:
        """Supply open todos due within the next 7 days as evidence.

        Returns :class:`Evidence` items with stable citation IDs so the
        synthesis LLM can reference specific todos.
        """
        now = datetime.now(timezone.utc)
        due_before = (now + timedelta(days=7)).isoformat()

        items = self._store.list(due_before=due_before, limit=20)
        if not items:
            return None

        evidence: list[Evidence] = []
        for item in items:
            due_str = item.due_date[:10] if item.due_date else "no_date"
            slug = item.title.lower().replace(" ", "_")[:30]
            eid = f"todo:{due_str}:{slug}"

            priority_tag = f" [{item.priority.value}]" if item.priority != TodoPriority.MEDIUM else ""
            content = f"{item.title}{priority_tag}"
            if item.due_date:
                try:
                    dt = datetime.fromisoformat(item.due_date)
                    content += f" — due {dt.strftime('%Y-%m-%d')}"
                except (ValueError, TypeError):
                    pass

            evidence.append(Evidence(
                evidence_id=eid,
                content=content,
                source_path="todos",
                source_title=item.title,
                evidence_type=EvidenceType.SKILL,
                metadata={"todo_id": item.todo_id},
            ))
        return evidence

    def get_capabilities(self) -> SkillCapability:
        return SkillCapability(
            skill_name=self.name,
            provides_context=True,
            has_side_effects=True,
            context_description="Open to-do items and tasks",
        )

    # -- action handlers ---------------------------------------------------

    def _handle_list(
        self,
        status: str = "",
        due_before: str = "",
        query: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """List todos with optional filters."""
        todo_status: TodoStatus | None = None
        if status:
            try:
                todo_status = TodoStatus(status)
            except ValueError:
                return {"error": f"Invalid status: {status}", "success": False}

        items = self._store.list(status=todo_status, due_before=due_before or None)
        return {
            "success": True,
            "count": len(items),
            "todos": [self._todo_summary(t) for t in items],
        }

    def _handle_search(self, query: str = "", **kwargs: Any) -> dict[str, Any]:
        """Keyword search across todos."""
        if not query:
            return {"error": "query is required for search", "success": False}
        items = self._store.search(query)
        return {
            "success": True,
            "count": len(items),
            "todos": [self._todo_summary(t) for t in items],
        }

    def _handle_create(
        self,
        title: str = "",
        description: str = "",
        priority: str = "medium",
        due_date: str = "",
        tags: list[str] | None = None,
        scope: str = "user",
        target_list: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Create a new todo."""
        if not title:
            return {"error": "title is required for create", "success": False}
        if scope not in ("user", "system"):
            return {"error": "scope must be 'user' or 'system'", "success": False}

        try:
            todo_priority = TodoPriority(priority)
        except ValueError:
            todo_priority = TodoPriority.MEDIUM

        item = self._store.create(
            title=title,
            description=description,
            priority=todo_priority,
            due_date=due_date or None,
            tags=tuple(tags) if tags else (),
            scope=scope,
            target_list=(target_list or "").strip() or None,
        )
        return {
            "success": True,
            "todo_id": item.todo_id,
            "title": item.title,
            "priority": item.priority.value,
            "due_date": item.due_date,
            "scope": item.scope,
            "target_list": item.target_list,
        }

    def _handle_update(self, todo_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Update an existing todo."""
        if not todo_id:
            return {"error": "todo_id is required for update", "success": False}
        allowed = {"title", "description", "priority", "due_date", "tags", "scope", "target_list"}
        fields = {k: v for k, v in kwargs.items() if k in allowed and k != "action"}
        # Normalise priority
        if "priority" in fields and isinstance(fields["priority"], str):
            try:
                fields["priority"] = TodoPriority(fields["priority"])
            except ValueError:
                del fields["priority"]
        # Normalise tags
        if "tags" in fields and isinstance(fields["tags"], list):
            fields["tags"] = tuple(fields["tags"])
        if not fields:
            return {"error": "no valid fields to update", "success": False}

        updated = self._store.update(todo_id, **fields)
        if updated is None:
            return {"error": f"Todo {todo_id} not found", "success": False}
        return {
            "success": True,
            "todo_id": updated.todo_id,
            "title": updated.title,
            "priority": updated.priority.value,
        }

    def _handle_delete(self, todo_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Delete a todo."""
        if not todo_id:
            return {"error": "todo_id is required for delete", "success": False}
        deleted = self._store.delete(todo_id)
        if not deleted:
            return {"error": f"Todo {todo_id} not found", "success": False}
        return {"success": True, "deleted": todo_id}

    def _handle_complete(self, todo_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Mark a todo as completed."""
        if not todo_id:
            return {"error": "todo_id is required for complete", "success": False}
        item = self._store.complete(todo_id)
        if item is None:
            return {"error": f"Todo {todo_id} not found", "success": False}
        return {
            "success": True,
            "todo_id": item.todo_id,
            "title": item.title,
            "status": item.status.value,
            "completed_at": item.completed_at,
        }

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _todo_summary(item: Any) -> dict[str, Any]:
        return {
            "todo_id": item.todo_id,
            "title": item.title,
            "priority": item.priority.value,
            "status": item.status.value,
            "due_date": item.due_date or "",
            "tags": list(item.tags),
        }
