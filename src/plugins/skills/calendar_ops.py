"""
Calendar Operations Skill — LLM tool-calling interface for calendar events.

Exposes list, search, create, update, and delete operations to the LLM
through the standard :class:`SkillPlugin` interface.

The LLM can invoke any action via a single ``execute()`` call:

.. code-block:: json

    {
        "action": "create",
        "summary": "Team standup",
        "start_time": "2026-09-12T10:00:00",
        "end_time": "2026-09-12T10:30:00"
    }

Context provider
----------------
When the ``ActionClassifier`` lists ``calendar_ops`` as a context source,
:meth:`get_context` queries the store for upcoming events and returns them
as :class:`Evidence` items the synthesis LLM can cite.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from src.core.contracts import (
    Evidence,
    EvidenceType,
    SkillCapability,
    SkillSchema,
)
from src.plugins.skills.base import SkillPlugin
from src.stores.calendar_store import CalendarStore

logger = logging.getLogger(__name__)


class CalendarOpsSkill(SkillPlugin):
    """LLM-callable skill for calendar event management.

    Parameters
    ----------
    store:
        A :class:`CalendarStore` instance for persistence.
    """

    def __init__(self, store: CalendarStore) -> None:
        self._store = store

    # -- SkillPlugin interface ----------------------------------------------

    @property
    def name(self) -> str:
        return "calendar_ops"

    @property
    def description(self) -> str:
        return (
            "List, search, create, update, or delete calendar events. "
            "Actions: list, search, create, update, delete."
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
                        "enum": ["list", "search", "create", "update", "delete"],
                        "description": "The operation to perform",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Event title (for create/update)",
                    },
                    "start_time": {
                        "type": "string",
                        "description": (
                            "ISO datetime for event start (for create/update). "
                            "Examples: '2026-09-12T14:00:00', '2026-12-25' for all-day"
                        ),
                    },
                    "end_time": {
                        "type": "string",
                        "description": "ISO datetime for event end (for create/update)",
                    },
                    "location": {
                        "type": "string",
                        "description": "Event location (for create/update)",
                    },
                    "all_day": {
                        "type": "boolean",
                        "description": "Whether this is an all-day event (for create)",
                    },
                    "description": {
                        "type": "string",
                        "description": "Event description/notes (for create/update)",
                    },
                    "timezone": {
                        "type": "string",
                        "description": (
                            "IANA timezone name for the event (for create/update). "
                            "Defaults to 'UTC'. Examples: 'America/Los_Angeles', 'Asia/Karachi'"
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["user", "system"],
                        "description": (
                            "'user' (default) = an event for the person's calendar — "
                            "it syncs to Google/Microsoft. "
                            "'system' = an internal app trigger/prompt — it stays "
                            "local and runs automatically at its start time."
                        ),
                    },
                    "trigger": {
                        "type": "object",
                        "description": (
                            "For scope='system' only: JSON action run when the event "
                            "fires, e.g. "
                            "{\"kind\":\"skill\",\"skill\":\"todo_ops\","
                            "\"params\":{\"action\":\"create\",\"title\":\"Butter\","
                            "\"scope\":\"user\",\"target_list\":\"Shopping\"}} "
                            "or {\"kind\":\"log\",\"message\":\"...\"}"
                        ),
                    },
                    "event_id": {
                        "type": "string",
                        "description": "Event ID (required for update/delete)",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search keyword (for search/list)",
                    },
                    "date_range": {
                        "type": "string",
                        "description": (
                            "Date range filter for list: 'today', 'tomorrow', "
                            "'week', 'month', or ISO dates like '2026-09-01/2026-09-30'"
                        ),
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
        }
        handler = handlers.get(action)
        if handler is None:
            return {"error": f"Unknown action: {action}", "success": False}
        try:
            return handler(**kwargs)
        except Exception as exc:
            logger.error("CalendarOpsSkill.%s failed: %s", action, exc)
            return {"error": str(exc), "success": False}

    def get_context(self, query: str) -> list[Evidence] | None:
        """Supply upcoming calendar events as evidence for the synthesis LLM.

        Returns events from today through the next 7 days, formatted as
        :class:`Evidence` with stable citation IDs.
        """
        from src.clock import now as _clock_now
        now = _clock_now()
        start = now.isoformat()
        end = (now + timedelta(days=7)).isoformat()

        events = self._store.list_range(start, end)
        if not events:
            return None

        evidence: list[Evidence] = []
        for evt in events:
            # Build a stable, human-readable evidence_id
            date_part = evt.start_time[:10] if evt.start_time else "unknown"
            slug = evt.summary.lower().replace(" ", "_")[:30]
            eid = f"cal:{date_part}:{slug}"

            time_str = ""
            if not evt.all_day and evt.start_time:
                try:
                    from src.stores.calendar_store import utc_to_tz
                    disp = utc_to_tz(evt.start_time, evt.timezone or "UTC")
                    # Extract just the time portion
                    if " " in disp:
                        time_str = " at " + disp.split(" ")[1][:5]
                except (ValueError, TypeError):
                    pass

            content = f"{evt.summary} — {date_part}{time_str}"
            if evt.location:
                content += f" @ {evt.location}"

            evidence.append(Evidence(
                evidence_id=eid,
                content=content,
                source_path="calendar",
                source_title=evt.summary,
                evidence_type=EvidenceType.SKILL,
                metadata={"event_id": evt.event_id},
            ))
        return evidence

    def get_capabilities(self) -> SkillCapability:
        return SkillCapability(
            skill_name=self.name,
            provides_context=True,
            has_side_effects=True,
            context_description="Upcoming calendar events and appointments",
        )

    # -- plugin-first execution (Tier 2) -----------------------------------

    def execute_from_query(
        self,
        query: str,
        context: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Extract calendar parameters from a natural-language query.

        Uses the analysis model with a calendar-specific prompt that
        includes today's date so relative references like "tomorrow"
        are resolved correctly.
        """
        from src.clock import now as _clock_now
        today = _clock_now().strftime("%Y-%m-%d")

        extraction_prompt = (
            f"Today's date is {today}.\n\n"
            f"Extract structured parameters from this user query for a calendar operation.\n\n"
            f"User query: \"{query}\"\n\n"
            f"Respond with JSON only. Required fields:\n"
            f"- action: one of \"list\", \"search\", \"create\", \"update\", \"delete\"\n"
            f"- summary: event title extracted from the query (for create/update)\n"
            f"- start_time: ISO datetime like \"{today}T14:00:00\" (for create/update). "
            f"Resolve relative dates using today's date.\n"
            f"- end_time: ISO datetime (optional, defaults to 1 hour after start)\n"
            f"- location: event location (optional)\n"
            f"- all_day: true/false (optional, defaults to false)\n"
            f"- description: event notes (optional)\n"
            f"- date_range: \"today\", \"tomorrow\", \"week\", \"month\" (for list)\n\n"
            f"Examples:\n"
            f'User: "Create a meeting tomorrow at 2pm called Team Standup"\n'
            f'{{"action": "create", "summary": "Team Standup", "start_time": "{today}T14:00:00"}}\n\n'
            f'User: "What\'s on my calendar this week?"\n'
            f'{{"action": "list", "date_range": "week"}}\n\n'
            f'User: "Create a calendar event to clean the oven tomorrow at 2pm"\n'
            f'{{"action": "create", "summary": "Clean Oven", "start_time": "{today}T14:00:00"}}\n\n'
            f"Respond with JSON only:"
        )

        try:
            from src.llm.llmrequest import ChatAgent
            agent = ChatAgent(provider="ollama", model="mistral")
            response, _ = agent.run(extraction_prompt, temperature=0.1)
            import json
            params = json.loads(response)
            if isinstance(params, dict) and params.get("action"):
                logger.info("CalendarOpsSkill: extracted params: %s", params)
                return self.execute(**params)
        except Exception as exc:
            logger.warning("CalendarOpsSkill: extraction failed: %s", exc)

        return self.execute(action="list")

    # -- action handlers ---------------------------------------------------

    def _handle_list(
        self,
        query: str = "",
        date_range: str = "week",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """List events, optionally filtered by date range."""
        from src.clock import now as _clock_now
        now = _clock_now()
        start, end = self._parse_date_range(date_range, now)

        events = self._store.list_range(start, end)
        return {
            "success": True,
            "count": len(events),
            "events": [self._event_summary(e) for e in events],
        }

    def _handle_search(self, query: str = "", **kwargs: Any) -> dict[str, Any]:
        """Keyword search across events."""
        if not query:
            return {"error": "query is required for search", "success": False}
        events = self._store.search(query)
        return {
            "success": True,
            "count": len(events),
            "events": [self._event_summary(e) for e in events],
        }

    def _handle_create(
        self,
        summary: str = "",
        start_time: str = "",
        end_time: str = "",
        location: str = "",
        description: str = "",
        all_day: bool = False,
        timezone: str = "UTC",
        scope: str = "user",
        trigger: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Create a new calendar event (``scope='user'``) or system trigger."""
        if not summary:
            return {"error": "summary is required for create", "success": False}
        if not start_time:
            return {"error": "start_time is required for create", "success": False}
        if scope not in ("user", "system"):
            return {"error": "scope must be 'user' or 'system'", "success": False}
        if trigger and scope != "system":
            return {
                "error": "trigger only applies to scope='system' events",
                "success": False,
            }
        if not end_time:
            # Default: 1 hour after start for timed events, next day for all-day
            end_time = self._auto_end_time(start_time, all_day)

        action_json = None
        if trigger:
            try:
                action_json = trigger if isinstance(trigger, str) else json.dumps(trigger)
            except (TypeError, ValueError) as exc:
                return {"error": f"trigger must be JSON-serialisable: {exc}", "success": False}

        event = self._store.create(
            summary=summary,
            start_time=start_time,
            end_time=end_time,
            location=location,
            description=description,
            all_day=all_day,
            timezone=timezone,
            scope=scope,
            action=action_json,
        )
        return {
            "success": True,
            "event_id": event.event_id,
            "summary": event.summary,
            "start_time": event.start_time,
            "end_time": event.end_time,
            "timezone": event.timezone,
            "scope": event.scope,
        }

    def _handle_update(self, event_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Update an existing event."""
        if not event_id:
            return {"error": "event_id is required for update", "success": False}
        # Filter to allowed fields
        allowed = {"summary", "start_time", "end_time", "location", "description", "all_day"}
        fields = {k: v for k, v in kwargs.items() if k in allowed and k != "action"}
        if not fields:
            return {"error": "no valid fields to update", "success": False}

        updated = self._store.update(event_id, **fields)
        if updated is None:
            return {"error": f"Event {event_id} not found", "success": False}
        return {
            "success": True,
            "event_id": updated.event_id,
            "summary": updated.summary,
            "start_time": updated.start_time,
        }

    def _handle_delete(self, event_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Delete an event."""
        if not event_id:
            return {"error": "event_id is required for delete", "success": False}
        deleted = self._store.delete(event_id)
        if not deleted:
            return {"error": f"Event {event_id} not found", "success": False}
        return {"success": True, "deleted": event_id}

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _event_summary(evt: Any) -> dict[str, Any]:
        return {
            "event_id": evt.event_id,
            "summary": evt.summary,
            "start_time": evt.start_time,
            "end_time": evt.end_time,
            "location": evt.location or "",
            "all_day": evt.all_day,
        }

    @staticmethod
    def _parse_date_range(
        range_str: str, now: datetime
    ) -> tuple[str, str]:
        """Parse a human-readable date range into ISO start/end strings."""
        range_str = range_str.lower().strip()
        if range_str == "today":
            day = now.strftime("%Y-%m-%d")
            return f"{day}T00:00:00", f"{day}T23:59:59"
        if range_str == "tomorrow":
            day = (now + timedelta(days=1)).strftime("%Y-%m-%d")
            return f"{day}T00:00:00", f"{day}T23:59:59"
        if range_str == "week":
            return now.isoformat(), (now + timedelta(days=7)).isoformat()
        if range_str == "month":
            return now.isoformat(), (now + timedelta(days=30)).isoformat()
        # Try explicit range like "2026-09-01/2026-09-30"
        if "/" in range_str:
            parts = range_str.split("/", 1)
            return parts[0], parts[1]
        # Default: next 7 days
        return now.isoformat(), (now + timedelta(days=7)).isoformat()

    @staticmethod
    def _auto_end_time(start_time: str, all_day: bool) -> str:
        """Infer an end time when the caller doesn't provide one."""
        try:
            dt = datetime.fromisoformat(start_time)
            if all_day:
                # All-day: end = start + 1 day
                return (dt + timedelta(days=1)).isoformat()
            # Timed event: end = start + 1 hour
            return (dt + timedelta(hours=1)).isoformat()
        except (ValueError, TypeError):
            return start_time
