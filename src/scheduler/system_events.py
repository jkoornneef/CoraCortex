"""System events: ``scope='system'`` calendar rows that drive the app.

A system event is an internal control item — a prompt, a trigger, a
scheduled internal step.  It never reaches Google/Microsoft (the push
predicate and the tombstone guard both exclude ``scope='system'``), it is
authored by the LLM through ``calendar_ops`` and executed here.

Lifecycle (agreed behaviour):

* **One-shot** — a fired event gets ``fired_at`` set and is then hidden
  from every calendar query (``CalendarStore.list_range`` / ``search``).
* **Catch-up after downtime** — "due" simply means *unfired and started*,
  so anything missed while the app was down is still pending and fires on
  the next tick.  ``main`` schedules the first tick at startup, which is
  the downtime catch-up run.

Action payload (``calendar_events.action`` JSON)::

    {"kind": "skill", "skill": "todo_ops",
     "params": {"action": "create", "title": "Butter", "scope": "user"}}
    {"kind": "log", "message": "remind me"}
    {"skill": "todo_ops", "params": {...}}     # kind inferred from "skill"

``kind == "skill"`` resolves through :meth:`AppRegistry.get_skill`; a
result with ``success: False`` counts as a failure so the event stays
unfired and is retried on the next tick.

If the resource lock reports the user is chatting, the tick backs off
instead of firing — background work yields to the person, matching the
other scheduled jobs.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.core.shutdown import is_shutdown_requested

logger = logging.getLogger(__name__)

# Default tick cadence — app.yaml ``background_sync.system_event_tick_seconds``
# (BackgroundSyncConfig) overrides this at scheduling time; see
# main._init_local_sync.  One minute keeps a prompt firing close to its
# scheduled time without hammering the store.
TICK_SECONDS = 60


class SystemEventRunner:
    """Fires due ``scope='system'`` calendar events."""

    def __init__(
        self,
        calendar_store: Any,
        *,
        registry: Any = None,
        resource_lock: Any = None,
    ) -> None:
        self._store = calendar_store
        self._registry = registry
        self._lock = resource_lock

    # -- scheduled entry points ---------------------------------------------

    def tick(self) -> dict[str, int]:
        """Fire every due system event.  Returns ``{"fired", "errors"}``."""
        stats = {"fired": 0, "errors": 0}
        if is_shutdown_requested():
            return stats

        due = self._store.system_due()
        if not due:
            return stats

        for event in due:
            if is_shutdown_requested():
                break
            if not self._acquire():
                # User is chatting — leave everything unfired and retry next tick.
                logger.debug("System events paused — user is active")
                break

            try:
                self._fire(event)
            except Exception as exc:
                # Leave unfired so the next tick retries; a poison event
                # shows up as a repeating warning rather than vanishing.
                logger.warning(
                    "System event %s (%s) failed: %s",
                    event.event_id,
                    event.summary,
                    exc,
                )
                stats["errors"] += 1
            else:
                if self._store.mark_fired(event.event_id):
                    stats["fired"] += 1
                logger.info("System event fired: %s [%s]", event.summary, event.event_id)
            finally:
                self._release()

        if stats["fired"] or stats["errors"]:
            logger.info(
                "System events: %d fired, %d failed", stats["fired"], stats["errors"]
            )
        return stats

    # -- execution -----------------------------------------------------------

    def _fire(self, event: Any) -> None:
        """Run one system event's action.  Raises on failure."""
        raw = (event.action or "").strip()
        action: Any = json.loads(raw) if raw else {}
        if isinstance(action, str):  # action was a bare JSON string
            action = {"kind": "log", "message": action}
        if not isinstance(action, dict):
            raise ValueError(f"action must be a JSON object, got {type(action).__name__}")

        kind = action.get("kind") or ("skill" if "skill" in action else "log")

        if kind == "log":
            logger.info(
                "System event %s: %s",
                event.summary,
                action.get("message", event.summary),
            )
            return

        if kind == "skill":
            name = action.get("skill")
            if not name:
                raise ValueError("skill action requires a 'skill' name")
            if self._registry is None:
                raise RuntimeError("no skill registry injected")
            skill = self._registry.get_skill(name)
            if skill is None:
                raise ValueError(f"unknown skill: {name!r}")
            params = dict(action.get("params") or {})
            result = skill.execute(**params)
            if isinstance(result, dict) and result.get("success") is False:
                raise RuntimeError(result.get("error") or f"skill {name} reported failure")
            return

        raise ValueError(f"unknown system event action kind: {kind!r}")

    # -- resource lock -------------------------------------------------------

    def _acquire(self) -> bool:
        if self._lock is None:
            return True
        try:
            return bool(self._lock.acquire(task_id="system_events", timeout=5.0))
        except Exception:  # pragma: no cover - lock must never block the tick
            return True

    def _release(self) -> None:
        if self._lock is None:
            return
        try:
            self._lock.release(task_id="system_events")
        except Exception:  # pragma: no cover
            pass
