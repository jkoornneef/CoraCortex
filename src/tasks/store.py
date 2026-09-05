from __future__ import annotations

import json
import logging
import re
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar
from src.helper.atomic_write import atomic_write_text

_TASK_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
TaskHandler = Callable[[dict[str, Any]], Any]
T = TypeVar("T", bound=TaskHandler)

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    title: str
    handler: str
    parameters: dict[str, Any] = field(default_factory=dict)
    schedule: str | None = None
    enabled: bool = True
    description: str = ""

class TaskStore:
    """Store task definitions as one readable JSON document per task."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.handlers: dict[str, TaskHandler] = {}
        self._initialized = False

    def initialize(self) -> None:
        """Create the task directory and the log file."""
        if self._initialized:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "log.jsonl").touch(exist_ok=True)
        self._initialized = True

    def handler(self, name: str) -> Callable[[T], T]:
        """Decorator to register a task handler."""
        def decorator(func: T) -> T:
            self.register_handler(name, func)
            return func
        return decorator

    def register_handler(self, name: str, handler: TaskHandler) -> None:
        if not name:
            raise ValueError("Task handler names cannot be empty.")
        self.handlers[name] = handler

    def write_task(self, task: TaskDefinition) -> TaskDefinition:
        """Create or update a task definition atomically."""
        self.initialize()
        self._validate_task(task)
        
        path = self._task_path(task.task_id)
        data = json.dumps(asdict(task), indent=2, ensure_ascii=True)

        atomic_write_text(path, data)  # Use the atomic write helper for cross-platform safety

        # The above _atomic_write call already handles atomic writing, so this block can be removed.
            
        return task

    def read_task(self, task_id: str) -> TaskDefinition:
        self._validate_task_id(task_id)
        path = self._task_path(task_id)
        
        if not path.exists():
            raise KeyError(f"Task '{task_id}' not found at {path}")
            
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            # Filter out keys that don't exist in the dataclass 
            # (Allows for easier schema updates in the future)
            valid_keys = {f.name for f in TaskDefinition.__dataclass_fields__.values()}
            filtered_payload = {k: v for k, v in payload.items() if k in valid_keys}
            return TaskDefinition(**filtered_payload)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Corrupt or invalid task file '{task_id}': {exc}")

    def list_tasks(self) -> list[TaskDefinition]:
        self.initialize()
        tasks = []
        for path in sorted(self.root.glob("*.json")):
            try:
                tasks.append(self.read_task(path.stem))
            except Exception as e:
                logger.error(f"Skipping task {path.stem}: {e}")
        return tasks

    def run_task(self, task_id: str) -> Any:
        task = self.read_task(task_id)
        if not task.enabled:
            raise RuntimeError(f"Task '{task_id}' is disabled.")
            
        handler = self.handlers.get(task.handler)
        if not handler:
            raise KeyError(f"No handler registered for '{task.handler}'.")

        start_time = time.perf_counter()
        self._append_log(task, "started")
        
        try:
            result = handler(task.parameters)
            duration = time.perf_counter() - start_time
            self._append_log(task, "completed", duration=duration)
            return result
        except Exception as exc:
            duration = time.perf_counter() - start_time
            self._append_log(task, "failed", error=str(exc), duration=duration)
            raise

    def _append_log(self, task: TaskDefinition, status: str, *, 
                    error: str | None = None, duration: float | None = None) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task_id": task.task_id,
            "status": status,
        }
        if error: event["error"] = error
        if duration: event["duration_seconds"] = round(duration, 4)

        try:
            with (self.root / "log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error(f"Failed to write to log: {e}")

    def _task_path(self, task_id: str) -> Path:
        return self.root / f"{task_id}.json"

    @staticmethod
    def _validate_task_id(task_id: str) -> None:
        if not _TASK_ID.fullmatch(task_id):
            raise ValueError(f"Invalid Task ID '{task_id}'. Use lowercase, numbers, and hyphens.")

    @classmethod
    def _validate_task(cls, task: TaskDefinition) -> None:
        cls._validate_task_id(task.task_id)
        if not task.title.strip() or not task.handler.strip():
            raise ValueError("Tasks require non-empty title and handler.")

