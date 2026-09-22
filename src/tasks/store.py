from __future__ import annotations

import json
import logging
import re
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable, TypeVar
from src.helper.atomic_write import atomic_write_text

_TASK_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
TaskHandler = Callable[[dict[str, Any]], Any]
T = TypeVar("T", bound=TaskHandler)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task-level file lock (prevents duplicate concurrent runs)
# ---------------------------------------------------------------------------

class _TaskLock:
    """Atomic file-based lock for a single task."""

    def __init__(self, lock_dir: Path):
        self.lock_dir = lock_dir
        self.lock_dir.mkdir(parents=True, exist_ok=True)

    def _lock_path(self, task_id: str) -> Path:
        return self.lock_dir / f"{task_id}.lock"

    def acquire(self, task_id: str) -> bool:
        """Try to acquire the lock. Returns True on success."""
        path = self._lock_path(task_id)
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            return False

    def release(self, task_id: str) -> None:
        """Release the lock."""
        path = self._lock_path(task_id)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def is_locked(self, task_id: str) -> bool:
        return self._lock_path(task_id).exists()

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
        self._lock = _TaskLock(self.root / ".locks")

    def initialize(self) -> None:
        """Create the task directory, log file, and default KB rescan task."""
        if self._initialized:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "log.jsonl").touch(exist_ok=True)
        self._initialized = True

        if not any(self.root.glob("*.json")):
            default_task = TaskDefinition(
                task_id="sample-rescan",
                title="Sample Knowledge Base Rescan",
                handler="rescan-directory",
                parameters={"directory": "./kb", "source_type": "mixed"},
                schedule="*/15 * * * *",
                enabled=False,
                description="Periodic (15 min) rescan of the knowledge base directory to pick up new or changed files.",
            )
            self.write_task(default_task)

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
            # Task files may be edited while the app is running. Treat a
            # disabled task as a graceful skip (like a duplicate run) instead
            # of raising, so a stale scheduled trigger cannot crash the job.
            logger.info("Task '%s' is disabled — skipping run", task_id)
            self._append_log(task, "skipped", reason="disabled")
            return None

        handler = self.handlers.get(task.handler)
        if not handler:
            raise KeyError(f"No handler registered for '{task.handler}'.")

        # --- Duplicate-run protection ---
        if not self._lock.acquire(task_id):
            logger.warning("Task '%s' is already running — skipping", task_id)
            self._append_log(task, "skipped", reason="already running")
            return None

        start_time = time.perf_counter()
        self._append_log(task, "started")

        try:
            result = handler(task.parameters)
            duration = time.perf_counter() - start_time
            self._append_log(task, "completed", duration=duration)
            return result
        except Exception as exc:
            duration = time.perf_counter() - start_time
            self._append_log(
                task, "failed",
                error=str(exc),
                error_type=type(exc).__name__,
                duration=duration,
            )
            raise
        finally:
            self._lock.release(task_id)

    def _append_log(self, task: TaskDefinition, status: str, *,
                    error: str | None = None, error_type: str | None = None,
                    reason: str | None = None,
                    duration: float | None = None) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task_id": task.task_id,
            "status": status,
        }
        if error: event["error"] = error
        if error_type: event["error_type"] = error_type
        if reason: event["reason"] = reason
        if duration is not None: event["duration_seconds"] = round(duration, 4)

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

    def purge_log(self, days: int) -> int:
        """Remove log entries older than *days* days.  Returns the count removed.

        A value of ``days=0`` disables purging and returns 0 immediately.
        """
        if days <= 0:
            return 0

        log_path = self.root / "log.jsonl"
        if not log_path.exists():
            return 0

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        kept: list[str] = []
        removed = 0

        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    ts = entry.get("timestamp", "")
                    if ts < cutoff:
                        removed += 1
                    else:
                        kept.append(line)
                except (json.JSONDecodeError, TypeError):
                    kept.append(line)  # keep unparseable lines

        if removed > 0:
            atomic_write_text(log_path, "\n".join(kept) + "\n" if kept else "")

        return removed

