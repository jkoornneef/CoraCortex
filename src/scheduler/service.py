from __future__ import annotations
import logging
from typing import Any, TypedDict

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.jobstores.base import JobLookupError

# Assuming TaskStore and Task exist in your module
from src.tasks import TaskStore

logger = logging.getLogger(__name__)

class SyncResult(TypedDict):
    added: list[str]
    updated: list[str]
    removed: list[str]
    errors: list[str]

class TaskScheduler:
    """Keep APScheduler jobs synchronized with enabled, cron-scheduled tasks."""

    def __init__(self, task_store: TaskStore) -> None:
        self.task_store = task_store
        self._scheduler = BackgroundScheduler()

    def sync(self) -> SyncResult:
        """Add, update, or remove scheduled jobs to match the task store."""
        result: SyncResult = {"added": [], "updated": [], "removed": [], "errors": []}
        desired_task_ids: set[str] = set()
        
        # Get current state of the scheduler
        existing_jobs = {job.id: job for job in self._scheduler.get_jobs()}

        for task in self.task_store.list_tasks():
            if not task.enabled or not task.schedule:
                continue

            desired_task_ids.add(task.task_id)

            try:
                trigger = CronTrigger.from_crontab(task.schedule)
                
                if task.task_id in existing_jobs:
                    # Check if the schedule changed before updating
                    # (APScheduler trigger __str__ contains the cron expression)
                    if str(existing_jobs[task.task_id].trigger) != str(trigger):
                        self._remove_jobs(task.task_id)
                        self._scheduler.add_job(
                            self._run_job,
                            trigger=trigger,
                            args=[task.task_id],
                            id=task.task_id,
                            name=task.title,
                            coalesce=True,
                            max_instances=1,
                        )
                        result["updated"].append(task.task_id)
                else:
                    self._scheduler.add_job(
                        self._run_job,
                        trigger=trigger,
                        args=[task.task_id],
                        id=task.task_id,
                        name=task.title,
                        coalesce=True,
                        max_instances=1,
                    )
                    result["added"].append(task.task_id)

            except ValueError as e:
                logger.error(f"Invalid schedule for task {task.task_id}: {e}")
                result["errors"].append(task.task_id)

        # Remove stale TASK jobs only (disabled or deleted task files).
        # Other components share this scheduler (provider sync jobs such as
        # google_gmail_sync) — those are not task-store managed, and
        # pruning them here wiped them on every startup.
        for job_id, job in existing_jobs.items():
            if job_id in desired_task_ids:
                continue
            if getattr(job, "func", None) != self._run_job:
                continue  # foreign job — owned by another component
            try:
                self._remove_jobs(job_id)
                result["removed"].append(job_id)
            except JobLookupError:
                pass
        if result["removed"]:
            logger.info(
                "Task sync removed stale task job(s): %s",
                ", ".join(result["removed"]),
            )

        return result

    def _run_job(self, task_id: str) -> Any:
        """Execute a scheduled task, dropping the job if it was disabled.

        Task files can be edited while the application is running (e.g. by
        hand or by a UI). Re-check the definition at trigger time so a task
        disabled since the last `sync()` is skipped once and its stale job
        is removed instead of firing on every tick.
        """
        try:
            task = self.task_store.read_task(task_id)
        except (KeyError, ValueError) as e:
            logger.warning("Removing scheduled job for unreadable task %s: %s", task_id, e)
            self._remove_jobs(task_id)
            return None

        if not task.enabled or not task.schedule:
            logger.info("Task '%s' was disabled — removing scheduled job", task_id)
            self._remove_jobs(task_id)
            return None

        return self.task_store.run_task(task_id)

    def _remove_jobs(self, task_id: str) -> None:
        """Remove all jobs with an ID, including pending pre-start duplicates."""
        while self._scheduler.get_job(task_id) is not None:
            self._scheduler.remove_job(task_id)

    def start(self) -> None:
        """Start in-process scheduling after synchronizing task definitions."""
        self.sync()
        if not self._scheduler.running:
            self._scheduler.start()
            logger.info("Task scheduler started.")

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop scheduling."""
        if self._scheduler.running:
            self._scheduler.shutdown(wait=wait)
            logger.info("Task scheduler shut down.")

    @property
    def running(self) -> bool:
        """Whether the underlying scheduler is currently active."""
        return self._scheduler.running

    # Context Manager support
    def __enter__(self) -> TaskScheduler:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()