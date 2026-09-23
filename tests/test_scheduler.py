import json
from pathlib import Path

from apscheduler.triggers.interval import IntervalTrigger

from src.scheduler import TaskScheduler
from src.tasks import TaskDefinition, TaskStore


def test_task_store_runs_handler_and_logs(tmp_path: Path):
    store = TaskStore(tmp_path / "tasks")
    calls = []
    store.register_handler("record", lambda parameters: calls.append(parameters) or "done")
    store.write_task(TaskDefinition("record-task", "Record", "record", {"value": 3}))

    assert store.run_task("record-task") == "done"
    assert calls == [{"value": 3}]
    events = [json.loads(line) for line in (tmp_path / "tasks" / "log.jsonl").read_text().splitlines()]
    assert [event["status"] for event in events] == ["started", "completed"]


def test_scheduler_sync_adds_updates_and_removes_jobs(tmp_path: Path):
    store = TaskStore(tmp_path / "tasks")
    store.register_handler("noop", lambda parameters: None)
    store.initialize()
    store.write_task(TaskDefinition("morning", "Morning", "noop", schedule="*/5 * * * *"))
    scheduler = TaskScheduler(store)

    try:
        first = scheduler.sync()
        assert "morning" in first["added"]
        assert scheduler._scheduler.get_job("morning") is not None

        store.write_task(TaskDefinition("morning", "Morning", "noop", schedule="*/10 * * * *"))
        second = scheduler.sync()
        assert second["updated"] == ["morning"]

        store.write_task(TaskDefinition("morning", "Morning", "noop", enabled=False))
        third = scheduler.sync()
        assert third["removed"] == ["morning"]
        assert scheduler._scheduler.get_job("morning") is None
    finally:
        scheduler.shutdown()


def test_task_store_initializes_with_default_kb_rescan(tmp_path: Path):
    store = TaskStore(tmp_path / "tasks")
    store.initialize()

    tasks = store.list_tasks()
    assert any(task.task_id == "sample-rescan" for task in tasks)
    rescan = next(task for task in tasks if task.task_id == "sample-rescan")
    assert rescan.handler == "rescan-directory"
    assert rescan.enabled is False
    assert rescan.parameters["directory"] == "./kb"


def test_scheduler_reports_invalid_cron(tmp_path: Path):
    store = TaskStore(tmp_path / "tasks")
    store.register_handler("noop", lambda parameters: None)
    store.write_task(TaskDefinition("broken", "Broken", "noop", schedule="not a cron"))
    scheduler = TaskScheduler(store)

    try:
        result = scheduler.sync()
        assert result["errors"] == ["broken"]
        assert scheduler._scheduler.get_job("broken") is None
    finally:
        scheduler.shutdown()


def test_run_task_skips_gracefully_when_disabled(tmp_path: Path):
    """Disabling a task file mid-run must not raise from run_task."""
    store = TaskStore(tmp_path / "tasks")
    calls = []
    store.register_handler("record", lambda parameters: calls.append(parameters) or "done")
    store.write_task(TaskDefinition(
        "record-task", "Record", "record", enabled=False,
    ))

    assert store.run_task("record-task") is None
    assert calls == []
    events = [json.loads(line) for line in (tmp_path / "tasks" / "log.jsonl").read_text().splitlines()]
    assert [event["status"] for event in events] == ["skipped"]
    assert events[0]["reason"] == "disabled"


def test_scheduler_drops_stale_job_when_disabled_between_syncs(tmp_path: Path):
    """A task disabled by a direct file edit is skipped once and its job removed."""
    store = TaskStore(tmp_path / "tasks")
    calls = []
    store.register_handler("record", lambda parameters: calls.append(1))
    store.write_task(TaskDefinition(
        "record-task", "Record", "record", schedule="*/5 * * * *",
    ))
    scheduler = TaskScheduler(store)

    try:
        scheduler.sync()
        assert scheduler._scheduler.get_job("record-task") is not None

        # Simulate an edit of the task file while running, without calling sync()
        store.write_task(TaskDefinition(
            "record-task", "Record", "record",
            schedule="*/5 * * * *", enabled=False,
        ))

        scheduler._run_job("record-task")
        assert calls == []
        assert scheduler._scheduler.get_job("record-task") is None
    finally:
        scheduler.shutdown()


def test_scheduler_drops_stale_job_when_task_file_deleted(tmp_path: Path):
    store = TaskStore(tmp_path / "tasks")
    store.register_handler("noop", lambda parameters: None)
    store.write_task(TaskDefinition(
        "vanish", "Vanish", "noop", schedule="*/5 * * * *",
    ))
    scheduler = TaskScheduler(store)

    try:
        scheduler.sync()
        (tmp_path / "tasks" / "vanish.json").unlink()

        assert scheduler._run_job("vanish") is None
        assert scheduler._scheduler.get_job("vanish") is None
    finally:
        scheduler.shutdown()


def test_scheduler_sync_preserves_foreign_jobs(tmp_path: Path):
    """Provider sync jobs (e.g. google_gmail_sync) must survive sync().

    sync() previously pruned EVERY job that wasn't a task-store job, so
    all provider sync jobs were removed at startup and never ran.
    """
    store = TaskStore(tmp_path / "tasks")
    store.register_handler("noop", lambda parameters: None)
    store.initialize()
    scheduler = TaskScheduler(store)

    try:
        # Foreign job, added the same way PersonalAssistant schedules it
        # (before the scheduler starts).
        scheduler._scheduler.add_job(
            lambda: None,
            trigger=IntervalTrigger(minutes=1),
            id="google_gmail_sync",
            replace_existing=True,
            max_instances=1,
        )

        result = scheduler.sync()
        assert "google_gmail_sync" not in result["removed"]
        assert scheduler._scheduler.get_job("google_gmail_sync") is not None

        # A stale TASK job is still pruned (the original intent).
        store.write_task(TaskDefinition("temp", "Temp", "noop", schedule="*/5 * * * *"))
        scheduler.sync()
        assert scheduler._scheduler.get_job("temp") is not None

        store.write_task(TaskDefinition("temp", "Temp", "noop", enabled=False))
        result2 = scheduler.sync()
        assert "temp" in result2["removed"]
        assert scheduler._scheduler.get_job("google_gmail_sync") is not None
    finally:
        scheduler.shutdown()
