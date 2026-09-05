import json
from pathlib import Path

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
    store.write_task(TaskDefinition("morning", "Morning", "noop", schedule="*/5 * * * *"))
    scheduler = TaskScheduler(store)

    try:
        first = scheduler.sync()
        assert first["added"] == ["morning"]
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
