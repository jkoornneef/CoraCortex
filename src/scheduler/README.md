# Scheduler

`scheduler` is a thin APScheduler adapter for tasks. It is responsible only for
timing: tasks remain the durable source of truth for enabled state, five-field
cron schedules, handler names, and parameters.

```python
from scheduler import TaskScheduler
from tasks import TaskStore

store = TaskStore("tasks/data")
store.register_handler("refresh_research", refresh_research)

scheduler = TaskScheduler(store)
scheduler.start()
# Keep the host application alive. Call scheduler.shutdown() during shutdown.
```

`start()` synchronizes current task files, then starts APScheduler's in-process
background scheduler. The application must call `scheduler.sync()` after it
creates, edits, or disables a scheduled task. At each trigger the scheduler
re-reads the task definition from disk: if the task has since been disabled or
its file removed (e.g. edited by hand while running), the run is skipped, a
`skipped` entry with `reason: "disabled"` is written to `log.jsonl`, and the
stale job is removed from the scheduler instead of raising.

Jobs have no scheduler database and run only while the app runs. This is
intentional for a portable, embedded component. Add an APScheduler job store
later only when you need durable next-run timing or missed-run recovery across
application restarts.