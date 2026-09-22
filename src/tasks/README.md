# Tasks

`tasks` stores durable, editable task definitions as individual JSON files. It
does not decide when a task runs. A task selects a handler from code registered
by the host application and supplies the current `parameters` object to it.

```python
from tasks import TaskDefinition, TaskStore

store = TaskStore("tasks/data")
store.register_handler("refresh_research", refresh_research)
store.write_task(TaskDefinition(
    task_id="refresh-caribbean-forts",
    title="Refresh Caribbean fort research",
    handler="refresh_research",
    parameters={"topic": "Caribbean forts", "force": False},
    schedule="0 9 * * 1",
))
```

`run_task("refresh-caribbean-forts")` reloads the JSON file just before calling
the registered handler. This lets a person, an LLM approval workflow, or a
future UI change parameters without restarting the application. If the task has
been disabled on disk in the meantime, `run_task` skips gracefully (logs a
`skipped` event with `reason: "disabled"` and returns `None`) rather than
raising, so editing a task file while the app is running is safe.

Handler names are an allowlist: a task file cannot import or execute arbitrary
Python functions. Completed and failed executions are recorded in `log.jsonl`.