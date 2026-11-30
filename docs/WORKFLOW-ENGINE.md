# Workflow Engine

CoraCortex uses a shared workflow engine for stateful Expert workflows.
It records lifecycle state, phases, steps, skill calls, results, retries, and
failures without replacing orchestrator-specific domain state.

## Current workflows

Two orchestrators are registered:

- `shopping_coordinator` - product discovery, comparison, recommendation,
  and purchase follow-up.
- `vacation_planner` - trip planning, travel research, itinerary and artifact
  creation, check-ins, and lifecycle progression.

The road-trip planner is a composite capability skill used by the vacation
planner. It is not a separate registered orchestrator.

## Responsibilities

The engine owns shared workflow mechanics:

- Workflow identity and type
- Active, paused, completed, cancelled, and failed status
- Named phases
- Ordered step records
- SkillPlugin dispatch
- Step input, result, error, and attempt metadata
- Persistence across restarts

Orchestrators continue to own domain facts and domain state:

- Trip, reservation, booking, stop, and excursion models
- Shopping requirements, candidates, offers, and selections
- Domain-specific phase decisions
- User questions and workflow-specific validation
- Existing SQLite stores

The engine does not duplicate plugin logic. It calls registered
`SkillPlugin` implementations through `SkillRegistry` and records the result
or failure.

## Plugin dispatch

An orchestrator can dispatch a tracked plugin call through:

```python
result = orchestrator.execute_workflow_skill(
    workflow_id,
    "create_todo",
    skill_registry,
    "todo_ops",
    {"action": "create", "title": "Check passport expiry"},
)
```

The engine records the step before execution, then records success or failure.
The plugin performs the actual domain work.

## Migration pattern

Each orchestrator:

1. Creates a `WorkflowEngine` with its existing SQLite connection.
2. Syncs its persisted session or trip into a workflow instance.
3. Keeps domain-specific phase and status properties unchanged.
4. Uses the engine to execute reusable SkillPlugin calls.

This pattern requires no database copy or migration for existing domain
records. Future orchestrators can opt into the same engine before adding
domain-specific behavior.
