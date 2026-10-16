"""scope=user vs scope=system: sync routing, push predicate, system events.

Covers the three decisions agreed for internal-vs-provider events:

* system events are **one-shot** (fired → marked → hidden) and **catch up**
  after downtime (due = unfired and started),
* the LLM *requests* an event/todo and **code** decides where it goes,
* todos route **by list id/name across providers** — first match wins,
  create on the first provider when nobody has the list.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.contracts import CalendarEventStatus
from src.plugins.skills.calendar_ops import CalendarOpsSkill
from src.plugins.skills.todo_ops import TodoOpsSkill
from src.scheduler.push_router import PushRouter
from src.scheduler.system_events import SystemEventRunner
from src.stores.calendar_store import CalendarStore
from src.stores.todo_store import TodoStore

PAST = "2026-01-01T10:00:00"
PAST_END = "2026-01-01T11:00:00"
FUTURE = "2099-01-01T10:00:00"
FUTURE_END = "2099-01-01T11:00:00"


@pytest.fixture
def todo_store(tmp_path) -> TodoStore:
    return TodoStore(tmp_path / "todos.db")


@pytest.fixture
def cal_store(tmp_path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


# ---------------------------------------------------------------------------
# Meta: no collection-time exclusions
# ---------------------------------------------------------------------------

class TestNoPollutedSkipsRemains:
    """Guard against the pre-2026-10-02 exclusion coming back.

    ``tests/conftest.py`` used to skip this file and
    ``test_microsoft_tasks_sync.py`` in any run wider than themselves, on the
    grounds that they leaked module-level state into each other.  That was
    real on 2026-09-29 and has since been fixed — both files build their
    stores from ``tmp_path`` fixtures now, so there is nothing left to leak.

    The skip was removed because it had become actively harmful: it turned
    "2609 passed" into "2609 of 2671", with every store-scope,
    pending-push and system-event assertion in THIS FILE silently absent from
    full runs.  A quietly unrun file is far worse than a red suite, because
    nothing announces it.

    If this test fails, an exclusion marker has been reintroduced.  Fix the
    underlying shared state (a reset fixture, or per-test ``tmp_path`` stores)
    rather than restoring the skip.
    """

    FORMERLY_SKIPPED = (
        "test_scope_and_routing.py",
        # "test_microsoft_tasks_sync.py" is gone — deleted with a batch of
        # tests in commit 5236cfd.  The guard now covers the one surviving
        # formerly-skipped file; an unrelated control file rides along in
        # the collection below to prove multi-file collection works.
    )

    def test_conftest_has_no_polluted_file_exclusion(self):
        """Assert no LIVE exclusion machinery remains in conftest.

        Checked against executable lines only.  The names legitimately
        appear in the historical comment explaining why the skip was
        removed, and a substring search over the whole file would flag that
        prose as if it were code.
        """
        conftest_path = Path(__file__).resolve().parent / "conftest.py"
        conftest = conftest_path.read_text(encoding="utf-8")

        code = "\n".join(
            ln for ln in conftest.splitlines()
            if not ln.lstrip().startswith("#")
        )
        for symbol in (
            "pytest_collection_modifyitems",
            "_POLLUTED_FILES",
            "CORA_RUN_POLLUTED",
        ):
            assert symbol not in code, (
                f"{symbol} is live in conftest.py again — these files pass "
                "in a full run (verified four ways on 2026-10-02). Fix the "
                "shared state; do not restore the exclusion."
            )

    def test_these_files_are_not_skipped_in_a_full_run(self):
        """Assert the formerly-skipped files still contribute tests to a real collection.

        The old skip was applied by ``pytest_collection_modifyitems``, which
        *marks* items skipped rather than removing them.  That makes an
        in-process check structurally blind to it: by the time any test runs,
        the marker has already been applied and there is nothing left to
        observe.  So this shells out to a real ``pytest`` collection and
        inspects the result from the outside.

        Scoped to the two guarded files plus one unrelated file rather than
        the whole suite.  A whole-suite collection made this the slowest test
        in the repo (~13s) to prove something a 3-file collection proves
        just as well: that a multi-file run still picks these up.
        """
        import subprocess
        import sys

        repo = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                *(f"tests/{name}" for name in self.FORMERLY_SKIPPED),
                # Unrelated control file — proves a multi-file run collects.
                "tests/test_llm_call.py",
                "--collect-only", "-q", "--no-header",
                "-p", "no:cacheprovider",
            ],
            capture_output=True, text=True, cwd=str(repo),
        )
        assert result.returncode == 0, (
            f"collection failed:\n{result.stdout[-2000:]}\n"
            f"{result.stderr[-2000:]}"
        )

        # Collection is what proves the marker is gone.  A file excluded via
        # a conftest hook can still be *listed* while every item in it is
        # marked skipped, so "these names appear" is necessary but not
        # sufficient -- it only guards against whole-file exclusion.  The
        # per-item-skip case is covered by the conftest source check above,
        # which is where the machinery would actually have to be
        # reintroduced.  A collection-time skip is never reported as
        # "SKIPPED" by --collect-only, so asserting on that string here
        # would be a check that can never fail.
        for name in self.FORMERLY_SKIPPED:
            collected = [
                ln for ln in result.stdout.splitlines()
                if ln.startswith(f"tests/{name}::")
            ]
            assert collected, (
                f"{name} contributed no tests to a multi-file collection — "
                "it is being excluded again"
            )


# ---------------------------------------------------------------------------
# Store: scope / target_list / pending / system_due
# ---------------------------------------------------------------------------

class TestTodoScope:
    def test_defaults_to_user_scope(self, todo_store) -> None:
        item = todo_store.create("Plain")
        assert item.scope == "user"
        assert item.target_list is None

    def test_scope_and_target_list_round_trip(self, todo_store) -> None:
        item = todo_store.create(
            "Butter", scope="user", target_list="Shopping"
        )
        fetched = todo_store.get(item.todo_id)
        assert fetched.scope == "user"
        assert fetched.target_list == "Shopping"

    def test_pending_push_excludes_system_rows(self, todo_store) -> None:
        todo_store.create("Human", target_list="Trip")
        todo_store.create("Internal", scope="system")

        pending = todo_store.list_pending_push()
        assert [t.title for t in pending] == ["Human"]

    def test_pending_push_excludes_provider_owned_rows(self, todo_store) -> None:
        todo_store.create(
            "Adopted",
            external_id="gtask_1",
            external_source="google_tasks",
        )
        todo_store.create("Local")

        pending = todo_store.list_pending_push()
        assert [t.title for t in pending] == ["Local"]

    def test_provider_owned_rows_push_again_only_when_edited(
        self, todo_store
    ) -> None:
        item = todo_store.create(
            "Synced",
            external_id="gtask_2",
            external_source="google_tasks",
        )
        # Born clean (pull semantics) → nothing to push.
        assert todo_store.list_pending_push() == []

        # A local edit makes it dirty → it must be PATCHed upstream.
        todo_store.update(item.todo_id, title="Synced (edited)")
        assert [t.title for t in todo_store.list_pending_push()] == [
            "Synced (edited)"
        ]

        # After the provider confirms the write it goes quiet again.
        saved = todo_store.get(item.todo_id)
        todo_store.mark_pushed(saved.todo_id, saved.updated_at)
        assert todo_store.list_pending_push() == []

    def test_mark_pushed_with_stale_snapshot_keeps_row_dirty(
        self, todo_store
    ) -> None:
        """An edit made while the API call was in flight must survive it."""
        item = todo_store.create(
            "Race",
            external_id="gtask_3",
            external_source="google_tasks",
        )
        todo_store.update(item.todo_id, title="Edited mid-push")
        # Snapshot captured before the request started …
        todo_store.mark_pushed(item.todo_id, "2026-01-01T00:00:00+00:00")

        assert [t.title for t in todo_store.list_pending_push()] == [
            "Edited mid-push"
        ]

    def test_system_todo_never_syncs_or_tombstones(self, todo_store) -> None:
        item = todo_store.create(
            "Internal",
            scope="system",
            external_id="gtask_x",
            external_source="google_tasks",
        )
        todo_store.delete(item.todo_id)  # system rows are local-only anyway
        assert todo_store.list_pending_push() == []


class TestCalendarSystemEvents:
    def test_scope_defaults_to_user(self, cal_store) -> None:
        evt = cal_store.create("Meeting", PAST, PAST_END)
        assert evt.scope == "user"
        assert evt.action is None
        assert evt.fired_at is None

    def test_pending_push_excludes_system_events(self, cal_store) -> None:
        cal_store.create("Trip", PAST, PAST_END)
        cal_store.create("Prompt", PAST, PAST_END, scope="system")

        pending = cal_store.list_pending_push()
        assert [e.summary for e in pending] == ["Trip"]

    def test_system_due_returns_only_started_unfired_events(self, cal_store) -> None:
        cal_store.create("Past system", PAST, PAST_END, scope="system")
        cal_store.create("Future system", FUTURE, FUTURE_END, scope="system")
        cal_store.create("Past human", PAST, PAST_END)

        due = cal_store.system_due()
        assert [e.summary for e in due] == ["Past system"]

    def test_cancelled_system_event_is_not_due(self, cal_store) -> None:
        evt = cal_store.create("Skip me", PAST, PAST_END, scope="system")
        cal_store.update(evt.event_id, status=CalendarEventStatus.CANCELLED)
        assert cal_store.system_due() == []

    def test_mark_fired_hides_the_event(self, cal_store) -> None:
        evt = cal_store.create("Prompt", PAST, PAST_END, scope="system")

        assert len(cal_store.system_due()) == 1  # unfired + started → due
        assert cal_store.get(evt.event_id).fired_at is None

        assert cal_store.mark_fired(evt.event_id) is True

        assert cal_store.get(evt.event_id).fired_at is not None
        assert cal_store.system_due() == []
        # Hidden from range queries and search — one-shot means gone
        assert cal_store.list_range(PAST, PAST_END) == []
        assert cal_store.search("Prompt") == []

    def test_mark_fired_never_touches_user_events(self, cal_store) -> None:
        evt = cal_store.create("Human", PAST, PAST_END)
        assert cal_store.mark_fired(evt.event_id) is False
        assert cal_store.get(evt.event_id).fired_at is None
        assert cal_store.list_range(PAST, PAST_END)  # still visible


# ---------------------------------------------------------------------------
# Skills: the LLM asks, the code decides
# ---------------------------------------------------------------------------

class TestSkillScopeParams:
    def test_todo_create_with_scope_and_target_list(self, todo_store) -> None:
        skill = TodoOpsSkill(store=todo_store)
        result = skill.execute(
            action="create", title="Eggs", scope="user", target_list="Shopping"
        )
        assert result["success"] is True
        item = todo_store.get(result["todo_id"])
        assert item.scope == "user"
        assert item.target_list == "Shopping"

    def test_todo_create_rejects_bad_scope(self, todo_store) -> None:
        skill = TodoOpsSkill(store=todo_store)
        result = skill.execute(action="create", title="Eggs", scope="banana")
        assert result["success"] is False
        assert todo_store.count() == 0

    def test_calendar_create_system_event_with_trigger(self, cal_store) -> None:
        skill = CalendarOpsSkill(store=cal_store)
        trigger = {
            "kind": "skill",
            "skill": "todo_ops",
            "params": {"action": "create", "title": "Butter", "scope": "user"},
        }
        result = skill.execute(
            action="create",
            summary="Create shopping list",
            start_time=PAST,
            end_time=PAST_END,
            scope="system",
            trigger=trigger,
        )
        assert result["success"] is True
        assert result["scope"] == "system"
        evt = cal_store.get(result["event_id"])
        assert evt.scope == "system"
        assert json.loads(evt.action) == trigger

    def test_trigger_requires_system_scope(self, cal_store) -> None:
        skill = CalendarOpsSkill(store=cal_store)
        result = skill.execute(
            action="create",
            summary="Human event",
            start_time=PAST,
            end_time=PAST_END,
            trigger={"kind": "log"},
        )
        assert result["success"] is False
        assert cal_store.count() == 0

    def test_calendar_create_defaults_to_user_scope(self, cal_store) -> None:
        skill = CalendarOpsSkill(store=cal_store)
        result = skill.execute(
            action="create", summary="Standup", start_time=PAST, end_time=PAST_END
        )
        assert cal_store.get(result["event_id"]).scope == "user"


# ---------------------------------------------------------------------------
# Push router: route by list name across providers
# ---------------------------------------------------------------------------

class FakeTaskProvider:
    """Duck-typed GoogleTasksSync/OutlookTasksSync for routing tests."""

    def __init__(self, name: str, lists: list[str], store: TodoStore) -> None:
        self.name = name
        self.external_source = f"src_{name}"
        self._lists = [
            {"id": f"{name}_list_{i}", "title": title}
            for i, title in enumerate(lists)
        ]
        self._store = store
        self.pushed: list[tuple[list[str], str | None]] = []
        self.empty_pushes = 0

    def list_task_lists(self) -> list[dict]:
        return list(self._lists)

    def ensure_task_list(self, title: str) -> str:
        for task_list in self._lists:
            if task_list["title"].casefold() == title.casefold():
                return task_list["id"]
        created = {"id": f"{self.name}_list_{len(self._lists)}", "title": title}
        self._lists.append(created)
        return created["id"]

    def push(self, items=None, *, tasklist_id=None):
        items = list(items or [])
        self.pushed.append(([i.todo_id for i in items], tasklist_id))
        if not items:
            self.empty_pushes += 1
            return {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        for item in items:  # simulate adoption / patch + the mark_pushed contract
            if not item.external_id:
                self._store.update(
                    item.todo_id,
                    external_id=f"ext_{item.todo_id}",
                    external_source=self.external_source,
                )
            saved = self._store.get(item.todo_id)
            if saved:
                self._store.mark_pushed(saved.todo_id, saved.updated_at)
        return {"created": len(items), "updated": 0, "deleted": 0, "errors": 0}


class FakeCalendarProvider:
    def __init__(self, name: str, store: CalendarStore) -> None:
        self.name = name
        self.external_source = f"src_{name}"
        self._store = store
        self.pushed: list[list[str]] = []

    def push(self, events=None):
        events = list(events or [])
        self.pushed.append([e.event_id for e in events])
        for event in events:  # simulate adoption + the mark_pushed contract
            if not event.external_id:
                self._store.update(
                    event.event_id,
                    external_id=f"ext_{event.event_id}",
                    external_source=self.external_source,
                )
            saved = self._store.get(event.event_id)
            if saved:
                self._store.mark_pushed(saved.event_id, saved.updated_at)
        return {"created": len(events), "updated": 0, "deleted": 0, "errors": 0}


class TestPushRouterTodos:
    @pytest.fixture
    def router(self, todo_store) -> PushRouter:
        router = PushRouter(None, todo_store)  # calendar store unused here
        router.google = FakeTaskProvider("google", ["Trip"], todo_store)
        router.microsoft = FakeTaskProvider("microsoft", ["Shopping"], todo_store)
        router.add_task_provider(router.google)
        router.add_task_provider(router.microsoft)
        return router

    def test_target_list_routes_to_the_provider_that_has_it(
        self, router, todo_store
    ) -> None:
        google, microsoft = router.google, router.microsoft
        todo_store.create("Butter", target_list="Shopping")

        stats = router.push_todos()

        assert stats["created"] == 1
        # Google is registered first but has no "Shopping" — MS owns it
        assert google.pushed == [([], None)]  # still flushed its tombstones
        assert microsoft.pushed[0][1] == "microsoft_list_0"
        assert len(microsoft.pushed[0][0]) == 1

    def test_first_match_wins_when_both_providers_have_the_name(
        self, router, todo_store
    ) -> None:
        google, microsoft = router.google, router.microsoft
        google._lists.append({"id": "google_dup", "title": "shopping"})  # case differs
        todo_store.create("Milk", target_list="Shopping")

        router.push_todos()

        assert google.pushed[0][1] == "google_dup"
        assert microsoft.pushed == [([], None)]

    def test_missing_list_is_created_on_the_first_provider(
        self, router, todo_store
    ) -> None:
        google, microsoft = router.google, router.microsoft
        todo_store.create("Passport photos", target_list="Travel Docs")

        router.push_todos()

        assert google.pushed[0][1] == "google_list_1"  # freshly created
        assert [t["title"] for t in google.list_task_lists()] == ["Trip", "Travel Docs"]
        assert microsoft.pushed == [([], None)]

    def test_untargeted_todo_uses_first_provider_default(
        self, router, todo_store
    ) -> None:
        google, microsoft = router.google, router.microsoft
        todo_store.create("No list")

        router.push_todos()

        assert google.pushed[0][1] is None
        assert len(google.pushed[0][0]) == 1  # one todo into the default list
        assert microsoft.pushed == [([], None)]

    def test_system_todo_is_never_pushed(self, router, todo_store) -> None:
        google, microsoft = router.google, router.microsoft
        todo_store.create("Internal reminder", scope="system", target_list="Trip")

        stats = router.push_todos()

        assert stats == {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        # nothing routed, but each provider still ran a tombstone flush
        assert google.pushed == [([], None)]
        assert microsoft.pushed == [([], None)]

    def test_dirty_owned_todo_routes_back_to_its_owner(
        self, router, todo_store
    ) -> None:
        """An edit to a synced task goes to ITS provider, never another one."""
        google, microsoft = router.google, router.microsoft
        item = todo_store.create(
            "Eggs",
            target_list="Shopping",
            external_id="ext_eggs",
            external_source=microsoft.external_source,
        )
        todo_store.update(item.todo_id, title="Eggs (edited)")

        router.push_todos()

        assert microsoft.pushed[0][0] == [item.todo_id]
        assert microsoft.pushed[0][1] == "microsoft_list_0"  # its own list
        assert google.pushed == [([], None)]  # never duplicated to Google

    def test_pushed_todos_are_not_pushed_twice(self, router, todo_store) -> None:
        google, microsoft = router.google, router.microsoft
        todo_store.create("Butter", target_list="Shopping")

        router.push_todos()
        stats = router.push_todos()  # adoption happened → nothing pending

        assert stats == {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        assert microsoft.pushed[0][0]  # first cycle pushed it
        assert microsoft.pushed[1] == ([], None)  # second cycle had nothing


class TestPushRouterCalendar:
    def test_first_calendar_provider_adopts_everything(self, cal_store) -> None:
        router = PushRouter(cal_store, None)
        first = FakeCalendarProvider("google", cal_store)
        second = FakeCalendarProvider("microsoft", cal_store)
        router.add_calendar_provider(first)
        router.add_calendar_provider(second)

        cal_store.create("Trip planning", PAST, PAST_END)
        cal_store.create("System prompt", PAST, PAST_END, scope="system")

        stats = router.push_calendar()

        assert stats["created"] == 1
        assert len(first.pushed[0]) == 1  # only the user event
        assert second.pushed == [[]]  # still called (tombstone flush), no dupes

    def test_every_provider_gets_a_tombstone_flush_cycle(self, cal_store) -> None:
        router = PushRouter(cal_store, None)
        first = FakeCalendarProvider("google", cal_store)
        second = FakeCalendarProvider("microsoft", cal_store)
        router.add_calendar_provider(first)
        router.add_calendar_provider(second)

        router.push_calendar()

        assert first.pushed == [[]]
        assert second.pushed == [[]]


# ---------------------------------------------------------------------------
# System event runner
# ---------------------------------------------------------------------------

class FakeSkill:
    def __init__(self, result: dict | None = None) -> None:
        self.result = result if result is not None else {"success": True}
        self.calls: list[dict] = []

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class FakeRegistry:
    def __init__(self, skills: dict) -> None:
        self._skills = skills

    def get_skill(self, name: str):
        return self._skills.get(name)


class TestSystemEventRunner:
    def _runner(self, cal_store, skill=None, lock=None) -> tuple[SystemEventRunner, FakeSkill]:
        skill = skill or FakeSkill()
        registry = FakeRegistry({"todo_ops": skill})
        runner = SystemEventRunner(
            cal_store, registry=registry, resource_lock=lock
        )
        return runner, skill

    def test_due_skill_event_fires_and_hides_itself(self, cal_store) -> None:
        cal_store.create(
            "Create shopping list",
            PAST,
            PAST_END,
            scope="system",
            action=json.dumps(
                {
                    "kind": "skill",
                    "skill": "todo_ops",
                    "params": {"action": "create", "title": "Butter", "scope": "user"},
                }
            ),
        )
        runner, skill = self._runner(cal_store)

        stats = runner.tick()

        assert stats == {"fired": 1, "errors": 0}
        assert skill.calls == [{"action": "create", "title": "Butter", "scope": "user"}]
        assert cal_store.system_due() == []  # marked → gone
        assert cal_store.search("Create shopping list") == []

    def test_catch_up_fires_events_missed_during_downtime(self, cal_store) -> None:
        cal_store.create(
            "Missed while down", PAST, PAST_END, scope="system",
            action=json.dumps({"kind": "log", "message": "hi"}),
        )
        runner, _ = self._runner(cal_store)

        assert runner.tick()["fired"] == 1
        # Second tick (already fired) does nothing — one-shot
        assert runner.tick() == {"fired": 0, "errors": 0}

    def test_future_events_are_left_alone(self, cal_store) -> None:
        cal_store.create(
            "Later", FUTURE, FUTURE_END, scope="system",
            action=json.dumps({"kind": "log"}),
        )
        runner, _ = self._runner(cal_store)

        assert runner.tick() == {"fired": 0, "errors": 0}
        assert cal_store.system_due() == []  # future → not due yet
        assert cal_store.search("Later")  # but still visible

    def test_user_events_are_not_fired_by_the_runner(self, cal_store) -> None:
        cal_store.create(
            "Human event", PAST, PAST_END,
            action=json.dumps({"kind": "log"}),
        )
        runner, skill = self._runner(cal_store)

        assert runner.tick() == {"fired": 0, "errors": 0}
        assert skill.calls == []

    def test_failed_skill_keeps_the_event_unfired(self, cal_store) -> None:
        cal_store.create(
            "Failing", PAST, PAST_END, scope="system",
            action=json.dumps({"kind": "skill", "skill": "todo_ops", "params": {}}),
        )
        runner, _ = self._runner(cal_store, skill=FakeSkill({"success": False, "error": "boom"}))

        stats = runner.tick()

        assert stats == {"fired": 0, "errors": 1}
        assert len(cal_store.system_due()) == 1  # still pending → retried

    def test_unknown_action_kind_keeps_the_event_unfired(self, cal_store) -> None:
        cal_store.create(
            "Weird", PAST, PAST_END, scope="system",
            action=json.dumps({"kind": "teleport"}),
        )
        runner, _ = self._runner(cal_store)

        stats = runner.tick()

        assert stats == {"fired": 0, "errors": 1}
        assert len(cal_store.system_due()) == 1

    def test_missing_action_still_marks_done(self, cal_store) -> None:
        cal_store.create("No payload", PAST, PAST_END, scope="system")
        runner, _ = self._runner(cal_store)

        assert runner.tick()["fired"] == 1

    def test_backs_off_while_the_user_is_chattings(self, cal_store) -> None:
        cal_store.create(
            "Prompt", PAST, PAST_END, scope="system",
            action=json.dumps({"kind": "log"}),
        )
        busy = type("Lock", (), {"acquire": lambda *a, **k: False,
                                 "release": lambda *a, **k: None})()
        runner, _ = self._runner(cal_store, lock=busy)

        assert runner.tick() == {"fired": 0, "errors": 0}
        assert len(cal_store.system_due()) == 1  # waits for the next tick


# ---------------------------------------------------------------------------
# Cadence configuration (app.yaml `background_sync:` block)
# ---------------------------------------------------------------------------

class TestBackgroundSyncConfig:
    def test_defaults_when_section_absent(self, tmp_path) -> None:
        from src.config import AppConfig
        cfg = tmp_path / "app.yaml"
        cfg.write_text("app:\n  name: test\n", encoding="utf-8")

        app = AppConfig.from_file(str(cfg))

        assert app.background_sync.push_interval_minutes == 2
        assert app.background_sync.system_event_tick_seconds == 60

    def test_values_read_from_yaml(self, tmp_path) -> None:
        from src.config import AppConfig
        cfg = tmp_path / "app.yaml"
        cfg.write_text(
            """
background_sync:
  push_interval_minutes: 7
  system_event_tick_seconds: 15
""",
            encoding="utf-8",
        )

        app = AppConfig.from_file(str(cfg))

        assert app.background_sync.push_interval_minutes == 7
        assert app.background_sync.system_event_tick_seconds == 15

    def test_values_are_clamped_to_at_least_one(self, tmp_path) -> None:
        from src.config import AppConfig
        cfg = tmp_path / "app.yaml"
        cfg.write_text(
            """
background_sync:
  push_interval_minutes: 0
  system_event_tick_seconds: -5
""",
            encoding="utf-8",
        )

        app = AppConfig.from_file(str(cfg))

        assert app.background_sync.push_interval_minutes == 1
        assert app.background_sync.system_event_tick_seconds == 1


class TestScheduleCadence:
    """The scheduler honours minutes for push and seconds for the tick."""

    class _FakeScheduler:
        def __init__(self) -> None:
            self.jobs: dict = {}

        def add_job(self, func, *, trigger, **kwargs) -> None:
            self.jobs[kwargs["id"]] = trigger

    @staticmethod
    def _host():
        from types import SimpleNamespace
        from src.main import PersonalAssistant
        scheduler = TestScheduleCadence._FakeScheduler()
        return SimpleNamespace(
            task_scheduler=SimpleNamespace(_scheduler=scheduler)
        ), scheduler, PersonalAssistant

    def test_minutes_cadence(self) -> None:
        host, scheduler, assistant = self._host()
        assistant._schedule_google_sync(host, "local_push_sync", lambda: None, 7)
        assert scheduler.jobs["local_push_sync"].interval.total_seconds() == 7 * 60

    def test_seconds_cadence_for_system_events(self) -> None:
        host, scheduler, assistant = self._host()
        assistant._schedule_google_sync(
            host, "system_event_tick", lambda: None, None, interval_seconds=15
        )
        assert scheduler.jobs["system_event_tick"].interval.total_seconds() == 15

    def test_missing_cadence_falls_back_to_one_minute(self) -> None:
        host, scheduler, assistant = self._host()
        assistant._schedule_google_sync(host, "no_cadence", lambda: None, None)
        assert scheduler.jobs["no_cadence"].interval.total_seconds() == 60
