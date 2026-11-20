from concurrent.futures import Future
from types import SimpleNamespace

from src.llm.model_router import RoutedModel
from src.llm.model_routing import normalize_model
from src.llm.model_routing.prewarm import PrewarmManager


class InlineExecutor:
    def submit(self, callback, *args):
        future = Future()
        try:
            future.set_result(callback(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


class FakeLock:
    def __init__(self, available=True):
        self.available = available
        self.acquired = []

    def try_acquire(self, task_id, **kwargs):
        self.acquired.append(task_id)
        return self.available

    def release(self, task_id):
        self.acquired.remove(task_id)


class FakeState:
    def __init__(self, resident=()):
        self.resident = {
            normalize_model(model): {"size": 10, "size_vram": 10}
            for model in resident
        }
        self.loads = []
        self.unloads = []

    def snapshot(self):
        return dict(self.resident)

    def load(self, model, *, ctx=None, keep_alive=None, think=None):
        model = normalize_model(model)
        self.loads.append((model, ctx, keep_alive, think))
        self.resident[model] = {"size": 10, "size_vram": 10}
        return True

    def unload(self, model):
        model = normalize_model(model)
        self.unloads.append(model)
        self.resident.pop(model, None)
        return True


def _plan(*, prewarm=None, resident=(), verified=None, workhorse=None,
          cold_start=None, profiles=None, ctx=None):
    return SimpleNamespace(
        prewarm=prewarm or {},
        resident_set=tuple(normalize_model(model) for model in resident),
        verified_resident_set=(
            None if verified is None
            else tuple(normalize_model(model) for model in verified)
        ),
        workhorse=normalize_model(workhorse) if workhorse else None,
        cold_start=cold_start or {},
        profiles=profiles or {},
        model_ctx=lambda model: {
            normalize_model(name): value for name, value in (ctx or {}).items()
        }.get(normalize_model(model)),
    )


def test_after_call_prewarms_plan_target_with_pinned_context():
    plan = _plan(
        prewarm={"after:analysis": "ollama/synthesis"},
        resident=["ollama/synthesis"],
        verified=["ollama/synthesis"],
        ctx={"ollama/synthesis": 8192},
    )
    state = FakeState()
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.after_call("analysis")

    assert state.loads == [("synthesis:latest", 8192, "30m", None)]


def test_prewarm_confirms_verified_pair_is_resident(caplog):
    caplog.set_level("INFO")
    analysis = normalize_model("ollama/analysis")
    synthesis = normalize_model("ollama/synthesis")
    plan = _plan(
        prewarm={"after:analysis": synthesis},
        resident=[analysis, synthesis],
        verified=[analysis, synthesis],
        ctx={analysis: 4096, synthesis: 6144},
    )
    state = FakeState([analysis])
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.after_call("analysis")

    assert set(state.resident) == {analysis, synthesis}
    assert state.loads == [(synthesis, 6144, "30m", None)]
    assert "Prewarmed synthesis:latest; resident=['analysis:latest', 'synthesis:latest']" in caplog.text


def test_prewarm_warns_when_loading_target_evicts_existing_planned_model(caplog):
    analysis = normalize_model("ollama/analysis")
    synthesis = normalize_model("ollama/synthesis")
    plan = _plan(
        prewarm={"after:analysis": synthesis},
        resident=[analysis, synthesis],
        verified=[analysis, synthesis],
        ctx={analysis: 4096, synthesis: 6144},
    )

    class EvictingState(FakeState):
        def load(self, model, *, ctx=None, keep_alive=None, think=None):
            self.resident.pop(analysis, None)
            return super().load(model, ctx=ctx, keep_alive=keep_alive, think=think)

    state = EvictingState([analysis])
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.after_call("analysis")

    assert set(state.resident) == {synthesis}
    assert "did not retain planned resident model(s): analysis:latest" in caplog.text


def test_prewarm_skips_background_busy_and_resident_eviction_cases():
    plan = _plan(
        prewarm={"after:analysis": "ollama/next"},
        resident=["ollama/resident"],
        verified=["ollama/resident"],
    )
    state = FakeState(["ollama/resident"])
    lock = FakeLock()
    manager = PrewarmManager(
        state, lock, plan_provider=lambda: plan, executor=InlineExecutor()
    )
    manager.after_call("analysis", priority="background")
    manager.after_call("analysis")
    assert state.loads == []

    unavailable_lock = FakeLock(available=False)
    empty_state = FakeState()
    busy_manager = PrewarmManager(
        empty_state, unavailable_lock, plan_provider=lambda: plan,
        executor=InlineExecutor(),
    )
    busy_manager.after_call("analysis")
    assert empty_state.loads == []


def test_warm_residents_loads_missing_resident_models():
    resident = normalize_model("ollama/resident")
    plan = _plan(
        resident=[resident],
        verified=[resident],
        ctx={resident: 8192},
        profiles={"synthesis": SimpleNamespace(
            home=resident,
            think=None,
            release="resident",
        )},
    )
    state = FakeState()
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.warm_residents()

    assert state.loads == [(resident, 8192, "30m", None)]


def test_warm_profiles_loads_expert_profile_homes():
    analysis = normalize_model("ollama/analysis")
    synthesis = normalize_model("ollama/synthesis")
    plan = _plan(
        resident=[analysis],
        verified=[analysis],
        ctx={analysis: 4096, synthesis: 8192},
        profiles={
            "analysis": SimpleNamespace(home=analysis, think=None, release="resident"),
            "synthesis": SimpleNamespace(home=synthesis, think=True, release="resident"),
        },
    )
    state = FakeState([analysis])
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.warm_profiles(("analysis", "synthesis"))

    assert state.loads == [(synthesis, 8192, "30m", True)]


def test_cold_start_workhorse_uses_its_pinned_context_and_keepalive():
    workhorse = normalize_model("ollama/workhorse")
    plan = _plan(
        prewarm={"after:analysis": workhorse},
        workhorse=workhorse,
        cold_start={"model": workhorse, "ctx": 8192},
    )
    state = FakeState()
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.after_call("analysis")

    assert state.loads == [(workhorse, 8192, "30m", None)]


def test_end_turn_releases_only_touched_nonresident_excursions():
    excursion = normalize_model("ollama/strong")
    resident = normalize_model("ollama/resident")
    plan = _plan(
        prewarm={"after:turn": "ollama/resident"},
        resident=[resident], verified=[resident],
        profiles={
            "reasoning_strong": SimpleNamespace(home=excursion, release="after_turn"),
            "analysis": SimpleNamespace(home=resident, release="after_turn"),
        },
    )
    state = FakeState([excursion, resident])
    manager = PrewarmManager(
        state, FakeLock(), plan_provider=lambda: plan, executor=InlineExecutor()
    )

    manager.end_turn(SimpleNamespace(loaded={excursion, resident}))

    assert state.unloads == [excursion]
    assert state.loads == []


def test_routed_model_notifies_after_successful_call_and_unlock(monkeypatch):
    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run(self, prompt, **kwargs):
            return "ok", []

    class RecordingLock:
        config = SimpleNamespace(enabled=True)

        def __init__(self):
            self.held = False

        def acquire(self, **kwargs):
            self.held = True
            return True

        def release(self, **kwargs):
            self.held = False

    lock = RecordingLock()
    calls = []
    monkeypatch.setattr("src.llm.llmrequest.ChatAgent", FakeAgent)
    model = RoutedModel(
        provider="ollama", model="fake", resource_lock=lock,
        on_complete=lambda: calls.append(lock.held),
    )

    assert model.generate("hello") == "ok"
    assert calls == [False]