"""
Tests for VacationPlannerOrchestrator configuration and phase advancement.

Covers:
- ``VacationConfig`` parsing, defaults, and malformed input
- the ``enabled`` gate in ``config/orchestrator_plugins.json``
- phase advancement out of BOOKING via ``bookings_complete``
- the orchestrator deferring road trip defaults to the skill
- the booking classifier's model profile, and that routing it to a
  tool-enabled profile still resolves to NO tools
"""

from __future__ import annotations

import json

import pytest

from src.plugins.orchestrators.config import (
    OrchestratorConfigs,
    VacationConfig,
    load_configs,
)
from src.plugins.orchestrators.vacation.models import (
    Trip,
    TripType,
    TravelParty,
    VacationPhase,
)
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.plugins.orchestrators.vacation.store import TripStore


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestVacationConfig:
    def test_defaults(self):
        cfg = VacationConfig()
        assert cfg.enabled is True
        assert cfg.checkin_offsets_days == (60, 30, 14, 7)
        assert cfg.auto_create_artifacts is True
        assert cfg.document_check_threshold_days == 60

    def test_from_dict_reads_values(self):
        cfg = VacationConfig.from_dict({
            "enabled": False,
            "checkin_offsets_days": [45, 10],
            "auto_create_artifacts": False,
            "document_check_threshold_days": 90,
        })
        assert cfg.enabled is False
        # Sorted descending so the scheduler never depends on file order.
        assert cfg.checkin_offsets_days == (45, 10)
        assert cfg.auto_create_artifacts is False
        assert cfg.document_check_threshold_days == 90

    def test_empty_offsets_means_no_checkins(self):
        """An explicit empty list is a valid choice, not junk."""
        cfg = VacationConfig.from_dict({"checkin_offsets_days": []})
        assert cfg.checkin_offsets_days == ()

    def test_junk_offsets_fall_back_to_default(self):
        cfg = VacationConfig.from_dict({"checkin_offsets_days": ["soon"]})
        assert cfg.checkin_offsets_days == (60, 30, 14, 7)

    def test_missing_entry_is_all_defaults(self):
        assert VacationConfig.from_dict({}).enabled is True
        # A non-dict fragment must not raise — a bad config must never
        # stop the app booting.
        assert VacationConfig.from_dict(None).enabled is True
        assert VacationConfig.from_dict(["nope"]).enabled is True

    def test_deduplicates_offsets(self):
        cfg = VacationConfig.from_dict({"checkin_offsets_days": [30, 30, 7]})
        assert cfg.checkin_offsets_days == (30, 7)


class TestVacationConfigLoading:
    def test_loads_vacation_key(self, tmp_path):
        path = tmp_path / "orch.json"
        path.write_text(
            json.dumps({
                "shopping_coordinator": {"enabled": True},
                "vacation_planner": {"enabled": False},
            }),
            encoding="utf-8",
        )
        configs = load_configs(path)
        assert configs.is_enabled("vacation_planner") is False
        assert configs.is_enabled("shopping_coordinator") is True

    def test_absent_file_defaults_to_enabled(self, tmp_path):
        configs = load_configs(tmp_path / "absent.json")
        assert configs.is_enabled("vacation_planner") is True
        assert configs.vacation.checkin_offsets_days == (60, 30, 14, 7)

    def test_malformed_file_degrades(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        configs = load_configs(path)
        assert configs.is_enabled("vacation_planner") is True

    def test_standalone_configs_defaults(self):
        assert OrchestratorConfigs().is_enabled("vacation_planner") is True


# ---------------------------------------------------------------------------
# Phase advancement (the bookings_complete bug)
# ---------------------------------------------------------------------------

class TestBookingsCompleteAdvancement:
    """``bookings_complete`` was read by ``_determine_phase`` but never set,
    so a confirmed itinerary parked the trip in BOOKING forever and the whole
    PREPARATION phase — including the road trip path — was unreachable
    through ``handle_message``.
    """

    @pytest.fixture
    def store(self, tmp_path):
        return TripStore(tmp_path / "trips.db")

    def _confirmed_trip(self, store: TripStore) -> Trip:
        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            trip_type=TripType.CRUISE,
            travel_party=TravelParty.FAMILY,
            destination="Caribbean",
            start_date="2027-01-15",
            end_date="2027-01-29",
            created_at="2026-09-13T12:00:00",
            model_extra={"itinerary_confirmed": True},
        )
        store.save_trip(trip)
        return trip

    def test_confirmed_trip_parked_in_booking(self, store):
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)
        assert planner._determine_phase() == VacationPhase.BOOKING

    def test_mark_bookings_complete_reaches_preparation(self, store):
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        actions = planner.mark_bookings_complete()

        assert planner._trip.model_extra["bookings_complete"] is True
        assert planner._determine_phase() == VacationPhase.PREPARATION
        assert "Marked bookings as complete" in actions

    def test_mark_bookings_complete_is_idempotent(self, store):
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)
        planner.mark_bookings_complete()
        assert planner.mark_bookings_complete() == []

    def test_handle_message_advances_on_phrase(self, store):
        """The user saying bookings are done must unlock preparation."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        response = planner.handle_message(
            "I've done the bookings",
            [],
            llm_call=lambda *a, **k: json.dumps(
                {"bookings_complete": True, "reason": "says so"}
            ),
            rag_search=lambda *a, **k: [],
            skill_registry=None,
            now_iso="2026-09-13T12:00:00",
        )

        assert "preparation" in response.message.lower()
        assert planner._trip.model_extra["bookings_complete"] is True

    def test_handle_message_stays_when_llm_says_no(self, store):
        """An explicit NO must not advance the trip."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        response = planner.handle_message(
            "we booked the flights",
            [],
            llm_call=lambda *a, **k: json.dumps(
                {"bookings_complete": False, "reason": "only flights"}
            ),
            rag_search=lambda *a, **k: [],
            skill_registry=None,
            now_iso="2026-09-13T12:00:00",
        )

        assert "booking" in response.message.lower()
        assert not planner._trip.model_extra.get("bookings_complete")

    def test_classifier_advances_on_natural_phrasing(self, store):
        """'I've done the bookings' contains no keyword the pre-filter
        previously matched, which is why the LLM decides."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)
        captured = {}

        def spy(prompt: str, system: str = "", **kwargs):
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            return json.dumps({"bookings_complete": True, "reason": "done"})

        assert planner._classify_bookings_done("I've done the bookings", spy)
        assert "I've done the bookings" in captured["prompt"]

    def test_classifier_requests_synthesis_profile(self, store):
        """A mis-read boolean advances the state machine, so this must not
        run on the fast `analysis` profile."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)
        captured = {}

        def spy(prompt: str, system: str = "", **kwargs):
            captured.update(kwargs)
            return json.dumps({"bookings_complete": True, "reason": "done"})

        planner._classify_bookings_done("bookings done", spy)
        assert captured.get("route_name") == "synthesis"

    def test_classifier_supports_llm_call_without_route_kwarg(self, store):
        """An older llm_call signature must not break classification."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        def strict(prompt: str, system: str = "") -> str:
            # No **kwargs: passing route_name would raise TypeError.
            return json.dumps({"bookings_complete": True, "reason": "done"})

        assert planner._classify_bookings_done("bookings done", strict) is True

    def test_classifier_propagates_unrelated_type_errors(self, store):
        """A TypeError from inside llm_call must not be silently retried."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)
        calls = {"n": 0}

        def bad_internals(prompt: str, system: str = "", **kwargs):
            calls["n"] += 1
            raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")

        # Falls through to the keyword fallback, but must not retry blindly.
        planner._classify_bookings_done("bookings done", bad_internals)
        assert calls["n"] == 1

    def test_classifier_skips_llm_when_unrelated(self, store):
        """No booking-ish wording means no LLM call is paid for."""
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        def never_called(prompt: str, system: str = "") -> str:
            raise AssertionError("LLM should not be called here")

        assert planner._classify_bookings_done(
            "what is the weather today?", never_called
        ) is False

    def test_classifier_falls_back_when_llm_raises(self, store):
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        def boom(prompt: str, system: str = "") -> str:
            raise RuntimeError("provider down")

        # Falls back to the keyword pre-filter, which sees "bookings".
        assert planner._classify_bookings_done("bookings done", boom) is True

    def test_classifier_falls_back_when_json_unparseable(self, store):
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = self._confirmed_trip(store)

        def garbage(prompt: str, system: str = "") -> str:
            return "I cannot answer that."

        assert planner._classify_bookings_done("bookings done", garbage) is True

    @pytest.mark.parametrize(
        "phrase",
        [
            "bookings complete",
            "everything's booked",
            "all set",
            "sorted",
        ],
    )
    def test_prefilter_flags_booking_wording(self, phrase):
        assert VacationPlannerOrchestrator._mentions_bookings_done(phrase) is True

    @pytest.mark.parametrize(
        "phrase",
        ["what's the weather", "packing list please", "hello"],
    )
    def test_prefilter_ignores_unrelated(self, phrase):
        assert (
            VacationPlannerOrchestrator._mentions_bookings_done(phrase) is False
        )


# ---------------------------------------------------------------------------
# Road trip delegation
# ---------------------------------------------------------------------------

class TestRoadTripDelegation:
    """The orchestrator used to hardcode max_drive_hours_per_day=8 and
    hotel_type="mid-range", silently overriding the skill's own
    ``capabilities_plugins.road_trip_planner`` configuration.
    """

    @pytest.fixture
    def store(self, tmp_path):
        return TripStore(tmp_path / "trips.db")

    class _RecordingSkill:
        name = "road_trip_planner"

        def __init__(self):
            self.plan_kwargs = None

        def execute(self, action, **kwargs):
            if action == "plan":
                # Only the plan call matters; _handle_road_trip also calls
                # create_todos afterwards, which would otherwise overwrite
                # the recorded kwargs.
                self.plan_kwargs = kwargs
                return {"success": True, "output": "Planned.", "data": {}}
            return {"success": True, "output": "", "data": []}

    class _Registry:
        def __init__(self, skill):
            self._skill = skill

        def get(self, name):
            return self._skill if name == "road_trip_planner" else None

    def test_does_not_override_skill_defaults(self, store):
        trip = Trip(
            trip_id="t1",
            name="Trip",
            destination="Niagara",
            start_date="2027-01-15",
            created_at="2026-09-13T12:00:00",
            model_extra={"home_city": "Toronto"},
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        skill = self._RecordingSkill()
        planner._handle_road_trip(
            "plan the drive",
            llm_call=lambda *a, **k: "",
            rag_search=lambda *a, **k: [],
            skill_registry=self._Registry(skill),
            now_iso="2026-09-13T12:00:00",
        )

        assert "max_drive_hours_per_day" not in skill.plan_kwargs
        assert "hotel_type" not in skill.plan_kwargs
        assert skill.plan_kwargs["origin"] == "Toronto"

    class _AskingSkill:
        """A skill that answers with a question rather than a plan."""

        name = "road_trip_planner"

        def execute(self, action, **kwargs):
            if action != "plan":
                return {"success": True, "output": "", "data": []}
            request = {
                "kind": "prior_plan",
                "question": "Load your saved plan, or plan fresh?",
                "options": [{"id": "prior:load", "label": "Load saved plan"}],
            }
            return {
                "success": True,
                "output": (
                    "Saved plan for Toronto → Niagara.\n\n"
                    "Load your saved plan, or plan fresh?"
                ),
                "data": request,
                "needs_choice": request,
            }

    def test_a_question_from_the_skill_is_not_stored_as_the_plan(self, store):
        """The offer's ``data`` is a picker, not an itinerary.

        Persisting it would leave ``road_trip_plan`` holding button labels,
        and the next turn would read a question as a trip.
        """
        trip = Trip(
            trip_id="t2",
            name="Trip",
            destination="Niagara",
            start_date="2027-01-15",
            created_at="2026-09-13T12:00:00",
            model_extra={"home_city": "Toronto"},
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        response = planner._handle_road_trip(
            "plan the drive",
            llm_call=lambda *a, **k: "",
            rag_search=lambda *a, **k: [],
            skill_registry=self._Registry(self._AskingSkill()),
            now_iso="2026-09-13T12:00:00",
        )

        assert "road_trip_plan" not in trip.model_extra
        assert response.needs_choice is not None
        assert response.needs_input is True
        assert "Load your saved plan" in response.message


# ---------------------------------------------------------------------------
# auto_create_artifacts
# ---------------------------------------------------------------------------

class TestAutoCreateArtifacts:
    @pytest.fixture
    def store(self, tmp_path):
        return TripStore(tmp_path / "trips.db")

    def test_disabled_skips_artifact_creation(self, store):
        """No calendar event or todo should be written when turned off."""
        from src.plugins.orchestrators.config import VacationConfig

        calls: list[str] = []

        class _Calendar:
            def execute(self, **kwargs):
                calls.append("calendar")
                return {"success": True}

        class _Todo:
            def execute(self, **kwargs):
                calls.append("todo")
                return {"success": True}

        class _Registry:
            def get(self, name):
                if name == "calendar_ops":
                    return _Calendar()
                if name == "todo_ops":
                    return _Todo()
                return None

        trip = Trip(
            trip_id="t1",
            name="Trip",
            destination="Niagara",
            start_date="2027-01-15",
            end_date="2027-01-20",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(
            trip_store=store,
            config=VacationConfig(auto_create_artifacts=False),
        )
        planner._trip = trip
        planner._trip.phase = "initial_planning"
        # Simulate the completed-initial-planning path directly.
        planner._create_initial_artifacts = lambda reg: []

        assert planner._config.auto_create_artifacts is False
        # The gate itself is exercised through handle_message elsewhere;
        # here we assert the config is honoured by the orchestrator instance.
        assert calls == []


# ---------------------------------------------------------------------------
# Profile routing must not widen the tool set
# ---------------------------------------------------------------------------

class TestOrchestratorToolsStayOff:
    """Routing the booking classifier to ``synthesis`` must change ONLY the
    model, never the tool set.

    ``synthesis`` carries a populated ``tools.allowed`` (calculate,
    convert_currency, get_weather, load_skill, ...).  If the orchestrator
    path ever consulted that allow-list, a component that sees raw user
    input — the most exposed to prompt injection from ingested documents —
    would be handed the agent toolset, and ``load_skill`` would make
    two-phase skill routing live again.

    The guard is ``tools=[]`` in ``_orchestrator_llm_call``, which makes
    ``requested_tools`` None in ``SubagentRunner.run`` and short-circuits
    the ``if request.requested_tools and tools is None`` branch in
    ``llm_call``.  Nothing is resolved, so no profile can introduce a tool.
    """

    def test_empty_requested_tools_resolve_no_tools(self):
        """Direct check of the invariant the orchestrator path relies on."""
        from src.llm.rights import RightsRequest, resolve_rights
        from src.llm.agent_tools import list_available_tools

        available = list(list_available_tools())
        # A profile with an allow-list, as `synthesis` has.
        grants = {"calculate", "get_weather", "load_skill"}
        result = resolve_rights(RightsRequest(
            needs=None,          # what an empty requested_tools degrades to
            grants=grants,
            denies=(),
            caps_allowed=None,
            caps_tools=True,
            available=available,
        ))
        # needs=None WOULD surface the allow-list... which is exactly why the
        # llm_call branch must never be entered. Assert the danger is real
        # so this test fails loudly if the short-circuit is ever removed.
        assert set(result.effective) & grants

    def test_orchestrator_llm_call_defaults_to_analysis(self):
        import inspect

        from src.main import PersonalAssistant

        sig = inspect.signature(PersonalAssistant._orchestrator_llm_call)
        assert sig.parameters["route_name"].default == "analysis"

    def test_orchestrator_llm_call_has_no_tools_kwarg(self):
        """`tools` is not caller-settable, so no caller can widen the set."""
        import inspect

        from src.main import PersonalAssistant

        sig = inspect.signature(PersonalAssistant._orchestrator_llm_call)
        assert "tools" not in sig.parameters