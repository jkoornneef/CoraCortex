"""One calendar question per trip — asked once, then never again.

The feature, in the user's words (2026-10-05):

    "If you *create* a trip with a set date, and start time. Ask if the user
     would like to add an event to the calendar. If the user updates the start
     time (let's leave at 9:30 instead of 8:00), we would have to update the
     calendar event. But if the calendar event was created, we don't ask to
     update. We can use the gradio prompt Do you want this added to your
     calendar [Yes|No]..."

So there is exactly **one** question, and it happens at creation. Afterwards:

* an event exists → a changed departure moves it, silently;
* it does not → the traveller has already had their say, and a re-cut of the
  plan is not a new opportunity to ask.

Two design points the tests below are really about:

**The question is gated on a calendar being wired up.** ``calendar_store`` is
injected, never built on demand, so a test (or an install with calendars off)
that injects nothing gets no picker after an ordinary plan. That is also what
keeps the ~40 existing planning tests — which assert ``_pending_choice is
None`` — honest.

**The answer is recorded at *offer* time, not at reply time.** A flag that
meant "they said no" would re-ask every traveller who simply did not answer,
and a plan is re-cut many times over its life.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.llm.trip_plan import TripPlanStore
from src.plugins.skills.road_trip_planner import (
    CAL_NO,
    CAL_YES,
    CALENDAR_KIND,
    RoadTripPlannerSkill,
    calendar_answer,
    stated_start_at,
)
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting

QUESTION = "Do you want this added to your calendar? [Yes|No]"


def test_polite_schedule_edit_is_not_calendar_consent():
    assert calendar_answer(
        "Please drive about 3 hours less on November 6.",
        {"kind": CALENDAR_KIND},
    ) is None


def test_unrelated_dislike_is_not_a_calendar_answer():
    assert calendar_answer(
        "I don't like Clean Juice for dinner.",
        {"kind": CALENDAR_KIND},
    ) is None


def test_explicit_calendar_refusal_is_a_negative_answer():
    pending = {"kind": CALENDAR_KIND}
    assert calendar_answer("Don't add this trip to my calendar.", pending) is False
    assert calendar_answer("I don't want it on the calendar.", pending) is False


class _StubCalendar:
    """In-memory stand-in for ``CalendarStore``: records, never persists."""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.updated: list[tuple[str, dict]] = []
        self._events: dict[str, dict] = {}

    def create(self, summary, start_time, end_time, **kwargs):
        event_id = f"evt_test{len(self.created) + 1}"
        record = {
            "event_id": event_id,
            "summary": summary,
            "start_time": start_time,
            "end_time": end_time,
            **kwargs,
        }
        self.created.append(record)
        self._events[event_id] = dict(record)
        return SimpleNamespace(**record)

    def update(self, event_id, **fields):
        if event_id not in self._events:
            return None
        self._events[event_id].update(fields)
        self.updated.append((event_id, dict(fields)))
        return SimpleNamespace(**self._events[event_id])

    def get(self, event_id):
        record = self._events.get(event_id)
        return SimpleNamespace(**record) if record else None


class _OfflineSkill(RoadTripPlannerSkill):
    """``_extract_from_query`` calls a local model — a test never must.

    Mirrors the seam ``test_road_trip_followup_context`` uses: the extractor
    is the only part of the follow-up path that would otherwise reach for
    Ollama, and everything under test here is decided before or after it.
    """

    def _extract_from_query(self, query):
        return {}


def _skill(tmp_path, *, calendar: bool = True,
           cls: type = RoadTripPlannerSkill) -> RoadTripPlannerSkill:
    kwargs: dict = dict(
        routing_service=_StubRouting(),
        geocoding_service=_StubGeo(),
        plan_store=TripPlanStore(":memory:"),
        wiki_store=WikiStore(tmp_path / "wiki"),
    )
    if calendar:
        kwargs["calendar_store"] = _StubCalendar()
    return cls(**kwargs)


def _store(skill) -> _StubCalendar:
    return skill._calendar_store


def _plan(skill, **kwargs):
    kwargs.setdefault("origin", "Scranton")
    kwargs.setdefault("destination", "Philadelphia")
    kwargs.setdefault("travel_date", "2027-01-10")
    result = skill.execute(action="plan", **kwargs)
    assert result["success"] is True, result.get("output")
    return result


def _first_depart(skill) -> str:
    return str(skill._current_trip_plan.days[0].depart_at or "")


def _last_arrive(skill) -> str:
    return str(skill._current_trip_plan.days[-1].arrive_at or "")


class TestTheQuestionIsAskedOnceAtCreation:

    def test_a_dated_plan_with_a_start_time_offers_the_calendar(self, tmp_path):
        skill = _skill(tmp_path)
        result = _plan(skill)

        pending = skill._pending_choice
        assert pending is not None, "a dated plan should offer the calendar"
        assert pending["kind"] == CALENDAR_KIND
        assert pending["question"] == QUESTION
        assert [o["label"] for o in pending["options"]] == ["Yes", "No"]
        assert pending["allow_free_text"] is False, (
            "a Yes/No is not a question whose answer improves with prose, and "
            "an 'Other' row would be a third button with nothing behind it"
        )
        # The picker is offered to the host, and the same line is in the reply
        # for a chat channel that cannot draw buttons.
        assert result["needs_choice"] == pending
        assert QUESTION in result["output"]
        # Asked, not answered: nothing has been written to the calendar yet.
        assert _store(skill).created == []

    def test_the_question_is_offered_only_when_a_calendar_is_wired_up(self, tmp_path):
        # A skill with no calendar store must not ask — offering the event and
        # then failing on "Yes" is worse than saying nothing, and every
        # existing planning test builds the skill without one.
        skill = _skill(tmp_path, calendar=False)
        result = _plan(skill)
        assert skill._pending_choice is None
        assert "needs_choice" not in result

    def test_a_plan_with_no_date_is_not_offered(self, tmp_path):
        # No date means no start time, and an event with no start time is not
        # an event.
        skill = _skill(tmp_path)
        result = skill.execute(
            action="plan", origin="Scranton", destination="Philadelphia",
        )
        assert result["success"] is True, result.get("output")
        assert skill._pending_choice is None
        assert "needs_choice" not in result


class TestSayingYes:

    def test_a_click_creates_the_event_with_the_plans_own_times(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)

        result = skill.execute(action="choose_calendar", choice=CAL_YES)

        assert result["success"] is True, result.get("output")
        created = _store(skill).created
        assert len(created) == 1
        assert created[0]["start_time"] == _first_depart(skill)
        assert created[0]["end_time"] == _last_arrive(skill)
        assert created[0]["summary"] == skill._current_trip_plan.name
        # The link lands on the *plan*, which is what outlives the process.
        extra = skill._current_trip_plan.model_extra
        assert extra["calendar_event_id"] == created[0]["event_id"]
        assert extra["calendar_asked"] is True
        assert skill._pending_choice is None, "the question must not stay open"

    def test_a_typed_yes_takes_the_same_path_as_a_click(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)

        result = skill.execute_from_query("Yes")

        assert result["success"] is True, result.get("output")
        assert len(_store(skill).created) == 1
        assert skill._pending_choice is None

    def test_the_button_label_resolves_like_the_id(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)
        result = skill.execute(action="choose_calendar", choice="Yes")
        assert result["success"] is True, result.get("output")
        assert len(_store(skill).created) == 1

    def test_a_half_answer_keeps_the_question(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)
        result = skill.execute(action="choose_calendar", choice="sometime next week")
        assert result["success"] is False
        assert skill._pending_choice is not None, (
            "dropping the question would leave buttons on screen for "
            "something that can no longer be replied to"
        )
        assert _store(skill).created == []


class TestSayingNo:

    def test_no_creates_nothing_and_is_never_asked_again(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)

        result = skill.execute_from_query("No")

        assert result["success"] is True, result.get("output")
        assert _store(skill).created == []
        assert skill._pending_choice is None
        assert skill._current_trip_plan.model_extra["calendar_asked"] is True

        # The very next re-cut — the case that would have asked again.
        _plan(skill)
        assert skill._pending_choice is None, (
            "the traveller has already had their say; a re-cut of the plan is "
            "not a new opportunity to ask"
        )
        assert _store(skill).created == []

    def test_a_plan_never_answered_is_not_asked_again_either(self, tmp_path):
        # "Ignored" and "no" get the same treatment. The flag records the
        # question, not the answer, so re-cutting cannot re-prompt.
        skill = _skill(tmp_path)
        _plan(skill)
        assert skill._pending_choice is not None
        _plan(skill)
        assert skill._pending_choice is not None  # the same open question
        assert _store(skill).created == []


class TestTheEventFollowsTheStartTime:

    def _answered_trip(self, tmp_path) -> RoadTripPlannerSkill:
        skill = _skill(tmp_path)
        _plan(skill)
        skill.execute(action="choose_calendar", choice=CAL_YES)
        return skill

    def test_moving_the_departure_updates_the_event_without_asking(self, tmp_path):
        skill = self._answered_trip(tmp_path)
        before = _store(skill).created[0]["start_time"]
        assert before.endswith("T08:00:00"), before

        _plan(skill, start_at="09:30")

        assert skill._pending_choice is None, (
            "the event exists — the traveller already answered this question"
        )
        assert len(_store(skill).updated) == 1
        _event_id, fields = _store(skill).updated[0]
        assert fields["start_time"] == "2027-01-10T09:30:00"
        assert skill._current_trip_plan.days[0].depart_at == "2027-01-10T09:30:00"
        # And the plan's own record follows, so the next re-cut compares
        # against the truth rather than against the original offer.
        assert skill._current_trip_plan.model_extra["calendar_start"] == (
            "2027-01-10T09:30:00"
        )

    def test_a_replan_that_keeps_the_time_does_not_touch_the_store(self, tmp_path):
        skill = self._answered_trip(tmp_path)
        _plan(skill)
        assert _store(skill).updated == [], (
            "an update bumps the row and marks it dirty for the provider "
            "sync — a no-op update would push a change to Google every time "
            "the plan was re-cut"
        )

    def test_the_stated_start_time_survives_a_follow_up_replan(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill, start_at="09:30")
        context = skill._active_plan_context()
        assert context["start_at"] == "09:30", (
            "without this the next re-cut falls back to the configured "
            "earliest-on-road and quietly undoes 'leave at 9:30'"
        )

    def test_a_different_trip_does_not_inherit_the_event(self, tmp_path):
        skill = _skill(tmp_path)
        _plan(skill)
        skill.execute(action="choose_calendar", choice=CAL_YES)

        # Different endpoints: a different trip, whose event is its own.
        _plan(skill, origin="Philadelphia", destination="Scranton")

        extra = skill._current_trip_plan.model_extra
        assert "calendar_event_id" not in extra
        assert _store(skill).updated == [], (
            "the first trip's event must not be moved by the second trip"
        )
        # …and the new trip gets its own question, because it has not been asked.
        assert skill._pending_choice is not None
        assert skill._pending_choice["kind"] == CALENDAR_KIND

    def test_typing_leave_at_updates_the_event_end_to_end(self, tmp_path):
        """The whole scenario, in the traveller's own words.

        "let's leave at 9:30 instead of 8:00" must reach the plan as a
        departure, move the event, and ask nothing — the event already exists.
        """
        skill = _skill(tmp_path, cls=_OfflineSkill)
        _plan(skill)
        skill.execute(action="choose_calendar", choice=CAL_YES)
        assert _store(skill).created[0]["start_time"].endswith("T08:00:00")

        result = skill.execute_from_query("let's leave at 9:30 instead of 8:00")

        assert result["success"] is True, result.get("output")
        assert skill._current_trip_plan.days[0].depart_at == "2027-01-10T09:30:00"
        assert skill._pending_choice is None, (
            "the event exists — the traveller already answered this question"
        )
        assert len(_store(skill).updated) == 1
        assert _store(skill).updated[0][1]["start_time"] == "2027-01-10T09:30:00"

    def test_typing_leave_at_without_an_event_does_not_offer_one(self, tmp_path):
        # Said "No" earlier: the start time still changes, and nothing is
        # asked about the calendar again.
        skill = _skill(tmp_path, cls=_OfflineSkill)
        _plan(skill)
        skill.execute(action="choose_calendar", choice=CAL_NO)

        skill.execute_from_query("let's leave at 9:30 instead of 8:00")

        assert skill._current_trip_plan.days[0].depart_at == "2027-01-10T09:30:00"
        assert skill._pending_choice is None
        assert _store(skill).created == []
        assert _store(skill).updated == []


class TestReadingADepartureFromTheMessage:

    def test_a_leave_cue_carries_the_time(self):
        assert stated_start_at("let's leave at 9:30 instead of 8:00") == "09:30"
        assert stated_start_at("can we depart at 7:00?") == "07:00"
        assert stated_start_at("start at 06:15") == "06:15"

    def test_a_deadline_is_not_a_departure(self):
        # The classic deadline-vs-span confusion, in a new costume: a time the
        # traveller wants to *arrive* by must not become the time they leave.
        assert stated_start_at("be there by 17:00") == ""
        assert stated_start_at("arrive by 9:30") == ""

    def test_no_time_makes_no_claim(self):
        assert stated_start_at("make it 3 days") == ""
        assert stated_start_at("") == ""


class TestTheAnswerIsRouted:

    def test_the_host_dispatches_the_click_to_the_skill(self):
        from src.main import PersonalAssistant

        assert (
            PersonalAssistant._default_choice_action(CALENDAR_KIND)
            == "choose_calendar"
        )

    def test_the_skill_owns_a_one_word_answer_while_the_question_is_open(
        self, tmp_path
    ):
        # "no" carries no trip vocabulary at all: declined by owns_message it
        # would be reclassified and the question stranded.
        skill = _skill(tmp_path)
        _plan(skill)
        assert skill.owns_message("No") is True

    def test_the_orchestrator_carries_the_answer_to_the_skill(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )
        from src.plugins.orchestrators.vacation.store import TripStore

        skill = _skill(tmp_path)
        _plan(skill)
        assert skill._pending_choice is not None

        class _Registry:
            def get(self, name):
                return skill if name == "road_trip_planner" else None

        planner = VacationPlannerOrchestrator(
            trip_store=TripStore(tmp_path / "trips.db")
        )
        response = planner.handle_message(
            "Yes",
            [],
            llm_call=lambda *a, **k: "",
            rag_search=lambda *a, **k: [],
            skill_registry=_Registry(),
            now_iso="2026-10-05T00:00:00+00:00",
        )

        assert len(_store(skill).created) == 1, response.message
        assert skill._pending_choice is None
        assert planner.pending_choice is None
        assert "calendar" in response.message.lower()
