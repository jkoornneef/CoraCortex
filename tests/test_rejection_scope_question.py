"""Asking how long a rejection lasts — one question, asked only when it matters.

The three tiers already worked individually: ``dislikes`` for this trip, the
preferences page for all trips, and the removal itself for today. What was
missing was the *question* that picks between them, so nothing ever chose.

Two rules shape this, both from the user (2026-10-04):

**One question at a time.** Ask the first question, take the answer, and if
there is a follow-up ask that. A question that is answered **yes** is closed
— there is no stacked "why not?" behind it.

**Infer, don't interrogate.** "That Cici's is closed" already states the
duration: a business that has shut down is not coming back, so it is an
all-trips rejection with no question to ask. Asking a traveller to confirm
something their own sentence just said is friction for nothing. The buttons
are for the genuinely ambiguous case — "not Cici's" with no reason given.

The default when we *do* ask is ``trip``, recorded immediately, so the
traveller's rejection is honoured even if they never answer. The question can
then only widen it (to all trips) or narrow it (to today) — a rejection is
never left unrecorded because a prompt went unanswered.
"""

from __future__ import annotations

import pytest

from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from src.plugins.skills.trip_memory import (
    infer_scope,
    read_preferences,
)
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting

SCOPE_KIND = "rejection_scope"


def _skill(tmp_path, **kwargs):
    from src.llm.trip_plan import TripPlanStore

    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", TripPlanStore(":memory:"))
    kwargs.setdefault("wiki_store", WikiStore(tmp_path / "wiki"))
    return RoadTripPlannerSkill(**kwargs)


def _planned(tmp_path, **kwargs):
    skill = _skill(tmp_path, **kwargs)
    result = skill.execute(
        action="plan", origin="Scranton", destination="Philadelphia",
        travel_date="2027-01-10",
    )
    assert result["success"] is True, result["output"]
    skill.execute(action="add_stop", day=1, stop_type="food",
                  name="Cici's Pizza", duration="45 min")
    return skill


class TestScopeInference:

    @pytest.mark.parametrize("reason,expected", [
        ("that cici's is closed", "all"),
        ("Cici's has shut down", "all"),
        ("the place went bankrupt", "all"),
        ("they're permanently closed", "all"),
        ("it's no longer there", "all"),
        ("the whole chain is gone", "all"),
    ])
    def test_a_permanent_closure_is_all_trips_with_no_question(self, reason, expected):
        assert infer_scope(reason) == expected

    @pytest.mark.parametrize("reason", [
        "not this time",
        "we don't want it",
        "too heavy after the chili's",
        "I don't like it",
        "",
    ])
    def test_anything_else_is_ambiguous(self, reason):
        # ⚠️ Erring toward asking is deliberate: a wrongly-durable rejection
        # blacklists a place across every future trip, while an unnecessary
        # question costs one click.
        assert infer_scope(reason) is None

    def test_a_personal_dislike_is_not_treated_as_a_closure(self):
        # "I don't like Cici's" is not "Cici's has shut down", and collapsing
        # them would make a taste into a permanent fact.
        assert infer_scope("I don't like Cici's") is None

    def test_a_reason_that_merely_mentions_closing_is_caught_by_word_not_phrase(self):
        # Word-boundary matching only — substring would read "closed" inside
        # "enclosed" and "dislike" inside "disliked" is fine, but see below.
        assert infer_scope("the store is enclosed") != "all"


class TestTheQuestionIsOfferedOnlyWhenAmbiguous:

    def test_a_stated_closure_asks_nothing(self, tmp_path):
        skill = _planned(tmp_path)
        result = skill.execute(
            action="remove_stop", name="cici", reason="it's closed",
        )
        assert skill._pending_choice is None, (
            "the traveller already said it is closed — asking how long to "
            "remember it is a question their own sentence answered"
        )
        assert result["data"]["scope"] == "all"
        assert result["data"]["persisted_all"] is True

    def test_no_reason_asks(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        pending = skill._pending_choice
        assert pending is not None, "an unexplained rejection must ask"
        assert pending["kind"] == SCOPE_KIND

    def test_the_question_offers_exactly_three_scopes(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        labels = [
            o["label"] for o in skill._pending_choice["options"]
        ]
        assert labels == ["Just today", "This trip", "All trips"], labels

    def test_the_question_carries_the_place_it_is_about(self, tmp_path):
        # The answer has to be applied to the right place.
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        pending = skill._pending_choice
        assert "Cici's Pizza" in pending["removed"], pending

    def test_the_scope_question_offers_no_free_text(self, tmp_path):
        # There are exactly three answers. An "Other" row would be a fourth
        # the user could click and we could not resolve.
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        assert skill._pending_choice["allow_free_text"] is False

    def test_the_rejection_is_recorded_even_before_they_answer(self, tmp_path):
        # ⚠️ Default to this-trip, so an unanswered prompt cannot lose the
        # rejection. The question widens or narrows; it never gates.
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])
        assert read_preferences(skill._wiki()) == []

    def test_the_place_is_removed_regardless_of_the_answer(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        names = [
            s.get("name")
            for d in skill._current_plan["days"]
            for s in (d.get("stops") or [])
        ]
        assert "Cici's Pizza" not in names, names


class TestChoosingToday:

    def _asked(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        return skill

    def test_today_undoes_the_plan_record(self, tmp_path):
        # "Just today" means do not remember it — leaving it on `dislikes`
        # would silently blacklist a place for the rest of the trip.
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:day")
        assert "Cici's Pizza" not in (skill._current_trip_plan.dislikes or [])

    def test_today_writes_nothing_durable(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:day")
        assert read_preferences(skill._wiki()) == []

    def test_the_question_is_cleared_once_answered(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:day")
        assert skill._pending_choice is None

    def test_today_says_what_it_did(self, tmp_path):
        skill = self._asked(tmp_path)
        out = skill.execute(action="choose_scope", choice="scope:day")["output"]
        assert "today" in out.lower(), out


class TestChoosingThisTrip:

    def _asked(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        return skill

    def test_it_keeps_the_plan_record(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:trip")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])

    def test_it_writes_nothing_durable(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:trip")
        assert read_preferences(skill._wiki()) == []

    def test_the_question_is_cleared(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:trip")
        assert skill._pending_choice is None


class TestChoosingAllTrips:

    def _asked(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        return skill

    def test_it_writes_the_durable_page(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:all")
        lines = read_preferences(skill._wiki())
        assert any("Cici's Pizza" in line for line in lines), lines

    def test_the_page_really_exists(self, tmp_path):
        from src.plugins.skills.trip_memory import preferences_path

        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:all")
        assert (tmp_path / "wiki" / preferences_path()).exists()

    def test_it_keeps_the_plan_record_too(self, tmp_path):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice="scope:all")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])

    def test_it_says_it_is_durable(self, tmp_path):
        skill = self._asked(tmp_path)
        out = skill.execute(action="choose_scope", choice="scope:all")["output"]
        assert "any trip" in out, out


class TestAnsweringRobustly:

    def _asked(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        return skill

    @pytest.mark.parametrize("answer,expected_durable", [
        ("scope:all", True),
        ("scope:trip", False),
        ("scope:day", False),
    ])
    def test_each_id_resolves(self, tmp_path, answer, expected_durable):
        skill = self._asked(tmp_path)
        result = skill.execute(action="choose_scope", choice=answer)
        assert result["success"] is True, result["output"]
        wrote = bool(read_preferences(skill._wiki()))
        assert wrote is expected_durable, (answer, skill._wiki().root)

    def test_a_nonsense_answer_is_refused_and_the_question_stays(self, tmp_path):
        # Losing the question means the traveller cannot answer it any more.
        skill = self._asked(tmp_path)
        result = skill.execute(action="choose_scope", choice="purple")
        assert result["success"] is False
        assert skill._pending_choice is not None, (
            "a bad answer dropped the question instead of re-asking"
        )

    def test_an_empty_answer_is_refused(self, tmp_path):
        skill = self._asked(tmp_path)
        assert skill.execute(action="choose_scope", choice="")["success"] is False

    def test_answering_with_nothing_pending_is_refused(self, tmp_path):
        skill = _planned(tmp_path)
        result = skill.execute(action="choose_scope", choice="scope:all")
        assert result["success"] is False

    def test_the_clicked_label_resolves_through_the_picker(self, tmp_path):
        """End to end through the widget, the way Gradio will call it."""
        from src.ui.choice_picker import label_to_ref

        skill = self._asked(tmp_path)
        pending = skill._pending_choice
        labels = [o["label"] for o in pending["options"]]
        assert label_to_ref(pending, labels[2]) == "scope:all"
        skill.execute(
            action="choose_scope", choice=label_to_ref(pending, labels[2])
        )
        assert any("Cici's Pizza" in line
                   for line in read_preferences(skill._wiki()))


class TestATypedAnswerAlsoWorks:
    """The chat and email channels have no buttons — only words.

    Rejecting "all trips" as "not a valid answer" would look like the system
    ignoring the traveller, so a label or a plain word has to resolve too.
    """

    def _asked(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        return skill

    @pytest.mark.parametrize("typed,expected", [
        ("scope:all", "all"),
        ("All trips", "all"),
        ("all trips", "all"),
        ("all", "all"),
        ("forever", "all"),
        ("Just today", "day"),
        ("today", "day"),
        ("tonight", "day"),
        ("This trip", "trip"),
        ("this trip", "trip"),
        ("trip", "trip"),
    ])
    def test_a_wordy_answer_resolves(self, tmp_path, typed, expected):
        skill = self._asked(tmp_path)
        skill.execute(action="choose_scope", choice=typed)
        wrote = bool(read_preferences(skill._wiki()))
        assert wrote is (expected == "all"), (typed, skill._wiki().root)

    @pytest.mark.parametrize("nonsense", [
        "purple", "", "   ", "maybe", "I dunno",
    ])
    def test_nonsense_is_still_refused(self, tmp_path, nonsense):
        # ⚠️ Word-boundary matching, not substring: "all" inside "small" and
        # "trip" inside "tropical" must not resolve. That is the trap that made
        # the hotel picker read "Miami" as an overnight question.
        skill = self._asked(tmp_path)
        result = skill.execute(action="choose_scope", choice=nonsense)
        assert result["success"] is False, nonsense
        assert skill._pending_choice is not None, (
            f"{nonsense!r} was refused but the question was dropped with it"
        )

    @pytest.mark.parametrize("substring_trap", [
        "small", "tropical", "tripping", "todays", "allergic",
    ])
    def test_a_substring_of_an_option_is_not_an_answer(self, tmp_path, substring_trap):
        skill = self._asked(tmp_path)
        result = skill.execute(action="choose_scope", choice=substring_trap)
        assert result["success"] is False, (
            f"{substring_trap!r} resolved as a scope answer via substring "
            "matching — it only *contains* an option word"
        )


class TestOneQuestionAtATime:

    def test_answering_the_scope_offers_nothing_further(self, tmp_path):
        # ⚠️ The rule: a resolved question is closed. No stacked follow-up
        # behind a yes.
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        skill.execute(action="choose_scope", choice="scope:all")
        assert skill._pending_choice is None, (
            "answering the scope question queued another question"
        )

    def test_a_stated_closure_leaves_nothing_pending_at_all(self, tmp_path):
        skill = _planned(tmp_path)
        skill.execute(action="remove_stop", name="cici", reason="it's closed")
        assert skill._pending_choice is None
