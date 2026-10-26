"""An all-trips rejection must survive into the *next* trip.

The scope dial on ``remove_stop`` is the difference between "not this time"
and "never again". A place that has closed, or a brand the traveller refuses
on principle, outlives the trip that taught us about it — so it belongs on
``travel/trip-preferences.md``, which ranking reads on every subsequent plan.

⚠️ **That page was write-only until now.** ``read_preferences`` and
``write_preferences`` both existed in :mod:`src.plugins.skills.trip_memory`
and nothing called either one. A rejection recorded as "all trips" would have
been acknowledged in the reply and changed nothing at all — the worst kind of
failure, because it looks like it worked.

These tests use a real :class:`WikiStore` on a tmp directory rather than a
mock, because the bug being guarded against is precisely "the write silently
did nothing": a fake store would agree with whatever the code did.
"""

from __future__ import annotations

import pytest

from src.plugins.skills.trip_memory import (
    preferences_path,
    read_preferences,
    read_venue_preferences,
    remember_venue_dislike,
    write_preferences,
)
from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting


def _skill(tmp_path, **kwargs):
    from src.llm.trip_plan import TripPlanStore

    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", TripPlanStore(":memory:"))
    kwargs.setdefault("wiki_store", WikiStore(tmp_path / "wiki"))
    return RoadTripPlannerSkill(**kwargs)


def _plan(skill):
    result = skill.execute(
        action="plan", origin="Scranton", destination="Philadelphia",
        travel_date="2027-01-10",
    )
    assert result["success"] is True, result["output"]
    return result


def _with_cicis(tmp_path):
    skill = _skill(tmp_path, llm_call=lambda p, system="": "{}")
    _plan(skill)
    skill.execute(action="add_stop", day=1, stop_type="food",
                  name="Cici's Pizza", duration="45 min")
    return skill


class TestScopeTripIsTheDefault:

    def test_the_default_writes_nothing_durable(self, tmp_path):
        # The default must stay this-trip-only, or every casual "no, not that
        # one" would follow the traveller into every future trip.
        skill = _with_cicis(tmp_path)
        result = skill.execute(action="remove_stop", name="cici")
        assert result["data"]["scope"] == "trip"
        assert result["data"]["persisted_all"] is False
        assert read_preferences(skill._wiki()) == []

    def test_it_still_records_on_the_plan(self, tmp_path):
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])

    def test_the_reply_does_not_claim_durability_it_did_not_get(self, tmp_path):
        # ⚠️ Promising "any trip" when only the plan was written is the same
        # lie as not having recorded it.
        skill = _with_cicis(tmp_path)
        out = skill.execute(action="remove_stop", name="cici")["output"]
        assert "this trip" in out, out
        assert "any trip" not in out, out


class TestScopeAllIsDurable:

    def test_it_writes_to_the_preferences_page(self, tmp_path):
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        lines = read_preferences(skill._wiki())
        assert any("Cici's Pizza" in line for line in lines), lines

    def test_the_page_actually_exists_on_disk(self, tmp_path):
        # ⚠️ The bug this file exists for: the write *reported* success while
        # writing nothing. Assert the file, not just the return value.
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        assert (tmp_path / "wiki" / preferences_path()).exists(), (
            "remove_stop said it remembered the rejection for all trips, "
            "but no preferences page was written"
        )

    def test_it_still_records_on_the_plan_too(self, tmp_path):
        # Belt and braces: the current plan must stop offering the place even
        # if the durable write fails.
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])

    def test_the_reply_claims_durability_only_when_it_happened(self, tmp_path):
        skill = _with_cicis(tmp_path)
        result = skill.execute(action="remove_stop", name="cici", scope="all")
        assert result["data"]["persisted_all"] is True
        assert "any trip" in result["output"], result["output"]

    def test_the_recorded_line_can_actually_exclude_the_place(self, tmp_path):
        """The end-to-end promise: recorded → read back → enforced.

        A durable line that is written but never matches a corpus name would
        be storage that changes nothing — the original bug, one level up.
        """
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        lines = read_preferences(skill._wiki())
        got = exclusions_from_preferences(lines, ["Cici's Pizza", "Chili's"])
        assert got, (f"the durable line {lines!r} excludes nothing — it must "
                     "name the venue to be enforceable")
        assert "cici's pizza" in got, got

    def test_a_second_rejection_does_not_discard_the_first(self, tmp_path):
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")
        skill.execute(action="remove_stop", name="sunoco", scope="all")
        lines = read_preferences(skill._wiki())
        assert any("Cici's Pizza" in line for line in lines), lines
        assert any("Sunoco" in line for line in lines), lines

    def test_recording_the_same_rejection_twice_is_idempotent(self, tmp_path):
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")
        # Put it back so it can be rejected again.
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Cici's Pizza", duration="45 min")
        skill.execute(action="remove_stop", name="cici", scope="all")
        lines = read_preferences(skill._wiki())
        assert sum("Cici's Pizza" in line for line in lines) == 1, lines

    def test_remember_false_writes_nothing_at_all(self, tmp_path):
        # "not this time" must not leak into the durable page, whatever the
        # scope says — the traveller did not ask us to remember it.
        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", remember=False,
                      scope="all")
        assert read_preferences(skill._wiki()) == []
        assert "Cici's Pizza" not in (skill._current_trip_plan.dislikes or [])

    def test_it_survives_into_a_new_trip(self, tmp_path):
        """The actual point of "all trips": a *different* plan still avoids it.

        ⚠️ Goes through the same path the planner uses — the durable line is
        only enforceable once it has been matched against a real corpus name,
        which needs the candidate list. That is why the exclusion helper takes
        ``corpus_names`` and not just the prose.
        """
        from src.llm.place_ranking import candidates_for

        skill = _with_cicis(tmp_path)
        skill.execute(action="remove_stop", name="cici", scope="all")

        # A fresh skill sharing only the wiki — a different trip entirely,
        # with an empty plan and therefore no `dislikes` at all.
        later = _skill(tmp_path, llm_call=lambda p, system="": "{}")
        assert later._rejected_names() == set(), (
            "precondition: a new trip has no plan-level rejections, so "
            "anything that still excludes Cici's came from the wiki"
        )

        class _P:
            def __init__(self, n):
                self.name = n
                self.subtype = ""
                self.distance_mi = 0.5

        class _E:
            def places_in(self, category):
                return [_P("Cici's Pizza"), _P("Chili's")]

        exit_ = _E()
        corpus_names = [p.name for p in exit_.places_in("food")]
        exclude = later._exclusions_from_lines(
            later._preference_guidance(), corpus_names
        )
        got = [p.name for p in candidates_for(exit_, "food", exclude=exclude)]
        assert "Cici's Pizza" not in got, (
            "the durable rejection did not reach the next trip's candidates"
        )
        assert "Chili's" in got, got


class TestPreferencePageContract:
    """``write_preferences`` *replaces* — callers must append, not clobber."""

    def test_an_empty_page_says_so(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        write_preferences(wiki, [])
        assert read_preferences(wiki) == []

    def test_blank_lines_are_dropped(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        write_preferences(wiki, ["Avoids X", "", "   ", "Avoids Y"])
        assert read_preferences(wiki) == ["Avoids X", "Avoids Y"]

    def test_meal_dislike_is_structured_and_survives_prose_rewrites(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        assert remember_venue_dislike(wiki, "Clean Juice", meal="dinner")

        assert read_preferences(wiki) == ["Avoids Clean Juice for dinner"]
        # Polarity and kind are part of the record now: a like is ranking
        # guidance, never an exclusion, and a chain matches by substring
        # while a venue matches whole-name (see test_venue_preferences.py).
        assert read_venue_preferences(wiki) == [
            {
                "name": "Clean Juice", "scope": "meal", "meal": "dinner",
                "polarity": "dislike", "kind": "chain", "regions": [],
            }
        ]

        write_preferences(wiki, read_preferences(wiki) + ["Prefers quick service"])
        assert read_venue_preferences(wiki) == [
            {
                "name": "Clean Juice", "scope": "meal", "meal": "dinner",
                "polarity": "dislike", "kind": "chain", "regions": [],
            }
        ]

    def test_global_dislike_is_not_limited_to_a_meal(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        write_preferences(wiki, ["Avoids Clean Juice — the traveller rejected it."])
        assert remember_venue_dislike(wiki, "Clean Juice")
        assert read_preferences(wiki) == [
            "Avoids Clean Juice — the traveller rejected it."
        ]
        assert read_venue_preferences(wiki) == [
            {
                "name": "Clean Juice", "scope": "all", "meal": "",
                "polarity": "dislike", "kind": "chain", "regions": [],
            }
        ]

    def test_reading_a_page_that_does_not_exist_is_empty_not_an_error(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        assert read_preferences(wiki) == []

    def test_a_missing_wiki_store_is_not_a_crash(self):
        assert read_preferences(None) == []
        assert write_preferences(None, ["x"]) is False
