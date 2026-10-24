"""Recorded rejections must actually stop a place being offered.

``dislikes`` on the plan, and the durable ``travel/trip-preferences.md``
page, were both *write-only* for a long time: ``remove_stop`` faithfully
appended the name, and nothing ever read it back. The ranking call builds its
candidate list from :func:`candidates_for`, which applied only the
child-venue filter. So a traveller who rejected Cici's was offered Cici's
again on the next pass — the storage worked and the behaviour did not.

These tests pin the read side: a recorded name must be removed from the
candidate list *before* the model sees it, and the removal must be
deterministic (code) rather than a request the model may or may not honour.

The whole point is that this is a **filter, not a hint**. Asking qwen3.5
"please avoid Cici's" and hoping is not enforcement; the name simply must not
be in the list, which is what :func:`candidates_for` now guarantees.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.llm.place_ranking import candidates_for, normalise_name


class _Place:
    """Minimal stand-in for :class:`~src.llm.exits.ExitPlace`."""

    def __init__(self, name, *, subtype="", category="food", distance_mi=0.0):
        self.name = name
        self.subtype = subtype
        self.category = category
        self.distance_mi = distance_mi

    def to_dict(self):
        return {"name": self.name, "subtype": self.subtype}


class _Exit:
    """Minimal stand-in for an exit object exposing ``places_in``."""

    def __init__(self, **by_category):
        self._by_category = by_category

    def places_in(self, category):
        return list(self._by_category.get(category) or [])


def _exit_with(*names, category="food"):
    return _Exit(**{category: [_Place(n, category=category) for n in names]})


class TestCandidatesExclude:

    def test_a_rejected_name_is_not_offered(self):
        # The bug in one line: before, Cici's came straight back.
        exit_ = _exit_with("Cici's Pizza", "Chili's", "Taco Bell")
        got = [p.name for p in candidates_for(exit_, "food",
                                              exclude={"Cici's Pizza"})]
        assert "Cici's Pizza" not in got, got
        assert "Chili's" in got and "Taco Bell" in got, got

    def test_matching_is_case_insensitive(self):
        exit_ = _exit_with("CICI's Pizza", "Chili's")
        got = [p.name for p in candidates_for(exit_, "food",
                                              exclude={"cici's pizza"})]
        assert got == ["Chili's"], got

    def test_snack_and_dessert_venues_are_not_dinner_candidates(self):
        exit_ = _Exit(food=[
            _Place("Clean Juice", subtype="juice bar"),
            _Place("Baskin Robbins", subtype="ice cream"),
            _Place("Burger King", subtype="quick service restaurant"),
        ])

        dinner = [p.name for p in candidates_for(exit_, "food", meal="dinner")]
        snack = [p.name for p in candidates_for(exit_, "food", meal="snack")]

        assert dinner == ["Burger King"]
        assert "Clean Juice" in snack
        assert "Baskin Robbins" in snack

    def test_the_matcher_ignores_a_leading_article(self):
        # Same tolerance normalise_name applies to model output — the record
        # and the corpus must agree on "The Cloisters" vs "Cloisters".
        exit_ = _exit_with("The Cloisters Museum and Garden", "Chili's")
        got = [p.name for p in candidates_for(exit_, "food",
                                              exclude={"Cloisters Museum and Garden"})]
        assert "The Cloisters Museum and Garden" not in got, got

    def test_whitespace_collapses(self):
        exit_ = _exit_with("Days  Inn", "Sunoco")
        got = [p.name for p in candidates_for(exit_, "food",
                                              exclude={"Days Inn"})]
        assert got == ["Sunoco"], got

    def test_an_unrelated_rejection_changes_nothing(self):
        exit_ = _exit_with("Cici's Pizza", "Chili's")
        got = [p.name for p in candidates_for(exit_, "food",
                                              exclude={"Nowhere At All"})]
        assert sorted(got) == ["Chili's", "Cici's Pizza"], got

    def test_no_exclusions_is_the_same_as_before(self):
        exit_ = _exit_with("A", "B", "C")
        assert len(candidates_for(exit_, "food")) == 3

    def test_an_empty_exclusion_set_is_harmless(self):
        exit_ = _exit_with("A", "B")
        assert len(candidates_for(exit_, "food", exclude=set())) == 2

    def test_excluding_everything_yields_an_empty_list_not_a_crash(self):
        # The overnight picker and the ranking must both cope with "nothing
        # left to offer" — that is an honest answer, not an error.
        exit_ = _exit_with("A", "B")
        assert candidates_for(exit_, "food", exclude={"A", "B"}) == []

    def test_a_brand_rejection_removes_every_branch(self):
        # "no Knights Inn" is a brand-level instruction, not one venue.
        exit_ = _exit_with("Knights Inn", "Knights Inn Suites",
                           "Fairfield Inn", category="lodging")
        got = [p.name for p in candidates_for(exit_, "lodging",
                                              exclude={"Knights Inn"})]
        assert got == ["Fairfield Inn"], got

    def test_the_child_filter_and_the_exclusion_both_apply(self):
        # They are independent: a rejected playground AND a rejected museum
        # must both go.
        exit_ = _Exit(attraction=[
            _Place("Riverside Park", subtype="park", category="attraction"),
            _Place("City Art Museum", subtype="art museum", category="attraction"),
            _Place("Kiddie Land", subtype="amusement park", category="attraction"),
        ])
        got = [p.name for p in candidates_for(exit_, "attraction",
                                              exclude={"City Art Museum"})]
        assert "Kiddie Land" not in got, "child filter did not run"
        assert "City Art Museum" not in got, "exclusion did not run"
        assert got == ["Riverside Park"], got

    def test_the_limit_is_applied_after_exclusion(self):
        # ⚠️ If the cap were applied first, excluding a near entry would
        # shrink the list instead of promoting the next one — the traveller
        # would get fewer options for having told us one is bad.
        exit_ = _exit_with("A", "B", "C", "D")
        got = [p.name for p in candidates_for(exit_, "food", limit=2,
                                              exclude={"A"})]
        assert got == ["B", "C"], got


class TestNormaliseNameIsTheSharedKey:
    """The record and the corpus must agree on one spelling rule."""

    @pytest.mark.parametrize("a,b", [
        ("Cici's Pizza", "cici's pizza"),
        ("  Days   Inn ", "Days Inn"),
        ("The Cloisters Museum", "Cloisters Museum"),
        ("A Cafe", "Cafe"),
        ("An Inn", "Inn"),
    ])
    def test_equivalent_names_share_a_key(self, a, b):
        assert normalise_name(a) == normalise_name(b)

    def test_different_names_do_not_collide(self):
        # The guard must not become so loose it drops a *different* real venue.
        assert normalise_name("Cici's Pizza") != normalise_name("Chili's")


class TestPreferenceLinesBecomeExclusions:
    """A durable preference line has to reach the filter as a *name*.

    ``travel/trip-preferences.md`` is a bullet list of prose ("does not like
    fish"). Turning that into something the code can filter on is deliberately
    conservative: only a line that names a venue the corpus also contains is
    treated as an exclusion. Everything else is guidance for the prompt, never
    a filter — guessing that "fish" means every seafood restaurant would let
    prose silently delete real places.
    """

    def test_a_line_naming_a_corpus_place_becomes_an_exclusion(self):
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        prefs = ["Avoids Cici's Pizza", "Prefers early starts"]
        got = exclusions_from_preferences(prefs, ["Cici's Pizza", "Chili's"])
        assert normalise_name("Cici's Pizza") in got, got
        # "Prefers early starts" names nothing in the corpus, so it cannot
        # become an exclusion.
        assert len(got) == 1, got

    def test_a_preference_naming_nothing_corpus_side_is_guidance_only(self):
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        got = exclusions_from_preferences(["Dislikes fish restaurants"],
                                          ["Cici's Pizza", "Chili's"])
        assert got == set(), got

    def test_empty_preferences_exclude_nothing(self):
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        assert exclusions_from_preferences([], ["Cici's Pizza"]) == set()

    def test_meal_scoped_preference_only_excludes_that_meal(self):
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        preferences = ["Avoids Clean Juice for dinner — not suitable for dinner"]
        candidates = ["Clean Juice", "Burger King"]

        assert exclusions_from_preferences(
            preferences, candidates, meal="dinner"
        ) == {normalise_name("Clean Juice")}
        assert exclusions_from_preferences(
            preferences, candidates, meal="lunch"
        ) == set()
        assert exclusions_from_preferences(preferences, candidates) == set()

    def test_plain_venue_rejection_remains_global(self):
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        preferences = ["Avoids Clean Juice — the traveller rejected it"]
        candidates = ["Clean Juice", "Burger King"]

        for meal in (None, "lunch", "dinner", "snack"):
            assert exclusions_from_preferences(
                preferences, candidates, meal=meal
            ) == {normalise_name("Clean Juice")}
