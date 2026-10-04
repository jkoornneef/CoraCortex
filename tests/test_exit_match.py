"""Tests for :mod:`src.llm.exit_match` — the route↔exit-store join.

⚠️ **No network.**  The exit-number ranges below are copied from the real
dataset (measured from the sitemap during development) so the scoring is
exercised against realistic shapes — I-95 exit 7 existing in ten states, New
York topping out at exit 22 while Florida runs to 380 — without re-fetching
anything.

The thing these tests exist to protect is **state disambiguation**.  On I-95,
36% of exit numbers appear in more than one state, so a naive "look up exit 27"
returns six different exits and the shortlist is silently wrong.  If that
regresses to picking the first row, most of these tests fail.
"""

from __future__ import annotations

import pytest

from src.llm.exit_match import (
    ExitMatchResult,
    MatchedExit,
    ShortlistPlace,
    _lead_number,
    _score_state,
    match_exits_for_route,
    resolve_states,
)
from src.llm.exits import Exit, ExitPlace, ExitStore, set_store
from src.llm.routing import RouteStep


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _exit(highway: str, state: str, number: str, *, places=None,
          milepost: float | None = None, url: str = "") -> Exit:
    return Exit(
        highway=highway,
        state=state,
        exit_number=number,
        milepost=milepost,
        url=url or f"https://example.test/guide/{highway}-{state.lower()}-exit-{number.lower()}",
        slug=f"{highway}-{state.lower()}-exit-{number.lower()}",
        cross_streets="",
        places=tuple(places or ()),
    )


def _place(name: str, category: str = "gas", **kw) -> ExitPlace:
    defaults = dict(subtype="", distance_mi=None, at_exit=False,
                    editorial=False, has_phone=False, url="")
    defaults.update(kw)
    return ExitPlace(name=name, category=category, raw_category=category, **defaults)


def _step(ref: str, exits: str, offset_s: float) -> RouteStep:
    return RouteStep(
        distance_m=500, duration_s=30, ref=ref, exits=exits,
        maneuver="off ramp", cum_duration_s=offset_s,
    )


def _route(steps):
    """A minimal stand-in for a Route — only ``steps`` is consulted."""
    return type("FakeRoute", (), {"steps": tuple(steps), "exits": lambda self: [
        s for s in steps if s.is_exit
    ]})()


@pytest.fixture
def store(tmp_path) -> ExitStore:
    with ExitStore(tmp_path / "exits.db") as s:
        yield s


@pytest.fixture
def i95_store(store: ExitStore) -> ExitStore:
    """A store with I-95 across several states, mirroring the real ranges.

    New York 1–22, Georgia 1–109, Florida 1–380, Virginia 4–177 — and the
    small exit numbers deliberately duplicated across states so disambiguation
    is actually required.
    """
    for state, numbers in (
        ("New York", ["1a", "2", "3", "4a", "5", "6", "7a", "10", "15", "20", "22"]),
        ("Georgia", ["1", "3", "6", "7", "14", "26", "29", "36a", "49", "67", "109"]),
        ("Florida", ["1a", "2a", "3", "4", "7", "10", "15", "20", "180", "380"]),
        ("Virginia", ["4", "8", "11", "12", "20", "31", "41", "90", "177"]),
    ):
        for n in numbers:
            places = [_place(f"{n} Fuel", "gas", at_exit=True)]
            store.add_exit(_exit("i-95", state, n, places=places,
                                 milepost=float(_lead_number(n) or 0)))
    store.record_status("i-95", status="complete", pages_expected=40, pages_done=40)
    return store


# ---------------------------------------------------------------------------
# Number parsing
# ---------------------------------------------------------------------------

class TestLeadNumber:

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("27", 27), ("84A", 84), ("1B-C", 1), ("143A-B", 143),
            ("7a", 7), ("1a-b", 1),
        ],
    )
    def test_leading_integers(self, raw, expected):
        assert _lead_number(raw) == expected

    @pytest.mark.parametrize("raw", ["", "EXIT", "  ", "none", "A"])
    def test_unparseable_is_none(self, raw):
        assert _lead_number(raw) is None


# ---------------------------------------------------------------------------
# State scoring
# ---------------------------------------------------------------------------

class TestStateScoring:

    def test_tight_state_beats_a_sprawling_one(self):
        # Observed exits 10/15/20 fit New York I-95 (1-22) far better than
        # Florida I-95 (1-380), which merely happens to contain them.
        ny = list(range(1, 23))
        fl = list(range(1, 381))
        assert _score_state([10, 15, 20], ny) > _score_state([10, 15, 20], fl)

    def test_coverage_dominates(self):
        # A state containing every observed exit must beat one containing none.
        good = [10, 15, 20]
        bad = [100, 200, 300]
        assert _score_state([10, 15, 20], good) > _score_state([10, 15, 20], bad)

    def test_state_with_no_overlap_scores_zero(self):
        assert _score_state([10, 15, 20], [100, 200, 300]) == 0.0

    def test_empty_inputs_score_zero(self):
        assert _score_state([], [1, 2, 3]) == 0.0
        assert _score_state([1, 2], []) == 0.0

    def test_score_is_bounded(self):
        for observed in ([1, 2, 3], [10, 20, 30], [7]):
            for candidate in (list(range(1, 5)), list(range(1, 400))):
                score = _score_state(observed, candidate)
                assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# State resolution
# ---------------------------------------------------------------------------

class TestResolveStates:

    def test_picks_new_york_for_low_exit_numbers(self, i95_store):
        steps = [_step("I 95", "5", 100), _step("I 95", "10", 200),
                 _step("I 95", "15", 300), _step("I 95", "20", 400)]
        states, confidence, missing = resolve_states(i95_store, steps)
        assert states["i-95"] == "New York"
        assert missing == []
        assert confidence > 0.5

    def test_picks_florida_for_high_exit_numbers(self, i95_store):
        steps = [_step("I 95", "180", 100), _step("I 95", "380", 200)]
        states, _, _ = resolve_states(i95_store, steps)
        assert states["i-95"] == "Florida"

    def test_a_missing_corridor_is_reported_not_guessed(self, store):
        steps = [_step("I 88", "5", 100)]
        states, _, missing = resolve_states(store, steps)
        assert missing == ["i-88"]
        assert states.get("i-88", "") == ""

    def test_route_with_no_exits_resolves_nothing(self, i95_store):
        steps = [_step("", "", 100)]  # not an exit
        states, confidence, _ = resolve_states(i95_store, steps)
        assert states == {}
        assert confidence == 0.0

    def test_concurrent_refs_are_split(self, i95_store):
        # OSRM sends "I 17;US 60" — only the first is an importable corridor.
        store = i95_store
        for n in ("5", "10", "15"):
            store.add_exit(_exit("i-17", "Georgia", n))
        steps = [_step("I 95;US 60", "10", 100), _step("I 95;US 60", "15", 200)]
        states, _, _ = resolve_states(store, steps)
        assert "i-95" in states


# ---------------------------------------------------------------------------
# Matching a route
# ---------------------------------------------------------------------------

class TestMatchRoute:

    def test_matches_exits_in_the_chosen_state(self, i95_store):
        steps = [_step("I 95", "5", 100), _step("I 95", "10", 200),
                 _step("I 95", "15", 300)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert result.states_chosen["i-95"] == "New York"
        assert len(result.matched) == 3
        assert {m.exit.exit_number for m in result.matched} == {"5", "10", "15"}
        assert all(m.exit.state == "New York" for m in result.matched)

    def test_matched_exits_carry_a_url(self, i95_store):
        steps = [_step("I 95", "5", 100), _step("I 95", "10", 200),
                 _step("I 95", "20", 300), _step("I 95", "22", 400)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert result.matched
        assert result.matched[0].url
        assert result.matched[0].url.endswith("exit-5")

    def test_a_single_exit_number_refuses_to_guess_the_state(self, i95_store):
        """One exit cannot locate a highway.

        Exit 10 exists in New York, Florida, Georgia and Virginia.  Scored on
        that alone the gap between the best two candidates is ~0.01, so the
        match reports it cannot decide rather than picking New York and
        confidently listing the wrong gas stations.
        """
        steps = [_step("I 95", "10", 200)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert not result.matched
        assert result.states_chosen.get("i-95", "") == ""
        assert result.unresolved
        assert "could not decide" in result.unresolved[0]["reason"]

    def test_results_are_in_route_order(self, i95_store):
        # Deliberately out of order in the input.
        steps = [_step("I 95", "20", 500), _step("I 95", "5", 100),
                 _step("I 95", "10", 300)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        offsets = [m.offset_s for m in result.matched]
        assert offsets == sorted(offsets)

    def test_a_low_number_resolves_to_new_york_not_florida(self, i95_store):
        # Both states have exits 1, 3, 4, 7, 10, 15, 20.  Without
        # disambiguation this is a coin flip.
        steps = [_step("I 95", "4a", 100), _step("I 95", "5", 200),
                 _step("I 95", "6", 300), _step("I 95", "7a", 400),
                 _step("I 95", "10", 500), _step("I 95", "20", 600),
                 _step("I 95", "22", 700)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        # New York is the only state with 4a, 6, 7a and 22.
        assert result.states_chosen["i-95"] == "New York"
        assert all(m.exit.state == "New York" for m in result.matched)

    def test_unknown_exit_is_reported_not_dropped(self, i95_store):
        steps = [_step("I 95", "5", 100), _step("I 95", "999", 200),
                 _step("I 95", "10", 300)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert len(result.matched) == 2
        assert len(result.unresolved) == 1
        assert result.unresolved[0]["exit_number"] == "999"

    def test_exit_with_no_number_is_reported(self, i95_store):
        steps = [_step("I 95", "", 100)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert result.unresolved
        assert "no exit number" in result.unresolved[0]["reason"]

    def test_ambiguous_state_refuses_to_guess(self, store):
        """Two states with identical ranges are genuinely indistinguishable.

        The result must say so rather than pick one, because a confidently
        wrong state produces a confidently wrong list of restaurants.
        """
        for state in ("Alabama", "Wyoming"):
            for n in ("1", "2", "3", "4", "5", "6", "7", "8"):
                store.add_exit(_exit("i-99", state, n))
        store.record_status("i-99", status="complete")
        steps = [_step("I 99", "3", 100), _step("I 99", "5", 200)]
        result = match_exits_for_route(_route(steps), store=store)
        # No confident state chosen, nothing confidently matched.
        assert result.states_chosen.get("i-99", "") == ""
        assert result.confidence == 0.0
        assert all("could not decide" in u["reason"] for u in result.unresolved)

    def test_unimported_corridor_is_reported(self, store):
        steps = [_step("I 79", "10", 100)]
        result = match_exits_for_route(_route(steps), store=store)
        assert result.missing_corridors == ["i-79"]
        assert not result.matched

    def test_route_with_no_exits_gives_an_empty_result(self, i95_store):
        result = match_exits_for_route(_route([]), store=i95_store)
        assert not result
        assert result.matched == []
        assert result.unresolved == []

    def test_non_exit_steps_are_ignored(self, i95_store):
        steps = [RouteStep(distance_m=1, duration_s=1, ref="Main St",
                           maneuver="turn", cum_duration_s=50)]
        result = match_exits_for_route(_route(steps), store=i95_store)
        assert not result.matched


# ---------------------------------------------------------------------------
# Shortlisting places
# ---------------------------------------------------------------------------

@pytest.fixture
def rich_store(tmp_path) -> ExitStore:
    store = ExitStore(tmp_path / "rich.db")
    places = [
        _place("Sunrise Diner", "food", at_exit=True, editorial=True, subtype="diner"),
        _place("Corner Deli", "food", distance_mi=0.2, subtype="deli"),
        _place("Far Cafe", "food", distance_mi=3.0, subtype="cafe"),
        _place("Gulf", "gas", at_exit=True, subtype="gas station"),
        _place("Shell", "gas", distance_mi=0.4, subtype="gas station"),
        _place("Grand Hotel", "lodging", distance_mi=0.1, subtype="hotel"),
        _place("Historic Site", "attraction", distance_mi=1.2, editorial=True),
    ]
    store.add_exit(_exit("i-95", "New York", "5", places=places, milepost=5.0))
    store.add_exit(_exit("i-95", "New York", "10",
                         places=[_place("Later Fuel", "gas", at_exit=True)],
                         milepost=10.0))
    store.record_status("i-95", status="complete")
    return store


class TestShortlist:

    def _result(self, store):
        steps = [_step("I 95", "5", 100), _step("I 95", "10", 5000)]
        return match_exits_for_route(_route(steps), store=store)

    def test_places_between_offsets(self, rich_store):
        result = self._result(rich_store)
        between = result.places_near(0, 1000, categories=("gas", "food"))
        assert between
        assert all(p.exit.exit_number == "5" for p in between)

    def test_offset_range_excludes_far_exits(self, rich_store):
        result = self._result(rich_store)
        near = result.places_near(4000, 6000, categories=("gas",))
        assert [p.name for p in near] == ["Later Fuel"]

    def test_editorial_places_carry_their_reason(self, rich_store):
        result = self._result(rich_store)
        picks = result.places_near(0, 1000, categories=("food",))
        by_name = {p.name: p for p in picks}
        assert by_name["Sunrise Diner"].reason == "worth the stop"
        assert by_name["Corner Deli"].reason == "nearby"

    def test_at_the_exit_reason(self, rich_store):
        result = self._result(rich_store)
        picks = result.places_near(0, 1000, categories=("gas",))
        by_name = {p.name: p for p in picks}
        assert by_name["Gulf"].reason == "at the exit"

    def test_category_filter(self, rich_store):
        result = self._result(rich_store)
        gas = result.places_near(0, 1000, categories=("gas",))
        assert {p.place.category for p in gas} == {"gas"}

    def test_default_categories_exclude_lodging(self, rich_store):
        # The default is fuel and food, not hotels: a driver looking for a
        # place to eat should not be handed a hotel.
        result = self._result(rich_store)
        picks = result.places_near(0, 1000)
        assert {p.place.category for p in picks} <= {"gas", "food"}

    def test_per_exit_cap(self, rich_store):
        result = self._result(rich_store)
        picks = result.places_near(0, 1000, categories=("food",), per_exit=1)
        assert len(picks) == 1

    def test_every_place_has_a_url(self, rich_store):
        result = self._result(rich_store)
        for pick in result.places_near(0, 1000, categories=("gas", "food", "lodging")):
            assert pick.url, pick.name

    def test_exit_label_includes_state(self, rich_store):
        result = self._result(rich_store)
        pick = result.places_near(0, 1000, categories=("gas",))[0]
        assert "New York" in pick.exit_label

    def test_to_dict_is_serialisable(self, rich_store):
        result = self._result(rich_store)
        pick = result.places_near(0, 1000, categories=("gas",))[0]
        data = pick.to_dict()
        assert data["name"]
        assert data["exit"]
        assert "url" in data


# ---------------------------------------------------------------------------
# Result object behaviour
# ---------------------------------------------------------------------------

class TestResultObject:

    def test_falsy_when_nothing_matched(self):
        assert not ExitMatchResult()
        assert ExitMatchResult(matched=[object()])  # type: ignore[arg-type]

    def test_matched_exit_places_in_filters(self):
        exit_ = _exit("i-5", "California", "1", places=[
            _place("Fuel", "gas"), _place("Food", "food"),
        ])
        matched = MatchedExit(exit=exit_, route_exit_number="1", offset_s=0)
        assert len(matched.places_in("gas")) == 1
        assert len(matched.places_in()) == 2

    def test_shortlist_place_falls_back_to_the_exit_url(self):
        exit_ = _exit("i-5", "California", "1", places=[_place("Fuel", "gas")])
        pick = ShortlistPlace(place=exit_.places[0], exit=exit_, reason="nearby")
        assert pick.url == exit_.url