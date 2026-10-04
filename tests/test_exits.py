"""Tests for the exits dataset: normalisation, inference, and storage.

The normalisation tests matter more than they look.  A corridor list is
human-edited config, so the spellings that arrive are whatever the person
typed that day: ``i95``, ``I-95``, ``i 95``, ``interstate 95``.  All four mean
the same road, and a normaliser that misses one makes the config look broken
with no explanation.

The inference tests matter because inference is what replaced a hand-maintained
highway list.  It reads road references off the route, and those references are
messy in ways only real data reveals: concurrent routes arrive
semicolon-joined, a drive picks up spurs, and state routes appear that have no
published exit guide at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import ExitConfig
from src.llm.exits import (
    Exit,
    ExitPlace,
    ExitStore,
    corridors_for_route,
    exit_key,
    normalise_category,
    normalise_exit_number,
    normalise_highway,
)


class FakeStep:
    """Minimal stand-in for ``RouteStep`` — only ``ref`` is read."""

    def __init__(self, ref: str) -> None:
        self.ref = ref


# ---------------------------------------------------------------------------
# Highway normalisation — the human-edited config path
# ---------------------------------------------------------------------------


class TestNormaliseHighway:
    @pytest.mark.parametrize(
        "raw",
        [
            # The spellings a person actually types.
            "i95", "I95", "i-95", "I-95", "i 95", "I 95",
            "i_95", "i.95",
            "  i-95  ",
            # Long form, with and without a separator.
            "interstate 95", "Interstate 95", "Interstate-95", "interstate95",
            "ih 95", "ih-95", "IH 95",
            # Case insensitivity.
            "I-95", "i-95",
        ],
    )
    def test_every_spelling_of_an_interstate_is_the_same_road(self, raw):
        assert normalise_highway(raw) == "i-95"

    @pytest.mark.parametrize(
        "raw",
        ["US-1", "us-1", "uS 1", "us1", "US 1"],
    )
    def test_us_route_spellings(self, raw):
        assert normalise_highway(raw) == "us-1"

    @pytest.mark.parametrize(
        "raw",
        ["CA-1", "ca-1", "ca 1", "ca1"],
    )
    def test_state_highway_spellings(self, raw):
        assert normalise_highway(raw) == "ca-1"

    def test_us_and_state_highways_are_distinct_kinds(self):
        """``us-1`` must not collapse onto ``i-1``.

        They are different roads in different states; treating them as one
        would import the wrong exits for half the country.
        """
        assert normalise_highway("US-1") == "us-1"
        assert normalise_highway("CA-1") == "ca-1"
        assert normalise_highway("I-1") == "i-1"
        assert len({normalise_highway(x) for x in ("I-1", "US-1", "CA-1")}) == 3

    @pytest.mark.parametrize(
        "raw",
        [
            # State routes have no published exit guide, so they must be
            # rejected rather than requesting URLs that do not exist.
            "MD-295", "GA-25", "PA-26",
            "GA 25 Connector",
            "US-17;GA-404 Spur",
            # Junk.
            "", None, "   ", "nonsense", "95", "-95",
            # A business loop is a different dataset, and we don't publish one.
            "interstate 95 business loop",
        ],
    )
    def test_non_importable_input_returns_none(self, raw):
        assert normalise_highway(raw) is None

    def test_none_is_distinct_from_a_number(self):
        """"0 miles" is not a road, and 0.0 must not become a highway."""
        assert normalise_highway("0") is None


class TestNormaliseExitNumber:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("27", "27"),
            ("84a", "84A"),
            ("1B-C", "1B-C"),
            ("1b-c", "1B-C"),
            ("143A-B", "143A-B"),
            ("  12a  ", "12A"),
            (" 1 B ", "1 B"),
        ],
    )
    def test_letters_are_preserved(self, raw, expected):
        """Exit numbers are not integers.

        ``27`` and ``27A`` are different exits, and ``1B-C`` is one exit, not
        two.  Collapsing either way puts a stop at the wrong place.
        """
        assert normalise_exit_number(raw) == expected

    def test_27_and_27a_are_different_exits(self):
        assert normalise_exit_number("27") != normalise_exit_number("27A")


class TestNormaliseCategory:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Gas", "gas"),
            ("Food & restaurants", "food"),
            ("Hotels & stays", "lodging"),
            ("Things to see", "attraction"),
            ("  GAS  ", "gas"),
            ("gas", "gas"),
        ],
    )
    def test_known_headings_map_to_canonical_keys(self, raw, expected):
        assert normalise_category(raw) == expected

    def test_unknown_heading_is_kept_as_other(self):
        """File it loosely rather than dropping the place.

        Losing a whole category because a heading changed is worse than a
        bucket named "other", which a human can still see and reclassify.
        """
        assert normalise_category("Something New") == "other"


# ---------------------------------------------------------------------------
# Corridor inference — the mechanism that replaced the manual list
# ---------------------------------------------------------------------------


class TestCorridorInference:
    def test_reads_highways_off_the_route(self):
        steps = [
            FakeStep("I 95"), FakeStep("I 95"),
            FakeStep("I 395"), FakeStep("I 695"),
            FakeStep("US 17"),
        ]
        assert corridors_for_route(steps) == ["i-95", "i-395", "i-695", "us-17"]

    def test_most_used_corridor_comes_first(self):
        """The trunk road is almost always the one being driven.

        On a cross-country route the interstate outnumbers every spur it
        touches by an order of magnitude, so ordering by prevalence puts the
        road that matters at the front.
        """
        steps = [FakeStep("I 95")] * 20 + [FakeStep("I 395")] * 3
        assert corridors_for_route(steps)[0] == "i-95"

    def test_concurrent_routes_are_split_on_semicolons(self):
        """OSRM sends ``"I 17;US 60"`` for a concurrent run.

        Only the first is an importable corridor; the rest are state/US routes
        that may or may not have their own dataset.  All segments are examined.
        """
        steps = [FakeStep("I 17;US 60"), FakeStep("US 17;GA 404 Spur")]
        assert set(corridors_for_route(steps)) == {"i-17", "us-17", "us-60"}

    def test_state_routes_are_dropped(self):
        """A drive down I-95 also touches MD-295, which has no exit guide."""
        steps = [FakeStep("I 95"), FakeStep("MD-295"), FakeStep("GA 25 Connector")]
        assert corridors_for_route(steps) == ["i-95"]

    def test_spur_highways_are_kept_not_filtered(self):
        """I-395 and I-695 are separate datasets and part of an I-95 drive.

        Dropping them would lose exactly the exits a traveller on that route
        can reach.  Order is not asserted beyond membership: with equal counts
        the tie-break is alphabetical, which is deterministic but arbitrary.
        """
        found = corridors_for_route([FakeStep("I 95"), FakeStep("I 395"),
                                     FakeStep("I 695")])
        assert set(found) == {"i-95", "i-395", "i-695"}
        assert len(found) == 3

    def test_empty_input_is_empty_output(self):
        assert corridors_for_route([]) == []
        assert corridors_for_route(None) == []

    def test_step_without_ref_is_skipped(self):
        assert corridors_for_route([FakeStep(""), FakeStep("I 95")]) == ["i-95"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestExitConfig:
    def test_seed_defaults_are_the_long_haul_interstates(self):
        cfg = ExitConfig()
        assert cfg.normalised_corridors() == ["i-75", "i-77", "i-81", "i-90"]

    def test_config_spellings_are_normalised(self):
        cfg = ExitConfig(corridors=["i95", "I-95", "i 95", "us1", "interstate 90"])
        assert cfg.normalised_corridors() == ["i-95", "us-1", "i-90"]

    def test_unrecognised_entry_is_dropped_not_fatal(self):
        """A typo must not raise at plan time."""
        cfg = ExitConfig(corridors=["i-95", "MD-295", "gibberish"])
        assert cfg.normalised_corridors() == ["i-95"]

    def test_empty_list_stays_empty(self):
        """An explicit empty list means "seed nothing", not "use defaults"."""
        cfg = ExitConfig(corridors=[])
        assert cfg.normalised_corridors() == []

    def test_rate_limit_defaults_to_one_per_second(self):
        """A floor, not a tunable default — see the module docstring."""
        assert ExitConfig().min_interval_s == 1.0


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _exit(number: str = "27", places: list[ExitPlace] | None = None) -> Exit:
    return Exit(
        highway="i-95",
        state="Georgia",
        exit_number=number,
        milepost=412.5,
        url=f"https://example.invalid/i-95-georgia-exit-{number}",
        cross_streets="Main St",
        places=tuple(places or []),
    )


class TestExitStore:
    @pytest.fixture
    def store(self, tmp_path):
        s = ExitStore(tmp_path / "exits.db")
        yield s
        s.close()

    def test_round_trips_an_exit_with_places(self, store):
        places = [
            ExitPlace("Chili's", category="food", subtype="restaurant",
                      distance_mi=0.3, editorial=True, has_phone=True),
            ExitPlace("Shell", category="gas", subtype="gas station", at_exit=True),
        ]
        store.add_exit(_exit("27", places))
        found = store.exits_by_number("i-95", ["27"])
        assert len(found) == 1
        assert found[0].milepost == 412.5
        assert found[0].cross_streets == "Main St"
        # Ordering is editorial-first, then at-the-exit, then nearest.
        assert [p.name for p in found[0].places] == ["Chili's", "Shell"]

    def test_places_are_ordered_with_the_nearest_and_best_first(self, store):
        """A driver wants the close, editorially-recommended place first."""
        store.add_exit(_exit("27", [
            ExitPlace("Far Hotel", category="lodging", distance_mi=7.0),
            ExitPlace("Near Cafe", category="food", distance_mi=0.2),
            ExitPlace("Must See", category="attraction", distance_mi=0.9,
                      editorial=True),
        ]))
        found = store.exits_by_number("i-95", ["27"])[0]
        # editorial first, then at-the-exit, then nearest.
        assert found.places[0].name == "Must See"

    def test_exit_key_includes_state(self, store):
        """Exit 27 exists in every state on I-95; they are different places."""
        store.add_exit(_exit("27"))
        store.add_exit(Exit(highway="i-95", state="Florida", exit_number="27",
                            milepost=900.0))
        store.recount_corridor("i-95")
        assert len(store.find_corridor("i-95")) == 2

    def test_reimport_replaces_places_rather_than_accumulating(self, store):
        """A business that closed must disappear on the next import."""
        store.add_exit(_exit("27", [ExitPlace("Closed Diner", category="food")]))
        store.add_exit(_exit("27", [ExitPlace("New Diner", category="food")]))
        names = [p.name for p in store.exits_by_number("i-95", ["27"])[0].places]
        assert names == ["New Diner"]

    def test_milepost_range_query(self, store):
        store.add_exit(Exit(highway="i-95", state="Georgia", exit_number="10",
                            milepost=100.0))
        store.add_exit(Exit(highway="i-95", state="Georgia", exit_number="20",
                            milepost=200.0))
        store.add_exit(Exit(highway="i-95", state="Georgia", exit_number="30",
                            milepost=300.0))
        found = store.exits_between_mileposts("i-95", 150, 350)
        assert [e.exit_number for e in found] == ["20", "30"]

    def test_missing_corridor_returns_empty_not_error(self, store):
        """Not having imported I-88 is a normal state, not a failure."""
        assert store.find_corridor("i-88") == []
        assert store.exits_by_number("i-88", ["1"]) == []

    def test_corridor_completeness_is_tracked(self, store):
        assert store.have_corridor("i-95") is False
        store.record_status("i-95", status="in_progress", pages_expected=883)
        assert store.have_corridor("i-95") is False
        store.record_status("i-95", status="complete", pages_expected=883,
                            pages_done=883)
        assert store.have_corridor("i-95") is True

    def test_missing_corridors_lists_only_what_is_needed(self, store):
        store.record_status("i-95", status="complete")
        assert store.missing_corridors(["i95", "i-80"]) == ["i-80"]

    def test_name_search_finds_a_preferred_brand(self, store):
        """The "we like Chili's, is there one here?" query."""
        store.add_exit(_exit("27", [
            ExitPlace("Chili's", category="food", distance_mi=0.2),
            ExitPlace("Shell", category="gas", distance_mi=0.1),
        ]))
        hits = store.search_places("chili", category="food")
        assert len(hits) == 1
        assert hits[0][1].name == "Chili's"
        assert "exit 27" in hits[0][0].lower()

    def test_search_is_case_insensitive_and_substring(self, store):
        store.add_exit(_exit("27", [ExitPlace("TEXAS ROADHOUSE", category="food")]))
        assert len(store.search_places("roadhouse")) == 1
        assert len(store.search_places("TEXAS")) == 1

    def test_search_escapes_like_wildcards(self, store):
        """A brand containing ``%`` must not match every row."""
        store.add_exit(_exit("27", [
            ExitPlace("100% Beef", category="food"),
            ExitPlace("Ordinal Cafe", category="food"),
        ]))
        assert len(store.search_places("100%")) == 1

    def test_exit_label_reads_the_way_a_driver_says_it(self, store):
        store.add_exit(_exit("27"))
        assert store.exits_by_number("i-95", ["27"])[0].label() == "I-95 exit 27"

    def test_category_filter(self, store):
        store.add_exit(_exit("27", [
            ExitPlace("Chili's", category="food"),
            ExitPlace("Pilot", category="gas"),
        ]))
        found = store.exits_by_number("i-95", ["27"])[0]
        assert [p.name for p in found.places_in("gas")] == ["Pilot"]
        assert found.places_in("lodging") == []

    def test_highway_spelling_is_flexible_at_query_time(self, store):
        """``exits_by_number("i95", ...)`` must find what ``"I-95"`` stored."""
        store.add_exit(_exit("27"))
        assert store.exits_by_number("i95", ["27"])
        assert store.find_corridor("I 95")

    def test_exit_number_lookup_is_case_insensitive(self, store):
        store.add_exit(_exit("84A"))
        assert store.exits_by_number("i-95", ["84a"])


class TestExitKey:
    def test_key_is_stable_and_lowercased(self):
        assert exit_key("I-95", "Georgia", "27") == "i-95|georgia|27"
        assert exit_key("i-95", "GEORGIA", "27") == exit_key("I-95", "georgia", "27")

    def test_different_states_are_different_keys(self):
        assert exit_key("i-95", "Georgia", "27") != exit_key("i-95", "Florida", "27")


class TestStateFilterIsCaseInsensitive:
    """A regression guard for a bug that looked like "no data imported".

    ``exits_by_number`` and ``exits_between_mileposts`` lowercased the *query*
    value but compared it against the stored title-cased value, so every
    state-filtered query returned nothing.  In step 4 that read as "this
    corridor has no exits" rather than "this query is broken", which is a much
    more expensive mistake to debug.

    The stored value stays title-cased because it is part of ``exit_key`` and is
    what gets displayed; only the comparison is relaxed.
    """

    @staticmethod
    def _store(tmp_path) -> ExitStore:
        store = ExitStore(tmp_path / "state.db")
        store.add_exit(Exit(
            highway="i-95", state="New York", exit_number="5",
            milepost=5.0, url="u", slug="s", cross_streets="", places=(),
        ))
        store.record_status("i-95", status="complete")
        return store

    @pytest.mark.parametrize("spelling", ["New York", "new york", "NEW YORK", "  New York  "])
    def test_exits_by_number_matches_any_casing(self, tmp_path, spelling):
        store = self._store(tmp_path)
        found = store.exits_by_number("i-95", ["5"], state=spelling)
        assert [(e.state, e.exit_number) for e in found] == [("New York", "5")]
        store.close()

    def test_exits_between_mileposts_matches_any_casing(self, tmp_path):
        store = self._store(tmp_path)
        for spelling in ("New York", "new york"):
            found = store.exits_between_mileposts("i-95", 0, 10, state=spelling)
            assert len(found) == 1, spelling
        store.close()

    def test_the_stored_state_is_still_title_cased(self, tmp_path):
        # Changing the stored form would change exit_key and the displayed
        # label; only the comparison is relaxed.
        store = self._store(tmp_path)
        assert store.exits_by_number("i-95", ["5"])[0].state == "New York"
        assert store.exits_by_number("i-95", ["5"], state="new york")[0].state == "New York"
        store.close()

    def test_a_genuinely_wrong_state_still_returns_nothing(self, tmp_path):
        # Case-insensitivity must not turn into "ignore the filter".
        store = self._store(tmp_path)
        assert store.exits_by_number("i-95", ["5"], state="Georgia") == []
        assert store.exits_between_mileposts("i-95", 0, 10, state="Georgia") == []
        store.close()
