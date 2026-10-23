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


class TestExitKey:
    def test_key_is_stable_and_lowercased(self):
        assert exit_key("I-95", "Georgia", "27") == "i-95|georgia|27"
        assert exit_key("i-95", "GEORGIA", "27") == exit_key("I-95", "georgia", "27")

    def test_different_states_are_different_keys(self):
        assert exit_key("i-95", "Georgia", "27") != exit_key("i-95", "Florida", "27")
