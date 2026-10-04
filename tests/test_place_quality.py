"""Tests for the lodging filter: what may be *offered* as a place to stop.

The corpus is raw OpenStreetMap, and a user picking an overnight from it is
choosing where to sleep. A filter that lets through a Masonic lodge or an art
gallery named "Homestead Inn" costs a wasted detour at 6pm; one that is too
aggressive throws away the chains people actually book.

Both directions are tested against **real names from the imported corpus**,
because the interesting failures are all in the awkward ones — plurals,
compounds, typos, and properties that merely sound like hotels.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.llm.place_quality import (
    age_days,
    age_phrase,
    is_offerable_lodging,
    lodging_quality,
    offerable_lodging,
)


class Place:
    """Minimal stand-in for :class:`~src.llm.exits.ExitPlace`."""

    def __init__(self, name, *, subtype="hotel", category="lodging",
                 distance_mi=None, at_exit=False, editorial=False,
                 has_phone=False, imported_at=""):
        self.name = name
        self.subtype = subtype
        self.category = category
        self.distance_mi = distance_mi
        self.at_exit = at_exit
        self.editorial = editorial
        self.has_phone = has_phone
        self.imported_at = imported_at


# ---------------------------------------------------------------------------
# Gate 1 — subtypes that only sound like lodging
# ---------------------------------------------------------------------------

class TestSubtypeRejection:

    @pytest.mark.parametrize("subtype", [
        "hotel bar", "hotel supply service",
    ])
    def test_a_business_that_sounds_like_a_hotel_is_rejected(self, subtype):
        # Real counts in the corpus: 6 x "hotel bar", 30 x "hotel supply
        # service". The name says "hotel"; the subtype says it is not a bed.
        assert not is_offerable_lodging(Place("The Hotel Bar", subtype=subtype))

    def test_a_real_hotel_subtype_survives(self):
        assert is_offerable_lodging(Place("Hampton Inn", subtype="hotel"))


# ---------------------------------------------------------------------------
# Gate 2 — name evidence
# ---------------------------------------------------------------------------

class TestNameEvidence:

    @pytest.mark.parametrize("name", [
        "Hampton Inn & Suites New Haven - South - West Haven",
        "Super 8 by Wyndham West Haven",
        "Best Western Hotels & Resorts",
        "Holiday Inn Bridgeport-trumbull-fairfield, An Ihg Hotel",
        "Residence Inn - 123 Street St, Alexandria, MD",
        "SpringHill Suites, 123 Main St, Fredericksburg, VA",
    ])
    def test_real_hotels_are_offered(self, name):
        assert is_offerable_lodging(Place(name)), name

    @pytest.mark.parametrize("name", [
        "Union Lodge No. 5 AF&AM Stamford CT",        # Masonic lodge
        "Oceanview Masonic Lodge No. 408, F&AM",
        "Boynton Lodge No.236 Free & Accepted Masons of the State of Florida",
        "West Haven Italian American Club",
        "The Italian American Club",
    ])
    def test_lodges_and_clubs_that_are_not_lodging_are_rejected(self, name):
        assert not is_offerable_lodging(Place(name)), name

    def test_a_marketing_phrase_is_not_a_property(self):
        # Appears verbatim in the corpus, filed as subtype=hotel.
        assert not is_offerable_lodging(Place("Discover luxury"))

    def test_a_bare_category_word_identifies_nothing(self):
        # "Inn" is too short and "Hotel" is exactly a category word. Neither
        # tells the traveller anything the category did not already say, and
        # offering one would waste a slot in a five-option list.
        assert not is_offerable_lodging(Place("Inn"))
        assert not is_offerable_lodging(Place("Hotel"))
        assert not is_offerable_lodging(Place("Motel"))

    def test_a_qualified_name_is_offered(self):
        assert is_offerable_lodging(Place("Hampton Inn"))

    def test_a_plural_matches_the_singular_word(self):
        # "Colwen Hotels" is a real corpus name and must be offered: matching
        # "hotels" against the word "hotel" is the fix for the 150-name
        # regression above.
        assert is_offerable_lodging(Place("Colwen Hotels"))

    @pytest.mark.parametrize("name,why", [
        ("Innisfree", "'Inn' appears only inside a longer word"),
        ("Sullivan", "no lodging word at all"),
        ("Casialodgeranch", "'lodge' appears only inside a typo'd concatenation"),
    ])
    def test_a_word_inside_another_word_is_not_evidence(self, name, why):
        assert not is_offerable_lodging(Place(name)), f"{name}: {why}"

    def test_a_non_lodging_category_is_never_offered(self):
        assert not is_offerable_lodging(Place("Waffle House", category="food"))


# ---------------------------------------------------------------------------
# ⚠️ The plural regression
# ---------------------------------------------------------------------------

class TestPluralRegression:
    """⚠️ An exact-token matcher silently dropped 150 real property names.

    Every one of these was rejected by an earlier version of the filter because
    ``hotels`` != ``hotel``. They include some of the most recognisable names in
    the corpus, so the filter was rejecting exactly the places a traveller is
    most likely to want — and doing it *quietly*, with no error anywhere.

    This is the "confident wrong answer" shape the project keeps hitting, in a
    new costume: not a fabricated venue but a **missing** one.
    """

    @pytest.mark.parametrize("name", [
        "Candlewood Suites Fredericksburg By Ihg",
        "Choice Hotels",
        "Aloft Hotels",
        "AC Hotels by Marriott",
        "Comfort Suites",
        "Baywood Hotels",
        "Anchorage Inns & Suites",
        "Apple Hostels of Philadelphia",
        "Atlantic City Resorts",
        "Sono Lodges",
        "Affordable Suites of America Stafford/Quantico, VA",
    ])
    def test_plural_property_names_are_not_dropped(self, name):
        assert is_offerable_lodging(Place(name)), (
            f"{name!r} was dropped - the matcher is comparing whole tokens "
            f"and 'hotels' != 'hotel'"
        )


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

class TestOrdering:

    def test_at_the_ramp_beats_a_mile_away(self):
        near = Place("Some Hotel", distance_mi=0.0)
        far = Place("Another Hotel", distance_mi=1.2)
        assert lodging_quality(near) < lodging_quality(far)

    def test_unknown_distance_is_treated_as_at_the_exit(self):
        # The source uses NULL for "at the exit"; it must not blow up sorting
        # or be treated as infinitely far away.
        at_exit = Place("Some Hotel", distance_mi=None, at_exit=True)
        far = Place("Another Hotel", distance_mi=3.0)
        assert lodging_quality(at_exit) < lodging_quality(far)

    def test_a_chain_outranks_an_unfamiliar_name_at_the_same_distance(self):
        chain = Place("Hampton Inn", distance_mi=1.0)
        other = Place("Wexford Inn", distance_mi=1.0)
        assert lodging_quality(chain) < lodging_quality(other)

    def test_ordering_is_deterministic_for_equal_places(self):
        # ⚠️ Load-bearing. If two properties at the same distance could swap
        # between turns, then a selection token ("3") names a different hotel
        # and the plan silently books the wrong one.
        a = Place("Alpha Inn", distance_mi=1.0)
        b = Place("Beta Inn", distance_mi=1.0)
        assert lodging_quality(a) < lodging_quality(b)
        assert sorted([b, a], key=lodging_quality) == [a, b]
        assert sorted([a, b], key=lodging_quality) == [a, b]

    def test_a_phone_number_or_editorial_heart_ranks_up(self):
        plain = Place("Wexford Inn", distance_mi=1.0)
        with_phone = Place("Wexford Inn", distance_mi=1.0, has_phone=True)
        assert lodging_quality(with_phone) < lodging_quality(plain)

    def test_sorting_never_raises_on_a_missing_distance(self):
        places = [
            Place("A Inn", distance_mi=None),
            Place("B Inn", distance_mi=0.0),
            Place("C Inn", distance_mi=2.5),
        ]
        # Would TypeError if None leaked into the comparison.
        assert len(offerable_lodging(places, limit=0)) == 3


# ---------------------------------------------------------------------------
# offerable_lodging
# ---------------------------------------------------------------------------

class TestOfferableLodging:

    def test_it_filters_and_orders_and_caps(self):
        places = [
            Place("Discover luxury"),
            Place("Zebra Inn", distance_mi=4.0),
            Place("Hampton Inn", distance_mi=1.0),
            Place("Alpha Suites", distance_mi=0.5),
            Place("Middle Lodge", distance_mi=2.0),
        ]
        got = [p.name for p in offerable_lodging(places, limit=3)]
        assert "Discover luxury" not in got
        assert len(got) == 3
        # Nearest first among non-chains; the chain outranks an equal rival.
        assert got[0] == "Alpha Suites"

    def test_limit_zero_means_everything(self):
        places = [Place(f"Hotel {i}", distance_mi=float(i)) for i in range(9)]
        assert len(offerable_lodging(places, limit=0)) == 9

    def test_it_keeps_the_place_objects_so_urls_survive(self):
        # The caller needs ``url`` for the user to check the venue, so the
        # filter must not reduce a place to a string.
        place = Place("Hampton Inn", distance_mi=0.4)
        place.url = "https://example.invalid/exit-133"
        assert offerable_lodging([place])[0].url == "https://example.invalid/exit-133"

    def test_empty_input_is_empty_output(self):
        assert offerable_lodging([], limit=5) == []
        assert offerable_lodging(None, limit=5) == []


# ---------------------------------------------------------------------------
# Staleness is labelled, never used to hide
# ---------------------------------------------------------------------------

class TestStalenessIsLabelled:

    NOW = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)

    def _at(self, days: int) -> str:
        return (self.NOW - timedelta(days=days)).isoformat()

    def test_age_days_counts_from_the_import_stamp(self):
        assert age_days(Place("Hampton Inn", imported_at=self._at(400)),
                        now=self.NOW) == 400

    def test_an_unknown_stamp_is_none_and_not_zero(self):
        # Reporting unknown as 0 days would be a confident "confirmed today",
        # which is the shape of bug this project keeps meeting.
        assert age_days(Place("Hampton Inn"), now=self.NOW) is None
        assert age_days(Place("Hampton Inn", imported_at="nonsense"),
                        now=self.NOW) is None

    def test_a_future_stamp_does_not_go_negative(self):
        assert age_days(Place("Hampton Inn", imported_at=self._at(-5)),
                        now=self.NOW) == 0

    def test_naive_stamps_are_treated_as_utc(self):
        naive = (self.NOW - timedelta(days=10)).replace(tzinfo=None).isoformat()
        assert age_days(Place("Hampton Inn", imported_at=naive),
                        now=self.NOW) == 10

    @pytest.mark.parametrize("days,expected", [
        (0, "confirmed today"),
        (1, "confirmed 1 day ago"),
        (3, "confirmed 3 days ago"),
        (21, "confirmed 3 weeks ago"),
        (200, "confirmed 7 months ago"),
        (500, "confirmed 16 months ago"),
        (700, "confirmed 2 years ago"),
    ])
    def test_the_phrase_is_human_and_honest(self, days, expected):
        place = Place("Hampton Inn", imported_at=self._at(days))
        assert age_phrase(place, now=self.NOW) == expected

    def test_an_unknown_stamp_says_so_rather_than_guessing(self):
        assert age_phrase(Place("Hampton Inn"), now=self.NOW) == "date not recorded"

    def test_old_data_is_still_offered_with_its_age_shown(self):
        # Per the product decision: label, do not expire. A hotel confirmed 14
        # months ago may have closed; that is the traveller's call.
        old = Place("Hampton Inn", distance_mi=0.4, imported_at=self._at(420))
        kept = offerable_lodging([old], limit=5)
        assert len(kept) == 1
        assert "months ago" in age_phrase(kept[0], now=self.NOW)