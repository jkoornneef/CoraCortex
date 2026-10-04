"""Tests for :mod:`src.llm.exit_parse`.

Two kinds of test here, deliberately:

* **Fixture replay.**  Seven real pages captured from the source and stored in
  ``tests/fixtures/exits/``.  These assert the facts that were verified by
  eye against the live pages — the counts, the categories, the hearts — so a
  markup change shows up as a failing assertion naming what moved, rather than
  as silently zero rows.
* **Synthetic markup.**  Hand-written fragments for the shapes that are rare
  or hostile: mojibake separators, a missing lead, a page that claims a count
  it does not deliver, a heart in the wrong place.

⚠️ Nothing in this file touches the network.  The fixtures are the whole
point: a test that calls out to a third-party site is a test that fails when
the site is down, is rate-limited, or has changed, and none of those are this
code's fault.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.llm.exit_parse import (
    ParseError,
    editorial_names,
    exit_number_from_url,
    highway_state_from_slug,
    order_places,
    parse_exit_page,
)
from src.llm.exits import ExitPlace

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "exits"


def _manifest() -> list[dict]:
    return json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))


def _load(tag: str) -> tuple[str, dict]:
    """Return ``(html, manifest_entry)`` for a named fixture."""
    entry = next(e for e in _manifest() if e["tag"] == tag)
    return (FIXTURE_DIR / f"{tag}.html").read_text(encoding="utf-8"), entry


def _parse(tag: str, **kw):
    html, entry = _load(tag)
    highway, state = highway_state_from_slug(entry["slug"])
    return parse_exit_page(
        html, highway=highway, state=state, url=entry["url"], **kw
    )


# ---------------------------------------------------------------------------
# Fixtures are present and honest
# ---------------------------------------------------------------------------

class TestFixtures:

    def test_manifest_not_empty(self):
        assert len(_manifest()) >= 6

    def test_every_manifest_entry_has_a_file(self):
        for entry in _manifest():
            path = FIXTURE_DIR / f"{entry['tag']}.html"
            assert path.exists(), entry["tag"]
            assert path.stat().st_size > 0

    def test_every_fixture_parses_without_error(self):
        for entry in _manifest():
            html = (FIXTURE_DIR / f"{entry['tag']}.html").read_text(encoding="utf-8")
            highway, state = highway_state_from_slug(entry["slug"])
            ex = parse_exit_page(
                html, highway=highway, state=state, url=entry["url"]
            )
            assert ex.highway == highway
            assert ex.state == state


# ---------------------------------------------------------------------------
# The dense urban page — the one with editorial hearts
# ---------------------------------------------------------------------------

class TestDenseUrbanExit:
    """I-95 exit 2, New York — 73 places across all four categories."""

    @pytest.fixture(scope="class")
    @staticmethod
    def exit():
        return _parse("i-95")

    def test_identity(self, exit):
        assert exit.highway == "i-95"
        assert exit.state == "New York"
        assert exit.exit_number == "2"
        assert exit.label() == "I-95 exit 2"

    def test_every_place_is_captured(self, exit):
        # The page's own lead says "73 places at this exit" and the JSON-LD
        # declares numberOfItems 73 while listing only 50.  The tables are the
        # source of truth and must yield all 73.
        assert len(exit.places) == 73

    def test_all_four_categories_present(self, exit):
        categories = {p.category for p in exit.places}
        assert categories == {"gas", "food", "lodging", "attraction"}

    def test_category_counts_match_the_page_headings(self, exit):
        # Headings read "Gas · 16", "Food & restaurants · 29",
        # "Hotels & stays · 13", "Things to see · 15".
        counts: dict[str, int] = {}
        for place in exit.places:
            counts[place.category] = counts.get(place.category, 0) + 1
        assert counts == {"gas": 16, "food": 29, "lodging": 13, "attraction": 15}

    def test_no_place_falls_through_to_other(self, exit):
        assert [p.name for p in exit.places if p.category == "other"] == []

    def test_six_editorial_places_flagged(self, exit):
        editorial = [p.name for p in exit.places if p.editorial]
        assert len(editorial) == 6
        assert "Bryant Park" in editorial
        assert "Empire State Building" in editorial
        assert "Morris-Jumel Mansion" in editorial

    def test_hearts_are_stripped_from_names(self, exit):
        # The heart rides in the name cell.  It is a flag, not part of the
        # name, or every search for a place fails.
        for place in exit.places:
            assert "\u2665" not in place.name
            assert "\u2661" not in place.name

    def test_editorial_places_sort_first(self, exit):
        editorial_flags = [p.editorial for p in exit.places]
        # Once an unmarked place appears, no marked one may follow.
        assert editorial_flags == sorted(editorial_flags, reverse=True)

    def test_subtypes_are_parsed(self, exit):
        by_name = {p.name: p for p in exit.places}
        assert by_name["Exxon"].subtype == "gas station"
        assert by_name["Blink"].subtype == "ev charging station"

    def test_distances_are_parsed(self, exit):
        by_name = {p.name: p for p in exit.places}
        assert by_name["Exxon"].distance_mi == pytest.approx(0.3)

    def test_at_the_exit_is_a_flag_not_a_distance(self, exit):
        at_exit = [p for p in exit.places if p.at_exit]
        assert at_exit, "expected some places described as at the exit"
        for place in at_exit:
            assert place.distance_mi is None

    def test_phone_numbers_are_detected(self, exit):
        with_phone = [p for p in exit.places if p.has_phone]
        assert len(with_phone) > 20

    def test_milepost_and_cross_streets(self, exit):
        assert exit.milepost == pytest.approx(2.0)
        assert "Harlem River Drive" in exit.cross_streets

    def test_url_and_slug(self, exit):
        assert exit.url.endswith("i-95-new-york-exit-2")
        assert exit.slug == "i-95-new-york-exit-2"


# ---------------------------------------------------------------------------
# A rural interchange with nothing beside it
# ---------------------------------------------------------------------------

class TestEmptyExit:
    """I-90 exit 0 at Lookout Pass, Idaho — a real exit with 0 places."""

    @pytest.fixture(scope="class")
    @staticmethod
    def exit():
        return _parse("i-90")

    def test_exit_still_exists(self, exit):
        assert exit.highway == "i-90"
        assert exit.state == "Idaho"
        assert exit.exit_number == "0"

    def test_no_places_is_not_an_error(self, exit):
        assert exit.places == ()

    def test_cross_streets_still_parsed(self, exit):
        assert exit.cross_streets == "Lookout Pass"

    def test_milepost_zero_is_kept(self, exit):
        # 0 is a real milepost here, not "unknown".  None is unknown.
        assert exit.milepost == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# The other fixtures, checked for the things that vary
# ---------------------------------------------------------------------------

class TestOtherFixtures:

    def test_letter_suffixed_exit(self):
        ex = _parse("letter-suffix")
        assert ex.exit_number == "15A"
        assert ex.label() == "I-10 exit 15A"
        assert ex.state == "Alabama"

    def test_us_highway(self):
        ex = _parse("us-1")
        assert ex.highway == "us-1"
        assert ex.exit_number == "10"

    def test_california_highway(self):
        ex = _parse("ca-1")
        assert ex.highway == "ca-1"
        assert ex.state == "California"

    def test_every_populated_fixture_has_places(self):
        for tag in ("i-75", "i-81", "ca-1", "us-1", "letter-suffix"):
            ex = _parse(tag)
            assert len(ex.places) > 10, tag
            assert ex.milepost is not None, tag

    def test_duplicate_places_are_real_and_kept(self):
        """The source lists two distinct "76" stations at I-95 exit 2.

        Same name, same subtype, same distance, different phone numbers — two
        genuinely different businesses.  De-duplicating on name would silently
        drop one of them, which matters because a driver picking a gas station
        needs the one that is actually open.
        """
        ex = _parse("i-95")
        stations = [p for p in ex.places if p.name == "76"]
        assert len(stations) == 2
        assert {p.has_phone for p in stations} == {True, False}

    def test_no_place_is_invented(self):
        for entry in _manifest():
            html = (FIXTURE_DIR / f"{entry['tag']}.html").read_text(encoding="utf-8")
            highway, state = highway_state_from_slug(entry["slug"])
            ex = parse_exit_page(
                html, highway=highway, state=state, url=entry["url"]
            )
            for place in ex.places:
                assert place.name.strip(), entry["tag"]
                assert place.name == place.name.strip(), entry["tag"]
                assert "\n" not in place.name, entry["tag"]


# ---------------------------------------------------------------------------
# The cap
# ---------------------------------------------------------------------------

class TestMaxPlaces:

    def test_cap_keeps_editorial_places(self):
        """Trimming to five must keep the curated ones, not an arbitrary five.

        The first five rows of the I-95 page are all "food"; the editorial
        attractions appear much later.  A cap applied before ordering would
        throw away every heart.
        """
        ex = _parse("i-95", max_places=5)
        assert len(ex.places) == 5
        assert sum(1 for p in ex.places if p.editorial) == 5

    def test_cap_of_zero_yields_nothing(self):
        assert _parse("i-95", max_places=0).places == ()

    def test_cap_above_the_total_is_a_no_op(self):
        ex = _parse("i-95", max_places=10_000)
        assert len(ex.places) == 73

    def test_cap_does_not_change_the_empty_exit(self):
        assert _parse("i-90", max_places=3).places == ()


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

class TestOrdering:

    @staticmethod
    def _p(name, **kw):
        return ExitPlace(name=name, **kw)

    def test_editorial_beats_at_exit(self):
        near = self._p("near", at_exit=True)
        loved = self._p("loved", editorial=True, distance_mi=9.0)
        assert [p.name for p in order_places([near, loved])] == ["loved", "near"]

    def test_at_exit_beats_closer(self):
        at = self._p("at", at_exit=True)
        close = self._p("close", distance_mi=0.1)
        assert [p.name for p in order_places([close, at])] == ["at", "close"]

    def test_closer_beats_further(self):
        far = self._p("far", distance_mi=5.0)
        close = self._p("close", distance_mi=0.5)
        assert [p.name for p in order_places([far, close])] == ["close", "far"]

    def test_unknown_distance_sorts_last(self):
        known = self._p("known", distance_mi=12.0)
        unknown = self._p("unknown")
        assert [p.name for p in order_places([unknown, known])] == ["known", "unknown"]

    def test_ties_break_on_name(self):
        a = self._p("aaa", distance_mi=1.0)
        b = self._p("bbb", distance_mi=1.0)
        assert [p.name for p in order_places([b, a])] == ["aaa", "bbb"]

    def test_ordering_is_stable_regardless_of_input_order(self):
        places = [
            self._p("c", distance_mi=1.0),
            self._p("a", at_exit=True),
            self._p("b", editorial=True),
        ]
        first = [p.name for p in order_places(places)]
        second = [p.name for p in order_places(list(reversed(places)))]
        assert first == second == ["b", "a", "c"]


# ---------------------------------------------------------------------------
# Slug decoding
# ---------------------------------------------------------------------------

class TestSlugDecoding:

    @pytest.mark.parametrize(
        "slug,expected",
        [
            ("i-95-new-york-exit-2", ("i-95", "New York")),
            ("i-295-florida-exit-53b", ("i-295", "Florida")),
            ("us-1-north-carolina-exit-4b", ("us-1", "North Carolina")),
            ("ca-1-california-exit-1", ("ca-1", "California")),
            ("i-90-idaho-exit-0", ("i-90", "Idaho")),
            ("i-10-alabama-exit-15a", ("i-10", "Alabama")),
            ("i-77-ohio-exit-4", ("i-77", "Ohio")),
        ],
    )
    def test_known_slugs(self, slug, expected):
        assert highway_state_from_slug(slug) == expected

    def test_multiword_state(self):
        assert highway_state_from_slug("i-95-new-jersey-exit-7") == (
            "i-95", "New Jersey",
        )

    def test_state_is_title_cased(self):
        # A lower-case state would group wrongly against one arriving from
        # anywhere else that capitalises properly.
        _, state = highway_state_from_slug("i-95-new-york-exit-2")
        assert state == "New York"
        assert state == state.title()

    @pytest.mark.parametrize(
        "slug", ["", "   ", "new-york-exit-2", "blog-post", "exit-2", "xyz-abc"],
    )
    def test_unrecognisable_slugs_return_none(self, slug):
        assert highway_state_from_slug(slug) is None

    def test_highway_without_state_returns_none(self):
        # "i-95-exit-2" leaves nothing after the designation.
        assert highway_state_from_slug("i-95-exit-2") is None

    def test_query_and_fragment_are_ignored(self):
        assert highway_state_from_slug("i-95-new-york-exit-2?utm=x#top") == (
            "i-95", "New York",
        )

    def test_exit_suffix_is_not_part_of_the_state(self):
        _, state = highway_state_from_slug("i-95-new-york-exit-12")
        assert "exit" not in state.casefold()

    def test_returns_none_rather_than_guessing(self):
        # A corridor we cannot name is a corridor we cannot store.
        assert highway_state_from_slug("some-unknown-road-exit-5") is None


class TestExitNumberFromUrl:

    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://x/guide/i-95-new-york-exit-2", "2"),
            ("https://x/guide/i-95-new-york-exit-1b-c", "1B-C"),
            ("https://x/guide/i-10-alabama-exit-15a", "15A"),
            ("https://x/guide/i-90-idaho-exit-0", "0"),
            ("https://x/guide/i-95-new-york-exit-2/", "2"),
            ("https://x/guide/i-95-new-york", ""),
            ("", ""),
        ],
    )
    def test_extraction(self, url, expected):
        assert exit_number_from_url(url) == expected


# ---------------------------------------------------------------------------
# Editorial detection
# ---------------------------------------------------------------------------

class TestEditorialNames:

    def test_prose_line_is_read(self):
        html = (
            "<p><b>Worth the stop <span class='heart'>\u2665</span>:</b> "
            "Alpha \u00b7 Beta \u00b7 Gamma</p>"
        )
        assert editorial_names(html) == {"alpha", "beta", "gamma"}

    def test_absent_prose_yields_empty(self):
        assert editorial_names("<html><body>nothing</body></html>") == set()

    def test_names_are_stripped_of_hearts(self):
        html = "<p>Worth the stop:</b> Alpha \u2665 \u00b7 Beta \u2661</p>"
        assert editorial_names(html) == {"alpha", "beta"}

    def test_real_page_prose_and_cells_agree(self):
        """The two independent signals must not disagree.

        If they ever do, one of them changed meaning and the flag would start
        marking the wrong places — silently, because nothing downstream knows
        which signal it came from.
        """
        html, entry = _load("i-95")
        ex = parse_exit_page(
            html, highway="i-95", state="New York", url=entry["url"],
        )
        prose = editorial_names(html)
        from_cells = {p.name.casefold() for p in ex.places if p.editorial}
        assert from_cells == prose


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------

class TestFailures:

    def test_unrecognisable_page_raises(self):
        with pytest.raises(ParseError):
            parse_exit_page(
                "<html><body>the site changed</body></html>",
                highway="i-5", state="California",
                url="https://x/guide/i-5-california-exit-1",
            )

    def test_empty_string_raises(self):
        with pytest.raises(ParseError):
            parse_exit_page("", highway="i-5", state="California", url="https://x/e-1")

    def test_page_without_an_exit_number_in_the_url_raises(self):
        # The number is only ever read from the URL, so a URL without one is
        # unusable rather than partially usable.
        with pytest.raises(ParseError):
            parse_exit_page(
                "<table><tr><td>Place</td><td>0.1 mi \u00b7 shop</td></tr>"
                "<tr><td>Diner</td><td>0.1 mi \u00b7 shop</td></tr></table>",
                highway="i-5", state="California",
                url="https://x/guide/i-5-california",
            )

    def test_header_only_table_with_a_declared_zero_is_an_empty_exit(self):
        # A lead saying "0 places" next to a header-only table is the empty
        # shape, not a failure — the source produces exactly this for exits
        # with nothing beside the ramps.
        ex = parse_exit_page(
            "<p class='lead'>Nothing \u00b7 0 places at this exit.</p>"
            "<table><tr><th>Place</th><th>Off the ramp</th></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-1",
        )
        assert ex.places == ()

    def test_table_with_no_rows_and_no_declared_count_raises(self):
        # The dangerous case: a table that exists but is empty, on a page that
        # never committed to a number.  Nothing distinguishes this from a
        # parser that silently stopped finding rows, so it must not pass.
        with pytest.raises(ParseError):
            parse_exit_page(
                "<p class='lead'>Somewhere \u00b7 Milepost 2</p>"
                "<table><tr><th>Place</th><th>Off the ramp</th></tr></table>",
                highway="i-5", state="California",
                url="https://x/guide/i-5-california-exit-2",
            )

    def test_table_present_but_claiming_no_places_is_not_an_error(self):
        # A lead that says "0 places" alongside a header-only table is the
        # empty-exit shape, not a broken page.
        ex = parse_exit_page(
            "<p class='lead'>Nowhere \u00b7 Milepost 4 \u00b7 0 places at this exit.</p>"
            "<table><tr><th>Place</th><th>Off the ramp</th></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-4",
        )
        assert ex.places == ()
        assert ex.milepost == pytest.approx(4.0)
        assert ex.cross_streets == "Nowhere"


# ---------------------------------------------------------------------------
# Synthetic markup: the hostile shapes
# ---------------------------------------------------------------------------

class TestSyntheticMarkup:

    def _page(self, rows: str, lead: str = "Somewhere \u00b7 Milepost 5") -> str:
        return (
            f"<h1>Exit 5 \u2014 I-5 in California</h1>"
            f"<p class='lead'>{lead} \u00b7 1 places at this exit.</p>"
            "<h2>Gas \u00b7 1</h2>"
            f"<table>{rows}</table>"
        )

    def test_mojibake_separator_still_splits(self):
        # The middle dot has been observed arriving as a replacement char.
        ex = parse_exit_page(
            "<p class='lead'>X \u00b7 Milepost 5 \u00b7 1 places at this exit.</p>"
            "<h2>Gas \u00b7 1</h2><table><tr><td>Station</td>"
            "<td>0.4 mi \ufffd gas station</td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].subtype == "gas station"
        assert ex.places[0].distance_mi == pytest.approx(0.4)

    def test_pipe_separator_still_splits(self):
        ex = parse_exit_page(
            "<p class='lead'>X \u00b7 Milepost 5 \u00b7 1 places at this exit.</p>"
            "<h2>Gas \u00b7 1</h2><table><tr><td>Station</td>"
            "<td>0.4 mi | gas station</td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].subtype == "gas station"

    def test_header_rows_are_skipped(self):
        ex = parse_exit_page(
            self._page(
                "<tr><th>Place</th><th>Off the ramp</th><th></th></tr>"
                "<tr><td>Real Place</td><td>0.1 mi \u00b7 shop</td><td></td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert [p.name for p in ex.places] == ["Real Place"]

    def test_nearby_exits_heading_does_not_become_a_category(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Real Place</td><td>0.1 mi \u00b7 shop</td><td></td></tr>"
            )
            + "<h2>Nearby exits</h2>"
              "<table><tr><td>Other</td><td>2 mi \u00b7 shop</td><td></td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert len(ex.places) == 2
        # The row after "Nearby exits" must not inherit "gas".
        assert ex.places[1].category != "gas"

    def test_missing_lead_leaves_milepost_unknown(self):
        # None means unknown; 0.0 would be a real milepost claim.
        ex = parse_exit_page(
            "<h2>Gas \u00b7 1</h2><table><tr><td>Station</td>"
            "<td>at the exit \u00b7 gas</td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.milepost is None
        assert ex.cross_streets == ""
        assert len(ex.places) == 1

    def test_entities_in_names_are_unescaped(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Smith &amp; Sons</td>"
                "<td>0.2 mi \u00b7 shop</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].name == "Smith & Sons"

    def test_html_in_a_name_is_stripped(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td><em>Trendy</em> Cafe</td>"
                "<td>0.2 mi \u00b7 cafe</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].name == "Trendy Cafe"

    def test_distance_without_a_subtype(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Lonely</td><td>3 mi</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].distance_mi == pytest.approx(3.0)
        assert ex.places[0].subtype == ""

    def test_unparseable_distance_is_none_not_a_crash(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Odd</td><td>somewhere over there</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].distance_mi is None
        assert ex.places[0].at_exit is False

    def test_multiple_words_in_a_distance_are_ignored(self):
        ex = parse_exit_page(
            self._page("<tr><td>Far</td><td>12 miles out</td></tr>"),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].distance_mi == pytest.approx(12.0)

    def test_missing_lead_but_places_present_still_parses(self):
        ex = parse_exit_page(
            "<h2>Food &amp; restaurants \u00b7 1</h2>"
            "<table><tr><td>Diner</td><td>at the exit \u00b7 diner</td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].category == "food"
        assert ex.places[0].at_exit is True

    def test_category_falls_back_to_other_not_dropped(self):
        # Losing a place because a heading changed is worse than filing it
        # loosely.
        ex = parse_exit_page(
            "<h2>Services \u00b7 1</h2>"
            "<table><tr><td>Bank</td><td>0.1 mi \u00b7 bank</td></tr></table>",
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert len(ex.places) == 1
        assert ex.places[0].category == "other"

    def test_extra_columns_are_ignored(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Wide</td><td>0.1 mi \u00b7 shop</td><td>call</td><td>extra</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert ex.places[0].name == "Wide"

    def test_single_column_row_is_skipped(self):
        ex = parse_exit_page(
            self._page(
                "<tr><td>Lonely Cell</td></tr>"
                "<tr><td>Fine</td><td>0.1 mi \u00b7 shop</td></tr>"
            ),
            highway="i-5", state="California",
            url="https://x/guide/i-5-california-exit-5",
        )
        assert [p.name for p in ex.places] == ["Fine"]
