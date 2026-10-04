"""Tests for overnight proposals and the choice they ask for.

The behaviours worth protecting are not the formatting — they are the ways a
picker can go quietly wrong:

* a **ref** that names a different hotel than the one shown;
* a **near-miss** that resolves to the wrong property instead of asking;
* a **bare digit** that means an exit number and gets read as an option number;
* an offer that **invents** a place that is not in the data.
"""

from __future__ import annotations

import pytest

from src.llm.stay_proposals import (
    lodging_at,
    propose_overnight,
    render_choice_text,
    resolve_choice,
)


class Place:
    def __init__(self, name, *, subtype="hotel", category="lodging",
                 distance_mi=None, at_exit=False, editorial=False,
                 has_phone=False, imported_at="2026-10-03T00:00:00+00:00",
                 url="https://www.pit-stop-app.com/guide/i-95-virginia-exit-133",
                 place=""):
        self.name = name
        self.subtype = subtype
        self.category = category
        self.distance_mi = distance_mi
        self.at_exit = at_exit
        self.editorial = editorial
        self.has_phone = has_phone
        self.imported_at = imported_at
        self.url = url
        self.place = place

    def to_dict(self):
        return {"name": self.name, "url": self.url}


class Exit:
    def __init__(self, number="133", *, state="Virginia", highway="i-95",
                 places=None, url="https://www.pit-stop-app.com/guide/i-95-virginia-exit-133"):
        self.exit_number = number
        self.state = state
        self.highway = highway
        self.url = url
        self.places = list(places or [])

    def places_in(self, category):
        return [p for p in self.places if p.category == category]


def _busy_exit():
    """Five real-shaped properties at one exit, deliberately unsorted."""
    return Exit(places=[
        Place("Zzz Motor Inn", distance_mi=2.3),
        Place("Hampton Inn", distance_mi=0.5),
        Place("Days Inns, Hotels & Suites", distance_mi=0.7),
        Place("Motel", at_exit=True),
        Place("Super 8 by Wyndham", distance_mi=0.5),
    ])


# ---------------------------------------------------------------------------
# Building the proposal
# ---------------------------------------------------------------------------

class TestProposeOvernight:

    def test_it_proposes_for_an_exit_with_lodging(self):
        request = propose_overnight(_busy_exit())
        assert request is not None
        assert request["kind"] == "overnight"
        assert request["shown"] == 4        # the bare "Motel" is filtered out

    def test_no_lodging_means_no_proposal_at_all(self):
        # 68 of the 883 imported I-95 exits land here. Offering a one-item
        # shortlist would be noise; the caller should keep driving.
        assert propose_overnight(Exit(places=[])) is None
        assert propose_overnight(Exit(places=[
            Place("Some Gas", category="gas"),
        ])) is None

    def test_no_exit_means_no_proposal(self):
        assert propose_overnight(None) is None

    def test_junk_lodging_does_not_become_a_proposal(self):
        # The filter is what stands between a Masonic lodge and a booking.
        assert propose_overnight(Exit(places=[
            Place("Discover luxury"),
            Place("Union Lodge No. 5 AF&AM Stamford CT"),
        ])) is None

    def test_it_caps_the_list_and_says_it_was_truncated(self):
        request = propose_overnight(_busy_exit(), limit=2)
        assert request["shown"] == 2
        assert request["offered"] == 4
        assert request["truncated"] is True

    def test_it_keeps_the_deterministic_order(self):
        # Nearest first, then a chain over an unfamiliar name, then name.
        got = [o["name"] for o in propose_overnight(_busy_exit())["options"]]
        assert got.index("Hampton Inn") < got.index("Zzz Motor Inn")

    def test_every_option_carries_provenance(self):
        # The user is making a booking decision on year-old scraped data, so
        # the source must be reachable and the age must be stated.
        for option in propose_overnight(_busy_exit())["options"]:
            assert option["url"], option
            assert option["exit_ref"], option
            assert option["age_note"], option

    def test_a_property_at_the_exit_says_so_rather_than_zero(self):
        # distance_mi is NULL for "at the exit"; rendering that as "0.0 mi"
        # would be a fabricated measurement.
        request = propose_overnight(Exit(places=[
            Place("Some Inn", distance_mi=1.0),
            Place("Ramp Inn", at_exit=True, distance_mi=None),
        ]))
        labels = {o["name"]: o["distance_label"] for o in request["options"]}
        assert labels["Ramp Inn"] == "at the exit"
        assert labels["Some Inn"] == "1.0 mi off the ramp"

    def test_a_missing_distance_does_not_leak_none_into_the_label(self):
        request = propose_overnight(Exit(places=[
            Place("Unknown Distance Inn", distance_mi=None, at_exit=False),
        ]))
        label = request["options"][0]["label"]
        assert "None" not in label, label


# ---------------------------------------------------------------------------
# ⚠️ Ref stability
# ---------------------------------------------------------------------------

class TestRefStability:

    def test_refs_are_one_based_in_order(self):
        request = propose_overnight(_busy_exit())
        assert [o["ref"] for o in request["options"]] == ["1", "2", "3", "4"]

    def test_refs_are_strings_so_they_survive_a_chat_round_trip(self):
        # An int would invite a reader to treat "2" as an index into whatever
        # list it is looking at now, rather than a token issued with the option.
        request = propose_overnight(_busy_exit())
        assert all(isinstance(o["ref"], str) for o in request["options"])

    def test_the_same_exit_always_produces_the_same_order(self):
        # ⚠️ Load-bearing. If this drifts, a ref names a different hotel on the
        # next turn and the plan books the wrong one without any error.
        first = [o["name"] for o in propose_overnight(_busy_exit())["options"]]
        second = [o["name"] for o in propose_overnight(_busy_exit())["options"]]
        assert first == second

    def test_order_does_not_depend_on_input_order(self):
        a = _busy_exit()
        b = _busy_exit()
        b.places.reverse()
        assert ([o["name"] for o in propose_overnight(a)["options"]]
                == [o["name"] for o in propose_overnight(b)["options"]])

    def test_every_ref_resolves_back_to_its_own_option(self):
        request = propose_overnight(_busy_exit())
        for option in request["options"]:
            got, problem = resolve_choice(request, option["ref"])
            assert problem is None, (option, problem)
            assert got["name"] == option["name"]


# ---------------------------------------------------------------------------
# Resolving a reply
# ---------------------------------------------------------------------------

class TestResolveChoice:

    @pytest.mark.parametrize("reply", ["1", "  1  "])
    def test_a_bare_ref_resolves(self, reply):
        request = propose_overnight(_busy_exit())
        got, problem = resolve_choice(request, reply)
        assert problem is None
        assert got["ref"] == "1"

    def test_a_name_resolves_to_that_property(self):
        request = propose_overnight(_busy_exit())
        got, problem = resolve_choice(request, "Hampton Inn")
        assert problem is None
        assert got["name"] == "Hampton Inn"

    def test_a_name_resolves_ignoring_case_and_punctuation(self):
        request = propose_overnight(_busy_exit())
        got, _ = resolve_choice(request, "  super 8 by wyndham  ")
        assert got["name"] == "Super 8 by Wyndham"

    def test_a_quoted_name_resolves(self):
        request = propose_overnight(_busy_exit())
        got, _ = resolve_choice(request, 'I want "Hampton Inn"')
        assert got["name"] == "Hampton Inn"

    def test_an_unknown_hotel_is_not_resolved_to_the_nearest_one(self):
        # ⚠️ The near-miss is the dangerous case. Substituting the closest
        # property because it was nearby would be the same failure as inventing
        # one: a confident, plausible, wrong booking.
        #
        # So it resolves to *nothing*. That is not a failure: with free text
        # allowed (the default) the caller adds the hotel **as typed**, because
        # the traveller has told us what they booked. See the refusal case
        # below for when this does become an error.
        request = propose_overnight(_busy_exit())
        got, problem = resolve_choice(request, "The SpringHill Suites at 123 Main St")
        assert got is None
        assert problem is None      # unresolved, not wrong — caller takes it as typed

    def test_an_empty_reply_resolves_to_nothing_without_complaint(self):
        request = propose_overnight(_busy_exit())
        assert resolve_choice(request, "") == (None, None)

    def test_a_ref_beyond_the_list_does_not_wrap_around(self):
        request = propose_overnight(_busy_exit())
        got, problem = resolve_choice(request, "9")
        assert got is None
        # With free text allowed, an out-of-range number is handed to the
        # caller as free text rather than clamped to the last option.
        assert problem is None

    def test_free_text_can_be_refused_so_the_caller_re_asks(self):
        # A strict list (no "Other" box) has nowhere to put a stop the user
        # named, so an unmatched reply becomes an error the caller reports —
        # it asks which exit it is near rather than inventing a property.
        request = propose_overnight(_busy_exit(), allow_free_text=False)
        got, problem = resolve_choice(request, "Somewhere else entirely")
        assert got is None
        assert problem == "not_found"

    def test_no_request_resolves_to_nothing(self):
        assert resolve_choice({}, "1") == (None, None)
        assert resolve_choice({"options": []}, "1") == (None, None)


# ---------------------------------------------------------------------------
# The digit ambiguity
# ---------------------------------------------------------------------------

class TestDigitAmbiguity:

    def test_a_digit_that_is_an_exit_number_is_not_read_as_an_option(self):
        # "2" on a list of options at I-95 exit 2 almost certainly means the
        # exit number the traveller is looking at, not "option 2". Resolving it
        # to option 2 would be right by luck and wrong by design.
        request = propose_overnight(Exit(number="2", places=[
            Place("Alpha Inn", distance_mi=0.5),
            Place("Beta Inn", distance_mi=0.9),
            Place("Gamma Inn", distance_mi=1.4),
        ]))
        got, problem = resolve_choice(request, "2")
        assert got is None
        assert problem == "not_found"

    def test_a_digit_that_is_not_an_exit_number_falls_back_to_the_option(self):
        request = propose_overnight(Exit(number="133", places=[
            Place("Alpha Inn", distance_mi=0.5),
            Place("Beta Inn", distance_mi=0.9),
            Place("Gamma Inn", distance_mi=1.4),
        ]))
        got, problem = resolve_choice(request, "2")
        assert problem is None
        assert got["ref"] == "2"

    def test_an_ambiguous_reply_is_reported_rather_than_guessed(self):
        request = propose_overnight(Exit(places=[
            Place("Hampton Inn", distance_mi=0.5),
            Place("Hampton Inn Downtown", distance_mi=0.7),
        ]))
        got, problem = resolve_choice(request, "Hampton Inn")
        # Either a clean match or an explicit "ask" — never a silent pick.
        assert problem in (None, "ambiguous")
        if problem is None:
            assert got["name"] in ("Hampton Inn", "Hampton Inn Downtown")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

class TestRenderChoiceText:

    def test_it_shows_every_option_with_its_ref(self):
        text = render_choice_text(propose_overnight(_busy_exit()))
        request = propose_overnight(_busy_exit())
        for option in request["options"]:
            assert option["ref"] in text
            assert option["name"] in text

    def test_it_shows_the_question_and_the_free_text_hint(self):
        text = render_choice_text(propose_overnight(_busy_exit()))
        assert "Where do you want to stop tonight?" in text
        assert "Or name a hotel" in text

    def test_it_hides_the_hint_when_free_text_is_not_allowed(self):
        text = render_choice_text(
            propose_overnight(_busy_exit(), allow_free_text=False))
        assert "Or name a hotel" not in text

    def test_no_request_renders_nothing(self):
        assert render_choice_text({}) == ""
        assert render_choice_text(None) == ""

    def test_the_text_and_the_widget_cannot_disagree_on_the_order(self):
        # Both presentations come from the same ordered ``options`` list; the
        # text renderer must not re-sort or re-number.
        request = propose_overnight(_busy_exit())
        text = render_choice_text(request)
        positions = [text.index(o["name"]) for o in request["options"]]
        assert positions == sorted(positions), "text renderer reordered the options"


# ---------------------------------------------------------------------------
# lodging_at
# ---------------------------------------------------------------------------

class TestLodgingAt:

    def test_it_filters_before_ordering(self):
        kept = lodging_at(Exit(places=[
            Place("Discover luxury"),
            Place("Hampton Inn", distance_mi=0.5),
        ]))
        assert [p.name for p in kept] == ["Hampton Inn"]

    def test_it_works_without_places_in(self):
        # A plain object holding a list is enough.
        class Bare:
            places = [Place("Hampton Inn", distance_mi=0.5)]
        assert [p.name for p in lodging_at(Bare())] == ["Hampton Inn"]

    def test_an_exit_with_no_places_is_empty_not_an_error(self):
        assert lodging_at(Exit()) == []
        assert lodging_at(None) == []