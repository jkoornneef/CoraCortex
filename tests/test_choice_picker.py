"""The clickable picker must never be able to pick the wrong thing.

The failure this guards against is quiet and expensive: the user is shown a
list of hotels, clicks one, and a *different* hotel gets booked. That happens
the moment a label is matched to a list by position — a re-sorted list, a
skipped row, or a rendering that drops one entry silently shifts every
subsequent mapping.

So the rule enforced here is: **the click carries an opaque ``ref``, and the
ref is looked up by identity, never by ordinal.** A test that only checks the
labels look nice would pass against a picker that books the wrong hotel.
"""

from __future__ import annotations

import pytest

from src.ui.choice_picker import (
    OTHER_LABEL,
    label_to_ref,
    option_labels,
    question_text,
)


def _request(**overrides):
    request = {
        "question": "Where do you want to stay the night of Jan 10?",
        "allow_free_text": True,
        "options": [
            {"ref": "a1", "name": "Days Inn", "distance_mi": 0.4,
             "age_note": "listed 3 months ago"},
            {"ref": "b2", "name": "Hampton Inn", "distance_mi": 0.6,
             "age_note": ""},
            {"ref": "c3", "name": "Fairfield Inn", "distance_mi": 1.2,
             "age_note": ""},
        ],
    }
    request.update(overrides)
    return request


class TestLabelsCarryWhatTheTravellerNeeds:

    def test_a_label_names_the_place_and_how_far(self):
        labels = option_labels(_request())
        assert labels[0].startswith("Days Inn")
        assert "0.4 mi" in labels[0]

    def test_a_label_shows_how_current_the_listing_is(self):
        # Stale data is the thing that makes a real booking wrong, so the age
        # belongs on the button, not hidden behind a link.
        labels = option_labels(_request())
        assert "listed 3 months ago" in labels[0]

    def test_a_whole_number_distance_is_not_written_as_a_decimal(self):
        labels = option_labels(_request(options=[
            {"ref": "x", "name": "Inn", "distance_mi": 1.0},
        ]))
        assert "1 mi" in labels[0]
        assert "1.0 mi" not in labels[0]

    def test_the_ref_is_never_shown_to_the_user(self):
        # The ref is an internal handle. Printing it invites the user to type
        # it, which is exactly the ambiguity the design removes.
        labels = option_labels(_request())
        assert not any("a1" in label or "b2" in label or "c3" in label
                       for label in labels)

    def test_an_option_with_no_name_is_not_offered(self):
        # Rendering a nameless row produces an unclickable blank button.
        labels = option_labels(_request(options=[
            {"ref": "a1", "name": "Days Inn"},
            {"ref": "zz", "name": ""},
        ]))
        assert "Days Inn" in labels
        assert not any("zz" in label for label in labels)

    def test_other_is_offered_last_and_only_when_allowed(self):
        assert option_labels(_request())[-1] == OTHER_LABEL
        strict = option_labels(_request(allow_free_text=False))
        assert OTHER_LABEL not in strict

    def test_nothing_to_offer_renders_nothing(self):
        # The host reads an empty list as "hide the picker", so an empty
        # result must not leave a lone "Other" button on screen.
        assert option_labels(_request(options=[])) == []
        assert option_labels(None) == []


class TestTheRefIsResolvedByIdentity:

    def test_each_label_maps_back_to_its_own_ref(self):
        request = _request()
        for label, ref in zip(option_labels(request), ("a1", "b2", "c3")):
            assert label_to_ref(request, label) == ref

    def test_a_skipped_row_does_not_shift_the_later_ones(self):
        # ⚠️ The exact hazard. An unnamed option in the middle used to consume
        # an index, so clicking "Fairfield Inn" would have resolved to whatever
        # ref happened to be at that position — booking the wrong hotel while
        # the UI looked perfectly correct.
        request = _request(options=[
            {"ref": "a1", "name": "Days Inn"},
            {"ref": "skip", "name": ""},
            {"ref": "c3", "name": "Fairfield Inn"},
        ])
        labels = [l for l in option_labels(request) if l != OTHER_LABEL]
        assert label_to_ref(request, labels[-1]) == "c3"

    def test_reordering_the_list_reorders_the_refs_with_it(self):
        # If refs were positional, a re-sort would silently cross-wire the
        # buttons. Resolving by identity means the mapping follows the data.
        request = _request(options=[
            {"ref": "c3", "name": "Fairfield Inn", "distance_mi": 1.2},
            {"ref": "a1", "name": "Days Inn", "distance_mi": 0.4},
        ])
        labels = option_labels(request)
        assert label_to_ref(request, labels[0]) == "c3"
        assert label_to_ref(request, labels[1]) == "a1"

    def test_other_maps_to_the_sentinel_not_to_a_ref(self):
        assert label_to_ref(_request(), OTHER_LABEL) == OTHER_LABEL

    def test_an_unknown_label_resolves_to_nothing(self):
        # Better to do nothing than to guess which hotel was meant.
        assert label_to_ref(_request(), "Marriott Downtown") == ""

    def test_no_request_resolves_to_nothing(self):
        assert label_to_ref(None, "Days Inn") == ""
        assert label_to_ref({}, OTHER_LABEL) == ""


class TestTheQuestionLine:

    def test_the_question_is_shown_verbatim(self):
        assert "Jan 10" in question_text(_request())

    def test_a_missing_request_has_no_question(self):
        assert question_text(None) == ""
        assert question_text({}) == ""


class TestAMutationThatWouldBookTheWrongHotel:

    """Guard the whole mapping against one realistic regression."""

    def test_resolving_by_position_instead_of_identity_is_caught(self):
        request = _request(options=[
            {"ref": "a1", "name": "Days Inn", "distance_mi": 0.4},
            {"ref": "skip", "name": ""},
            {"ref": "c3", "name": "Fairfield Inn", "distance_mi": 1.2},
        ])
        labels = [l for l in option_labels(request) if l != OTHER_LABEL]
        chosen = label_to_ref(request, labels[-1])
        # Had the implementation used the raw option index, this would be the
        # nameless row's ref (or an IndexError) rather than the hotel's.
        assert chosen == "c3"