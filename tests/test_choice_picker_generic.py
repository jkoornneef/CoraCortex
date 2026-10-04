"""The picker must be generic: one widget, many questions.

The overnight hotel picker was the first thing built on ``src/ui/choice_picker``,
and it shaped that module around itself — option dicts carrying ``name`` /
``distance_mi`` / ``age_note``, and a resolution path that could only ever mean
"book a hotel". The trip planner's *next* question is not a hotel: rejecting a
suggested restaurant asks whether the rejection lasts **today**, **this trip**
or **all trips** — three opaque ids, no distances, no free text, and an answer
that is a directive rather than a booking.

Reusing the hotel request as-is would make a scope answer flow into
``choose_stay`` and try to book "All trips".

So the contract is narrowed to what every question actually shares — a list of
labels and opaque ids — and everything hotel-specific moves to the *caller*:

* ``build_picker`` is the one constructor; it normalises ``id``/``label`` and
  carries a ``kind`` the host dispatches on.
* The display string is computed **once, at build time**, and stored on the
  option. The renderer no longer knows that a hotel has a distance.
* ``ref`` survives as an alias for ``id`` so the existing hotel path — which
  builds its own dicts in ``stay_proposals.propose_overnight`` — keeps working
  untouched. That path is a regression guard, not a rewrite.

Design rule held throughout: **ids are opaque and never rendered.** The user
reads "All trips" and clicks it; the host sends ``scope:all`` back. A question
that re-derived meaning from a position or a label would break the moment two
options rendered the same text.
"""

from __future__ import annotations

import pytest

from src.ui.choice_picker import (
    OTHER_LABEL,
    build_picker,
    label_to_ref,
    option_labels,
    option_refs,
    question_text,
    resolve_free_text_hint,
)


def _scope_picker(*, question: str = "How long should I remember that?", **overrides):
    """The rejection-scope question — the second user in this generic path."""
    request = build_picker(
        kind="rejection_scope",
        question=question,
        options=[
            {"id": "scope:day", "label": "Just today"},
            {"id": "scope:trip", "label": "This trip"},
            {"id": "scope:all", "label": "All trips"},
        ],
        **overrides,
    )
    return request


class TestTheGenericContract:

    def test_build_picker_returns_a_renderable_request(self):
        request = _scope_picker()
        assert option_labels(request) == ["Just today", "This trip", "All trips"]
        assert question_text(request) == "How long should I remember that?"

    def test_ids_are_carried_through_opaquely(self):
        request = _scope_picker()
        assert option_refs(request) == ["scope:day", "scope:trip", "scope:all"]

    def test_each_label_resolves_to_its_own_id(self):
        request = _scope_picker()
        assert label_to_ref(request, "Just today") == "scope:day"
        assert label_to_ref(request, "This trip") == "scope:trip"
        assert label_to_ref(request, "All trips") == "scope:all"

    def test_the_kind_travels_so_the_host_can_dispatch(self):
        # This is what stops a scope answer being routed to choose_stay.
        assert _scope_picker()["kind"] == "rejection_scope"

    def test_no_opaque_id_ever_reaches_the_user(self):
        request = _scope_picker()
        rendered = " ".join(option_labels(request))
        for ref in option_refs(request):
            assert ref not in rendered

    def test_a_picker_with_no_options_renders_nothing(self):
        # The honest answer for an exit with nothing to offer. An empty list
        # tells the host to hide the picker rather than show an empty box.
        request = build_picker(kind="x", question="Anything?", options=[])
        assert option_labels(request) == []
        assert label_to_ref(request, "anything") == ""


class TestFreeTextIsPerRequest:

    def test_a_strict_picker_offers_no_other_row(self):
        # The scope question has exactly three answers. An "Other" row would
        # be a fourth the user could click and we could not resolve.
        labels = option_labels(_scope_picker())
        assert OTHER_LABEL not in labels

    def test_free_text_is_offered_when_asked_for(self):
        request = build_picker(
            kind="stay", question="Where?", allow_free_text=True,
            options=[{"id": "a1", "label": "Days Inn"}],
        )
        assert option_labels(request) == ["Days Inn", OTHER_LABEL]

    def test_the_other_label_is_overridable(self):
        # "Or name my own" is wrong for a question whose options are durations.
        request = build_picker(
            kind="stay", question="Where?", allow_free_text=True,
            other_label="Or somewhere I've already booked",
            options=[{"id": "a1", "label": "Days Inn"}],
        )
        labels = option_labels(request)
        assert labels[-1] == "Or somewhere I've already booked"
        assert label_to_ref(request, labels[-1]) == "Or somewhere I've already booked"

    def test_a_box_prompt_is_answered_from_the_request(self):
        # The host must not hardcode "type the place you have booked" — that
        # copy is wrong for every question that is not a hotel.
        request = build_picker(
            kind="stay", question="Where?", allow_free_text=True,
            free_text_hint="Or name a hotel you have booked",
            options=[{"id": "a1", "label": "Days Inn"}],
        )
        assert resolve_free_text_hint(request) == "Or name a hotel you have booked"

    def test_no_hint_means_no_prompt(self):
        request = build_picker(
            kind="scope", question="How long?",
            options=[{"id": "a", "label": "Today"}],
        )
        assert resolve_free_text_hint(request) == ""


class TestDuplicateLabelsAreRejected:

    def test_two_options_with_the_same_text_are_an_error(self):
        # `label_to_ref` resolves a label by position in the rendered list, so
        # two identical labels make the second one unclickable. Silently
        # keeping the first would drop the traveller's real choice.
        with pytest.raises(ValueError, match="label"):
            build_picker(
                kind="scope", question="How long?",
                options=[
                    {"id": "scope:trip", "label": "This trip"},
                    {"id": "scope:all", "label": "This trip"},
                ],
            )

    def test_a_blank_label_is_an_error(self):
        with pytest.raises(ValueError):
            build_picker(
                kind="scope", question="How long?",
                options=[{"id": "a", "label": "  "}],
            )

    def test_an_option_with_no_id_is_an_error(self):
        # An option we cannot identify is an option we cannot resolve.
        with pytest.raises(ValueError, match="id"):
            build_picker(kind="scope", question="?", options=[{"label": "Today"}])


class TestExtraContextIsCarried:

    def test_arbitrary_context_survives_the_round_trip(self):
        # The host resolves an answer against the request it offered, so
        # whatever the answer needs (a place name, a day number) must ride
        # along in the request rather than in UI state.
        request = build_picker(
            kind="rejection_scope", question="How long?",
            options=[{"id": "scope:day", "label": "Just today"}],
            place_name="Cici's Pizza", day=1,
        )
        assert request["place_name"] == "Cici's Pizza"
        assert request["day"] == 1


class TestTheHotelPathStillWorks:
    """Regression guard.

    ``stay_proposals.propose_overnight`` builds its own option dicts with
    ``ref``/``name``/``distance_mi``/``age_note``. It is NOT rewritten onto
    ``build_picker`` here — if these fail, the generic contract broke the one
    live caller.
    """

    @staticmethod
    def _hotel_request(**overrides):
        request = {
            "kind": "overnight",
            "question": "Where do you want to stay the night of Jan 10?",
            "allow_free_text": True,
            "free_text_hint": "Or name a hotel you have booked",
            "options": [
                {"ref": "a1", "name": "Days Inn", "distance_mi": 0.4,
                 "age_note": "listed 3 months ago"},
                {"ref": "b2", "name": "Hampton Inn", "distance_mi": 0.6,
                 "age_note": ""},
            ],
        }
        request.update(overrides)
        return request

    def test_hotel_labels_are_unchanged(self):
        assert option_labels(self._hotel_request()) == [
            "Days Inn (0.4 mi) — listed 3 months ago",
            "Hampton Inn (0.6 mi)",
            OTHER_LABEL,
        ]

    def test_hotel_refs_still_resolve(self):
        request = self._hotel_request()
        labels = option_labels(request)
        assert label_to_ref(request, labels[0]) == "a1"
        assert label_to_ref(request, labels[1]) == "b2"

    def test_the_hotel_kind_is_preserved_for_dispatch(self):
        assert self._hotel_request()["kind"] == "overnight"

    def test_a_whole_mile_drops_the_decimal(self):
        request = self._hotel_request(options=[
            {"ref": "a1", "name": "Marriott", "distance_mi": 1.0, "age_note": ""},
        ], allow_free_text=False)
        assert option_labels(request) == ["Marriott (1 mi)"]


class TestSequentialReplacement:
    """One question at a time — the second replaces the first, never stacks."""

    def test_a_second_question_replaces_the_first(self):
        first = _scope_picker(question="How long should I remember that?")
        second = build_picker(
            kind="stay", question="Where do you want to stay?",
            options=[{"id": "z9", "label": "Marriott"}],
        )
        assert option_labels(first) != option_labels(second)
        assert label_to_ref(second, "Marriott") == "z9"
        # The first request is unaffected — resolution always runs against the
        # exact list that was offered.
        assert label_to_ref(first, "Just today") == "scope:day"

    def test_a_stale_click_cannot_resolve_against_a_newer_list(self):
        first = _scope_picker()
        label = option_labels(first)[0]
        second = build_picker(
            kind="stay", question="Where do you want to stay?",
            options=[{"id": "z9", "label": "Marriott"}],
        )
        # "Just today" is not on the new list, so it must not resolve to
        # whatever happens to sit first now.
        assert label_to_ref(second, label) == ""
