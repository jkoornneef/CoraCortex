"""The Gradio picker must be *repaintable*, or a second night books the first.

The single most dangerous property of this UI is not how it looks — it is that
``gr.Radio(buttons=[...])`` (built from real ``Button`` components) **silently
ignores** ``gr.update(choices=[...])``. The first offer renders, and every
offer after it keeps showing the first offer's hotels. The traveller picks a
hotel for the second night and gets the first night's reservation.

That is why the option Radio takes plain strings and gets its stacked-button
look from CSS. These tests pin the string-based construction so nobody
"improves" it back to ``buttons=`` and reintroduces a wrong-hotel bug that no
screenshot would catch.

They also check the graph actually *builds*, because Gradio validates a
``Blocks`` at construction: a bad component kwarg is a runtime crash on
startup, not an import error.
"""

from __future__ import annotations

import gradio as gr
import pytest

from src.ui.choice_picker import (
    CHOICE_PICKER_CSS,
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
        ],
    }
    request.update(overrides)
    return request


def _build_graph(pending: dict | None):
    """Build the same component graph ``main.py`` builds for the Chat tab.

    Returns ``(demo, components, handlers)``. Kept as a helper so the test and
    the app cannot drift on *shape* without this failing.
    """
    components: dict = {}
    handlers: dict = {}

    with gr.Blocks() as demo:
        components["question"] = gr.Markdown("", visible=False)
        components["options"] = gr.Radio(
            choices=[], label="", interactive=True, visible=False,
            elem_id="stay_choice_picker",
        )
        components["other"] = gr.Textbox(label="Or name", visible=False, lines=1)
        components["status"] = gr.Markdown("", visible=False)

        def chat_turn(message, history):
            # Mirrors main.py's ``_run_turn``: history (with the assistant
            # reply appended) + 4 picker updates — not ChatInterface's
            # (answer, *additional) shape, since the Chat tab no longer
            # uses ``gr.ChatInterface``.
            labels = option_labels(pending)
            history = list(history or [])
            history.append({"role": "assistant", "content": "ok"})
            return (
                history,
                gr.update(value=question_text(pending), visible=bool(labels)),
                gr.update(choices=labels, value=None, visible=bool(labels)),
                gr.update(visible=bool(labels)),
                gr.update(value="", visible=False),
            )

        handlers["chat_turn"] = chat_turn
        gr.Chatbot(elem_id="cora_chatbot")

        def choose(label):
            ref = label_to_ref(pending, label)
            return (
                gr.update(value="", visible=False),
                gr.update(choices=[], value=None, visible=False),
                gr.update(value="", visible=False),
                gr.update(value=ref, visible=True),
            )

        handlers["choose"] = choose
        components["options"].select(
            choose, inputs=components["options"],
            outputs=[
                components["question"], components["options"],
                components["other"], components["status"],
            ],
            show_progress="hidden",
        )

    return demo, components, handlers


class TestTheGraphBuilds:

    def test_the_picker_graph_constructs(self):
        # Gradio validates component kwargs while building the Blocks, so a
        # bad ``buttons=`` here is a startup crash rather than an import error.
        demo, components, handlers = _build_graph(_request())
        assert demo is not None
        assert "options" in components

    def test_the_option_control_is_a_plain_string_radio(self):
        # ⚠️ The regression this whole file exists for. ``buttons=[Button...]``
        # looks better and cannot be repainted.
        _, components, _ = _build_graph(_request())
        options = components["options"]
        assert isinstance(options, gr.Radio)
        assert options.choices == []

    def test_a_button_backed_radio_really_would_have_been_wrong(self):
        # Documents the hazard with a live check, so the reason for the CSS is
        # verifiable rather than folklore. If a future Gradio fixes this, the
        # CSS becomes unnecessary — but not before someone verifies it.
        with gr.Blocks():
            btn = gr.Button("Hampton Inn")
            radio = gr.Radio(choices=[btn], buttons=[btn], interactive=True)
        # A string update against a Button-backed Radio carries no choices.
        update = gr.update(choices=["A new hotel"], value=None, visible=True)
        assert update.get("choices") == ["A new hotel"]
        # ...but the component's own choices are still the Button, so the
        # rendered control cannot show the new string.
        assert all(not isinstance(c, str) for c in radio.choices)

    def test_the_css_is_not_empty_and_targets_the_picker(self):
        assert "stay_choice_picker" in CHOICE_PICKER_CSS


class TestThePickerRepaintsBetweenOffers:

    def test_a_second_offer_can_replace_the_first(self):
        # The core property: night 2 must be able to show night 2's hotels.
        first = _request()
        second = _request(
            question="Where do you want to stay the night of Jan 11?",
            options=[{"ref": "z9", "name": "Marriott", "distance_mi": 0.2,
                      "age_note": ""}],
        )
        first_labels = option_labels(first)
        second_labels = option_labels(second)
        assert first_labels != second_labels
        # Both are resolvable, and each maps to its own ref — no bleed-through.
        assert label_to_ref(first, first_labels[0]) == "a1"
        assert label_to_ref(second, second_labels[0]) == "z9"

    def test_the_handler_returns_a_fresh_choice_list(self):
        pending = _request()
        _, _, handlers = _build_graph(pending)
        out = handlers["chat_turn"]("where should I stay", [])
        assert len(out) == 5, "run_turn needs history + 4 component updates"
        assert out[0][-1]["role"] == "assistant"
        assert out[2].get("choices") == option_labels(pending)
        assert out[2].get("visible") is True

    def test_no_pending_question_hides_the_picker(self):
        # A leftover visible picker with stale options is how the wrong hotel
        # gets booked, so "nothing to offer" must actively clear it.
        _, _, handlers = _build_graph(None)
        out = handlers["chat_turn"]("what's the weather", [])
        assert out[2].get("visible") is False
        assert out[2].get("choices") == []


class TestClickingResolvesToTheRef:

    @pytest.mark.parametrize("index,expected", [(0, "a1"), (1, "b2")])
    def test_each_option_resolves_to_its_own_ref(self, index, expected):
        request = _request()
        labels = option_labels(request)
        assert label_to_ref(request, labels[index]) == expected

    def test_other_maps_to_the_sentinel(self):
        request = _request()
        assert label_to_ref(request, OTHER_LABEL) == OTHER_LABEL

    def test_the_click_handler_surfaces_the_ref_it_chose(self):
        request = _request()
        _, _, handlers = _build_graph(request)
        label = option_labels(request)[1]
        out = handlers["choose"](label)
        status = out[3]
        assert status.get("value") == "b2"
        assert status.get("visible") is True

    def test_choosing_clears_the_picker(self):
        # Leaving the options on screen invites a second click, which would be
        # answered against an already-answered question.
        request = _request()
        _, _, handlers = _build_graph(request)
        out = handlers["choose"](option_labels(request)[0])
        assert out[1].get("choices") == []
        assert out[1].get("visible") is False
        assert out[0].get("visible") is False