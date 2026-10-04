"""Render a structured choice request as clickable Gradio options.

Why this exists
---------------
A skill that asks the traveller to pick from a list (``road_trip_planner``'s
overnight proposal) has two audiences:

* a **human reading a transcript**, who needs prose that lists the options in
  a sensible order; and
* a **person holding a mouse**, who should be able to click the one they want
  instead of retyping it.

The choice request carries both: ``message`` prose for the first, and a list
of options with opaque ``ref`` ids for the second.  The ids matter — the user
never sees or types ``"2"``; the host sends the ref back and the skill resolves
it against the exact list that was shown.  See
``notes/vacation_orchestrator_architecture.md`` §4.1a.

This module is deliberately free of any skill or orchestrator imports.  It
takes the request dict and returns plain data (label strings), so it can be
tested without constructing an app.
"""

from __future__ import annotations

from typing import Any

#: Shown when the traveller picks "other" and types something we don't know.
OTHER_LABEL = "Other (I'll name my own)"

#: Restyles the option Radio so each choice reads as a full-width stacked
#: button — the GitHub Copilot "pick one" look — instead of a small circle
#: next to a line of text.
#:
#: ⚠️ This is presentation only. It is applied via CSS rather than Gradio's
#: ``buttons=[...]`` parameter because that parameter takes real ``Button``
#: components, and a Radio built from them **silently ignores**
#: ``gr.update(choices=[...])``: a second offer would go on rendering the
#: first offer's options, so a traveller picking a hotel for a second night
#: would be shown — and could book — the first night's list. A
#: string-choices Radio repaints correctly and keeps ``.select``.
#:
#: The click still resolves through :func:`label_to_ref`, so the styling
#: change cannot affect *which* option is chosen.
CHOICE_PICKER_CSS = """
/* The option radio: hide the radio dot, keep the label clickable. */
#stay_choice_picker .gradio-radio label { cursor: pointer; }

/* Selected state — a solid fill, so the choice is obvious at a glance. */
#stay_choice_picker .gradio-radio label.selected {
    background: var(--primary-500, #4f46e5);
    color: #ffffff;
    border-color: var(--primary-500, #4f46e5);
}

#stay_choice_picker .gradio-radio { width: 100%; }
#stay_choice_picker .gradio-radio label {
    width: 100%;
    padding: 0.5rem 0.75rem;
    border: 1px solid var(--border-color-primary, #d1d5db);
    border-radius: 0.375rem;
    margin-bottom: 0.25rem;
}
"""


def option_display(option: dict[str, Any]) -> str:
    """The one line the traveller reads for *one* option.

    A picker is generic, so the display text is computed by whoever *built*
    the option and stored on it as ``label``.  The one exception is the legacy
    hotel dict, which carries ``name``/``distance_mi``/``age_note`` instead —
    that shape is assembled in ``stay_proposals.propose_overnight`` and is
    preserved here so the one live caller keeps working unchanged.
    """
    explicit = str(option.get("label") or "").strip()
    if explicit:
        return explicit
    name = str(option.get("name") or "").strip()
    if not name:
        return ""
    bits = [name]
    distance = option.get("distance_mi")
    if isinstance(distance, (int, float)):
        # A tenth of a mile is noise at the scale of "which hotel".
        miles = f"{distance:.1f} mi".replace(".0 mi", " mi")
        bits.append(f"({miles})")
    age = str(option.get("age_note") or "").strip()
    if age:
        bits.append(f"— {age}")
    return " ".join(bits)


def option_labels(request: dict[str, Any] | None, *, limit: int = 25) -> list[str]:
    """Button labels for the options in a choice request, in offered order.

    The label is what the traveller reads; the opaque id/ref travels alongside,
    out of band.  Returns an empty list when there is nothing to offer, which
    the host reads as "hide the picker".
    """
    if not request:
        return []
    other = str(request.get("other_label") or OTHER_LABEL)
    labels: list[str] = []
    for option in (request.get("options") or [])[:limit]:
        text = option_display(option)
        if text:
            labels.append(text)
    if request.get("allow_free_text") and labels:
        labels.append(other)
    return labels


def option_refs(request: dict[str, Any] | None, *, limit: int = 25) -> list[str]:
    """The opaque ids behind :func:`option_labels`, in the same order.

    ``id`` is the generic field; ``ref`` is the legacy alias the hotel path
    still writes.  Neither is ever shown to the traveller — the pair exists so
    a host can resolve a click against the exact list it offered.
    """
    if not request:
        return []
    refs: list[str] = []
    for option in (request.get("options") or [])[:limit]:
        if not option_display(option):
            continue
        refs.append(str(option.get("id") or option.get("ref") or ""))
    return refs


def resolve_free_text_hint(request: dict[str, Any] | None) -> str:
    """The prompt for the "type your own" box, or ``""`` when there isn't one."""
    if not request or not request.get("allow_free_text"):
        return ""
    return str(request.get("free_text_hint") or "").strip()


def label_to_ref(request: dict[str, Any] | None, label: str) -> str:
    """Map a clicked button label back to the opaque id the caller understands.

    Returning the id (not the label, not the ordinal) is the whole point: the
    caller resolves it against the list it offered, so a stale or reordered list
    cannot make the wrong choice stick.  The "other" sentinel maps to itself
    and is turned by the host into "ask the traveller to type it".
    """
    if not request:
        return ""
    other = str(request.get("other_label") or OTHER_LABEL)
    if label == other:
        return other
    labels = option_labels(request)
    if label in labels:
        index = labels.index(label)
        refs = option_refs(request)
        if 0 <= index < len(refs):
            return refs[index]
    return ""


def build_picker(
    *,
    kind: str,
    question: str,
    options: list[dict[str, Any]],
    allow_free_text: bool = False,
    free_text_hint: str = "",
    other_label: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a generic choice request for any question the plugin asks.

    The contract is deliberately narrow — a list of ``{id, label}`` — because
    that is the only thing every question shares.  Anything a particular
    question needs to *resolve* its answer (a place name, a day) belongs in
    ``**extra`` and rides along in the request; the host hands the chosen id
    back with the request still in hand.

    ``kind`` names the question so the host can route the answer to the right
    handler.  It is what stops a scope answer ("All trips") being fed to the
    hotel-booking action just because that was the first thing wired to the
    picker.

    Raises ``ValueError`` on a duplicate or empty label, or on an option with
    no id.  A picker whose options cannot be told apart is a question the
    traveller cannot answer, and that is a programming error — failing here is
    better than silently dropping the second of two identical choices at the
    moment they click it.
    """
    seen: set[str] = set()
    normalised: list[dict[str, Any]] = []
    for index, option in enumerate(options or []):
        ident = str(option.get("id") or "").strip()
        if not ident:
            raise ValueError(f"picker option {index} has no id")
        label = str(option.get("label") or "").strip()
        if not label:
            raise ValueError(f"picker option {index} ({ident!r}) has an empty label")
        if label in seen:
            raise ValueError(
                f"duplicate picker label {label!r} — the traveller could not "
                "tell these two options apart"
            )
        seen.add(label)
        # Keep ``name`` in step with ``label`` for any caller that still reads
        # it, and keep ``ref`` alongside ``id`` for the legacy hotel path.
        entry = dict(option)
        entry["id"] = ident
        entry["ref"] = ident
        entry["label"] = label
        entry["name"] = label
        normalised.append(entry)

    request: dict[str, Any] = {
        "kind": str(kind or "").strip() or "choice",
        "question": str(question or "").strip(),
        "options": normalised,
        "allow_free_text": bool(allow_free_text),
        "free_text_hint": str(free_text_hint or "").strip(),
        "other_label": str(other_label) if other_label else OTHER_LABEL,
    }
    request.update(extra)
    return request


def question_text(request: dict[str, Any] | None) -> str:
    """The one-line prompt shown above the buttons."""
    if not request:
        return ""
    return str(request.get("question") or "").strip()