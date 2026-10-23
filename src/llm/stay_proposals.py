"""Propose somewhere to stop the night, and ask the traveller to choose.

This is the join between the exit corpus (what exists) and the plan (what we
do about it). It produces a **choice request** — data, not widgets — so the
same proposal can be rendered as clickable buttons in the standalone app or as a
numbered list in a chat-only host.

Three rules that everything else follows from
-----------------------------------------------

**1. The selection token is carried, never derived.**
``ref`` is assigned here and travels with the option. It is *not* the option's
index in a list that a caller might rebuild in a different order. If a list can
re-sort between the turn that showed it and the turn that reads the answer,
then "3" names a different hotel and the plan books the wrong one — silently,
and looking entirely plausible.

**2. Order is deterministic.**
Options are sorted by :func:`~src.llm.place_quality.lodging_quality`, whose last
component is the lowercased name. Two properties at the same distance therefore
always appear in the same order, on every call, forever. That is what makes a
carried ``ref`` mean anything.

**3. Nothing here decides anything.**
A proposal is a suggestion with its provenance attached. It never becomes a day
boundary on its own — only a choice the traveller makes does that.

Why the user is asked rather than told
--------------------------------------
Choosing where to sleep is a preference, not a measurement, and the code has no
standing to pick: two hotels at the same exit are equally real and equally
different. But *finding* them is arithmetic, so code does that part — which is
the whole division of labour this project has settled on.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from src.llm.place_quality import (
    age_phrase,
    is_offerable_lodging,
    lodging_quality,
)

log = logging.getLogger(__name__)

#: How many to show. Five matches the Copilot picker the UI mirrors, and is the
#: point past which a list stops being scannable.
DEFAULT_LIMIT = 5

#: Category for a place to sleep. Not configurable per call: "lodging" is what
#: the corpus files rooms under, and a caller wanting something else is asking
#: a different question this module does not answer.
LODGING_CATEGORY = "lodging"


def _clean(value: Any, limit: int = 160) -> str:
    """A single-line, length-capped string safe to put in a label."""
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _location_label(place: Any) -> str:
    """The best available place-name: a city, or nothing rather than a guess."""
    for attribute in ("place", "city", "town", "locality"):
        value = _clean(getattr(place, attribute, ""), 80)
        if value:
            return value
    return ""


def _distance_label(place: Any) -> str:
    """``"at the exit"`` or ``"1.2 mi off the ramp"``.

    The source stores ``distance_mi`` as *miles off the ramp*, with ``NULL``
    meaning the place is at the exit itself. Rendering NULL as "0.0 mi" would be
    a fabricated measurement, and rendering it as "?" reads as missing data.
    """
    if bool(getattr(place, "at_exit", False)):
        return "at the exit"
    raw = getattr(place, "distance_mi", None)
    if raw is None:
        return ""
    try:
        miles = float(raw)
    except (TypeError, ValueError):
        return ""
    if miles <= 0:
        return "at the exit"
    return f"{miles:.1f} mi off the ramp"


def _label_for(place: Any) -> str:
    """One line the user reads: name, then where, then how far."""
    parts = [_clean(getattr(place, "name", ""), 70)]
    location = _location_label(place)
    if location:
        parts.append(location)
    distance = _distance_label(place)
    if distance:
        parts.append(distance)
    return " — ".join(p for p in parts if p)


def _option_from(place: Any, ref: str, exit_: Any) -> dict[str, Any]:
    """One selectable option, carrying everything needed to *check* it.

    The ``url`` is not decoration. This data came from a scraped third-party
    site, it will be about a year old at travel time, and a traveller is about
    to make a booking decision on it. So the source is one click away rather
    than paraphrased away.
    """
    exit_number = _clean(getattr(exit_, "exit_number", ""), 12)
    highway = _clean(getattr(exit_, "highway", ""), 12).upper()
    state = _clean(getattr(exit_, "state", ""), 40)
    exit_ref = " ".join(p for p in (highway, f"exit {exit_number}") if p)

    url = _clean(getattr(place, "url", ""), 300) or _clean(
        getattr(exit_, "url", ""), 300
    )

    from src.llm.route_places import estimate_detour_s

    detour_s = estimate_detour_s(place)
    label = _label_for(place)
    if detour_s is not None and detour_s >= 60:
        # Plan §5 render: sub-minute detours are noise, not information.
        label = f"{label} — {detour_s // 60} min off the highway"

    return {
        "ref": ref,
        "label": label,
        "name": _clean(getattr(place, "name", ""), 70),
        "exit_ref": exit_ref,
        "exit_number": exit_number,
        "state": state,
        "distance_mi": getattr(place, "distance_mi", None),
        "distance_label": _distance_label(place),
        "url": url,
        "age_note": age_phrase(place),
        "imported_at": _clean(getattr(place, "imported_at", ""), 40),
        "has_phone": bool(getattr(place, "has_phone", False)),
        "editorial": bool(getattr(place, "editorial", False)),
        # Plan §5: how far off the highway this room is, in seconds —
        # reachability when scored, distance ladder otherwise, None when
        # not costed (never a guessed 0).
        "detour_s": estimate_detour_s(place),
    }


def _refs(count: int) -> list[str]:
    """Selection tokens ``1..n`` as strings.

    ⚠️ Strings, not ints. The token travels through a chat message and comes
    back as text, and an int would invite the reader to treat "2" as an index
    into whatever list it happens to be looking at now.
    """
    return [str(n) for n in range(1, max(0, count) + 1)]


def lodging_at(exit_: Any) -> list[Any]:
    """The offerable lodging at *exit_*, best first.

    Filtering and ordering are delegated to :mod:`src.llm.place_quality`, which
    is where the corpus-quality rules live and are tested.
    """
    places: Sequence[Any]
    getter = getattr(exit_, "places_in", None)
    if callable(getter):
        places = getter(LODGING_CATEGORY) or []
    else:
        places = [
            p for p in (getattr(exit_, "places", None) or [])
            if str(getattr(p, "category", "")).lower() == LODGING_CATEGORY
        ]
    keepable = [p for p in places if is_offerable_lodging(p)]
    keepable.sort(key=lodging_quality)
    return keepable


def propose_overnight(
    exit_: Any,
    *,
    offset_s: float | None = None,
    limit: int = DEFAULT_LIMIT,
    question: str = "Where do you want to stop tonight?",
    free_text_hint: str = "Or name a hotel you have booked",
    allow_free_text: bool = True,
) -> dict[str, Any] | None:
    """Build a choice request for the night, or ``None`` if there is nothing to offer.

    ``None`` is the honest answer for many exits — the majority of the 883
    imported I-95 exits carry no lodging at all, and several more have none
    worth showing after filtering. In that case the caller should keep driving
    and say nothing, rather than offer a shortlist of one.
    """
    if exit_ is None:
        return None

    keepable = lodging_at(exit_)
    if not keepable:
        return None

    chosen = keepable[: max(1, int(limit))]
    refs = _refs(len(chosen))
    options = [_option_from(place, ref, exit_) for place, ref in zip(chosen, refs)]

    exit_number = _clean(getattr(exit_, "exit_number", ""), 12)
    highway = _clean(getattr(exit_, "highway", ""), 12).upper()
    exit_ref = " ".join(p for p in (highway, f"exit {exit_number}") if p)
    state = _clean(getattr(exit_, "state", ""), 40)

    return {
        "kind": "overnight",
        "question": question,
        "options": options,
        "allow_free_text": bool(allow_free_text),
        "free_text_hint": free_text_hint,
        # Provenance for the *choice point*, so the UI can say where these came
        # from rather than presenting them as our own recommendation.
        "exit_ref": exit_ref,
        "state": state,
        "offset_s": offset_s,
        "offered": len(keepable),
        "shown": len(options),
        "truncated": len(keepable) > len(options),
    }


def render_choice_text(request: dict[str, Any]) -> str:
    """The same choice as plain text, for hosts that render only text.

    Deliberately identical in content to the widget version, including the
    numbers, so a traveller who gets the text form and one who gets the buttons
    are looking at the same list in the same order.
    """
    if not request:
        return ""
    lines = [str(request.get("question") or "Choose one:"), ""]
    for index, option in enumerate(request.get("options") or [], start=1):
        # ``ref`` is the hotel path's alias; generic requests carry ``id``.
        # Falling back to the option's position keeps the numbered form usable
        # for every choice — printing ``**None**`` next to a label reads as a
        # bug in the option itself, which is worse than omitting the marker.
        marker = option.get("ref") or option.get("id") or index
        bits = [f"**{marker}**", str(option.get("label") or "")]
        if option.get("age_note"):
            bits.append(str(option["age_note"]))
        # The exit is already inside ``label``'s source fields, but a host that
        # strips them should still show where the option came from.
        if option.get("exit_ref") and option["exit_ref"] not in str(option.get("label")):
            bits.append(str(option["exit_ref"]))
        lines.append(" — ".join(b for b in bits if b))
    if request.get("allow_free_text") and request.get("free_text_hint"):
        lines.append("")
        lines.append(f"_{request['free_text_hint']}_")
    return "\n".join(lines)


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return " ".join(
        "".join(
            ch if ch.isalnum() or ch.isspace() else " " for ch in str(text).lower()
        ).split()
    )


def resolve_choice(
    request: dict[str, Any],
    reply: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Match a free-text *reply* to an option.

    Returns ``(option, problem)``:

    * ``(option, None)`` — matched, either by ``ref`` or by name.
    * ``(None, None)``  — no usable match *and* free text is not allowed, so
      the caller should re-ask rather than proceed.
    * ``(None, "ambiguous")`` — the reply names more than one option.
    * ``(None, "not_found")`` — the reply looks like a choice but matched
      nothing, so the caller should ask for the closest exit number.

    ⚠️ A near-miss never resolves to the closest option. The reply is a person
    naming a hotel; silently substituting a different hotel because it was
    nearby is the same failure as inventing one — a confident, plausible,
    wrong answer.
    """
    if not request:
        return None, None
    text = " ".join(str(reply or "").split()).strip()
    if not text:
        return None, None

    options = [o for o in (request.get("options") or []) if isinstance(o, dict)]
    if not options:
        return None, None

    lowered = text.lower()
    is_bare_digit = lowered.isdigit()

    # 1. An explicit selection token, exactly as shown.
    #
    # ⚠️ But a bare digit is checked against the exit numbers *first*. On a list
    # rendered at "I-95 exit 2", the reply "2" almost certainly means the exit
    # the traveller is looking at, not option 2 — and resolving it to option 2
    # would be right by luck and wrong by design. With the guard placed after
    # this loop it was unreachable, and "2" always picked option 2.
    if is_bare_digit:
        exit_numbers = {
            str(o.get("exit_number", "")).strip().lower() for o in options
        }
        if lowered in exit_numbers:
            # Genuinely ambiguous, and the meaning is a place, not a list slot.
            return None, "not_found"

    for option in options:
        if lowered == str(option.get("ref", "")).lower():
            return option, None

    # 2. A bare digit that is *not* an exit number on this list is an option
    #    number typed without the surrounding text, which is common. Reached
    #    only when step 1's guard let it through, so this cannot shadow the
    #    exit-number reading.
    if is_bare_digit:
        wanted = int(lowered)
        if 1 <= wanted <= len(options):
            return options[wanted - 1], None

    # 3. A quoted or bare name. Whole-string only after normalising
    #    punctuation, so "the hampton inn" finds "Hampton Inn".
    normalised = _normalise(text)
    hits = []
    for option in options:
        candidate = _normalise(option.get("name") or "")
        if not candidate:
            continue
        if candidate == normalised or candidate in normalised or normalised in candidate:
            hits.append(option)
    if len(hits) == 1:
        return hits[0], None
    if len(hits) > 1:
        return None, "ambiguous"

    # 4. Nothing matched by name or ref. The traveller named a hotel that is
    #    not on our list. Two very different things follow:
    #
    #    - free text is allowed (the normal case — the picker has an "Other"
    #      box): the caller adds the hotel **as typed**. They have told us what
    #      they booked; second-guessing a person about their own reservation is
    #      the wrong kind of helpful. ``(None, None)`` says "not resolved, but
    #      not an error" and the caller falls back.
    #    - free text is *not* allowed (a strict list, e.g. a fixed UI): the
    #      caller must refuse and ask which exit it is near, because it has
    #      nowhere to put an unnamed stop. ``not_found`` asks it to do that.
    #
    #    ⚠️ These were inverted. ``allow_free_text=True`` returned
    #    ``not_found``, so naming your own hotel was always refused, and
    #    ``allow_free_text=False`` returned ``None``, so a strict UI silently
    #    invented a stop. The guard was written the wrong way round.
    if request.get("allow_free_text"):
        return None, None
    return None, "not_found"