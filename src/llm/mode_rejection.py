"""Ask before releasing a conversation from a plugin that still holds it.

Why this exists
---------------
Plugin Mode lets a skill keep a conversation for as long as the user is
working with it (see ``memories/repo/plugin-mode-sticky-routing.md``).  When
the message stops looking like the plugin's, there are exactly two honest
answers: it *is* the plugin's and the user phrased it unusually, or the user
has genuinely moved on.

The old behaviour guessed, and guessed badly in the visible direction.  The
mode was cleared and the message fell through to the full pipeline, so a user
who said *"can I see details"* — a request only the plugin could answer — got a
~60 second synthesised reply about document search.  The plugin was right to
be suspicious and wrong to act on it silently: the user saw no signal that the
trip had been dropped until the answer arrived, and by then the context was
gone.

So the ambiguity is now *shown* rather than resolved.  This module builds the
choice request; it never decides the answer.

The polarity is the part worth stating plainly, because it is easy to invert:

* **Yes — it is about the trip.**  Keep the mode, do not re-classify, and ask
  what to change.  This is the answer that recovers a phrasing the cue lists
  missed.
* **No — it is a new topic.**  Release the mode and let the message be handled
  normally.

*Yes* is listed first because it is the recoverable mistake.  Guessing "new
topic" when the user meant "keep going" costs a lost turn; guessing the reverse
strands them in a plugin they have left.  Neither is silent any more, which is
the whole improvement.
"""

from __future__ import annotations

from typing import Any

#: The kind on the choice request.  Dispatched by
#: ``PersonalAssistant._CHOICE_ACTIONS``; a kind with no entry there is refused
#: rather than guessed at, so adding one is a deliberate act.
KIND = "plugin_mode_subject"

#: Option ids.  Opaque to the user, who clicks rather than types.
YES = "keep"
NO = "release"

#: Shown when the user clicks *Yes*.  Deliberately asks for the change rather
#: than re-asking the original question: the user's intent is now known to be
#: the trip, so the only open question is what to do with it.
REPHRASE_PROMPT = (
    "Got it — staying with the trip. What would you like to change?"
)

#: Shown when the user clicks *No*.  ``None`` means "handle it normally", so
#: there is nothing to say beyond the confirmation.
RELEASE_PROMPT = "Understood — switching away from the trip."

#: Words that mean *keep the trip*.  Whole-word sets, matched anywhere in the
#: message, because people pad a yes with "please" or "yeah, still the trip".
#:
#: ⚠️ Deliberately excludes bare "trip" and "change": both open questions
#: rather than answers ("what about the trip?", "can I change the date?"), and
#: reading them as confirmation would keep a mode the user meant to release.
YES_WORDS: frozenset[str] = frozenset({
    "yes", "yeah", "yep", "yup", "yep", "sure", "ok", "okay", "correct",
    "right", "exactly", "affirmative", "indeedy", "absolutely",
    "keep", "same", "still", "stay", "here", "that", "this",
})

#: Words that mean *release the mode*.  "different", "other", "else" and
#: "unrelated" are here because "no, something different" is the same answer
#: written with more words.
NO_WORDS: frozenset[str] = frozenset({
    "no", "nope", "nah", "release", "different", "other", "else",
    "unrelated", "switch", "away", "topic", "nevermind",
})


def _display_name(plugin_name: str) -> str:
    """A name a person can read, from a registry id.

    ``road_trip_planner`` is an internal identifier and reads as a variable in
    a sentence the user is being asked to make a decision about. Prefers a
    ``display_name`` attribute when the plugin has one, so the plugin stays the
    authority on what it is called.
    """
    import re as _re

    text = " ".join(str(plugin_name or "").split())
    if not text:
        return "the plugin"
    spaced = _re.sub(r"[_\-]+", " ", text).strip()
    return spaced[:1].upper() + spaced[1:]


def build(
    *,
    message: str,
    plugin_name: str,
    reason: str = "",
) -> dict[str, Any]:
    """The choice request shown when a plugin is about to release a message.

    ``message`` is the user's own words, quoted back: the alternative is asking
    "is this about X?" about a message the user cannot see, which is
    unanswerable.  ``reason`` is for the log, not for the traveller.
    """
    quoted = " ".join(str(message or "").split())[:160]
    name = _display_name(plugin_name)
    return {
        "kind": KIND,
        "question": (
            f"I think you may be changing the subject. Is *{quoted}* still "
            f"about {name}?"
        ),
        "options": [
            {"id": YES, "label": f"Yes — keep working on {name}"},
            {"id": NO, "label": "No — this is something else"},
        ],
        # ⚠️ False, not True.  ``allow_free_text`` makes
        # ``choice_picker.option_labels`` append an "Other (I'll name my own)"
        # button, so True rendered a third option on what should be a two-way
        # question — and free text is not needed here, because a typed reply
        # arrives through ``chat`` and is routed to the plugin anyway (see
        # ``_apply_subject_answer``).  The picker is for the click path only.
        "allow_free_text": False,
        "free_text_hint": "Or just tell me what to change",
        "plugin_name": plugin_name,
        # Kept so the answering turn can log *why* the mode was questioned
        # without having to reconstruct it from the conversation.
        "rejection_reason": reason,
        "quoted": quoted,
    }


def is_answer(text: str) -> str | None:
    """Which option *text* answers this question, or ``None`` if it is not one.

    Free text that is not recognisably yes or no returns ``None``, which routes
    it back into the plugin.  That is the safe direction: the plugin can ask
    what to change, whereas releasing a mode on a guess about a sentence cannot
    be undone.

    Matching is on **whole words anywhere in the message**, not on an exact
    string.  An earlier draft compared the whole (rstripped) string, which
    meant *"keep it"*, *"still the trip"*, *"yes please"* and *"no, it's about
    my email"* all fell through to ``None`` — the reader was too strict to
    recognise ordinary English, and a user who clearly said "yes" was treated
    as unintelligible.  Word matching handles the padding people actually add.

    The one thing it will not do is read a decision out of a message that has
    no decision in it: *"can I see details"* contains no yes/no word and returns
    ``None``, keeping the mode.
    """
    import re

    cleaned = str(text or "").strip().lower()
    if not cleaned:
        return None

    words = set(re.findall(r"[a-z']+", cleaned))
    if words & NO_WORDS:
        return NO
    if words & YES_WORDS:
        return YES
    return None