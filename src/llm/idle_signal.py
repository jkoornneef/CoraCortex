"""Recognition of the explicit "I'm done chatting" signal.

Why this exists
---------------
`ResourceLock` gives a user turn priority over background work, and keeps
it for ``idle_timeout`` (120 s by default) after the last message so the
user can read the answer and type a follow-up.  The timer is a fixed
guess: someone who has genuinely finished is still blocking ingestion,
syncs and system-event ticks for the remainder of that window.

`ResourceLock.note_user_idle()` is the correct way to end that wait
early — but only for an *explicit* signal.  Calling it when a turn merely
finishes would resume background work immediately and delete the grace
period, which is the deferral the lock exists to provide.

This module recognises that signal in the one surface the user already
has: an ordinary chat message.  It is deliberately a tiny, exact-match
vocabulary rather than an LLM intent, because a false positive here does
real damage — a phrase misread as "go ahead" would cut short a live
conversation's protection and let background work collide with a
follow-up the user was still typing.

Matching rules
--------------
- Case- and punctuation-insensitive; a trailing '!' or '.' is fine.
- The whole message must match, not a substring.  "go ahead and delete
  my backups" is a real request, not an idle signal.
- An empty message never matches.
"""

from __future__ import annotations

#: Phrases that unambiguously mean "I am finished for now".
#:
#: Kept short on purpose.  Every entry is a false positive away from
#: cancelling a live conversation's priority, so this list should only
#: grow when a phrase is shown to be wanted in practice — not because a
#: synonym seemed reasonable in the abstract.
IDLE_PHRASES: frozenset[str] = frozenset({
    "go ahead",
    "go ahead now",
    "you can go ahead",
    "resume background tasks",
    "run pending tasks",
    "run pending work",
    "run background tasks",
    "catch up now",
    "i'm done",
    "im done",
    "i am done",
    "i'm finished",
    "im finished",
    "i am finished",
    "i'm done for now",
    "done for now",
    "go ahead whenever",
})


def is_explicit_idle(query: str | None) -> bool:
    """Return True when *query* is an explicit "I am done" signal.

    Parameters
    ----------
    query:
        The raw user message.  ``None``, empty, or whitespace-only never
        matches.

    Returns
    -------
    bool
        True only for a whole-message match against :data:`IDLE_PHRASES`.

    Examples
    --------
    >>> is_explicit_idle("Go ahead!")
    True
    >>> is_explicit_idle("go ahead and delete my backups")
    False
    >>> is_explicit_idle("")
    False
    """
    if not query or not str(query).strip():
        return False
    # Collapse whitespace so "i'm    done" matches, and strip the
    # trailing punctuation people naturally type after a command.
    normalized = " ".join(str(query).split()).strip(" .!?,;:")
    normalized = normalized.lower()
    return normalized in IDLE_PHRASES
