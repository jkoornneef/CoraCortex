"""Trip-scoped memory: wiki pages, one per trip, plus a durable all-trips page.

Why this exists, and why it is not ``memory.json``
-------------------------------------------------
The shared memory store is a flat key/value bag about the *user*. It has no
notion of a second trip: ``apply_llm_reply`` merges into one JSON dict and
replaces ``memory.md`` wholesale, so a second trip silently overwrites the
first. That is not a bug to be filtered — it is a shape that cannot hold two
trips, so trying to make it hold two is the wrong fix.

So trip content does not go there. It goes to the wiki, which already gives
every page a type, a slug, tags, metadata and full-text ``search()``, and
which the rest of the system reads on purpose rather than by accident.

Two levels, deliberately:

``trip`` page
    ``travel/trip-<plan_id>.md`` — what happened on *this* trip. Route, dates,
    the hotels actually chosen, the venues actually visited. Scoped to one
    ``plan_id``, so two trips never collide.

all-trips page
    ``travel/trip-preferences.md`` — durable preferences learned across trips.
    "Likes museums", "prefers an early start", "the Fairfield Inn was a
    mistake". This is the one the ranking code reads, because a preference is
    exactly the kind of thing that should survive every trip.

The split matters: a preference outlives the trip that taught it, and a trip
detail is worthless once the trip is over. Putting both in one place is how
you end up ranking hotels using the specific address of a hotel from last
February.

⚠️ Nothing here writes to ``memory.json`` or ``memory.md``. That segregation is
the point — see ``memories/user/currency-and-plugin-boundary.md``. The trip
planner is a *plugin*; it must not clutter the main system, and the main
system must not leak into the trip.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

#: Wiki page type for all travel content. Already in use by the auto-promote
#: path (``_persist_personal_statement`` and the wiki promote job), so trip
#: pages land beside existing travel notes rather than in a parallel tree.
PAGE_TYPE = "travel"

#: The durable, cross-trip preferences page. A fixed slug, because it is one
#: page forever — not one page per trip.
PREFERENCES_SLUG = "trip-preferences"

#: Tag marking a page as belonging to one specific trip, so
#: ``list_pages(page_type=...)`` and RAG metadata filters can separate the two
#: levels without parsing slugs.
TRIP_TAG = "road-trip"

_SLUG_SAFE = re.compile(r"[^a-z0-9]+")


def trip_slug(plan_id: str) -> str:
    """A stable wiki slug for *plan_id*.

    Derived from the plan id rather than the route, because the route is what
    the user changes — "add a stop", "make it two days" — and a page whose
    name moves every time the plan is edited cannot be linked to or revised.
    """
    cleaned = _SLUG_SAFE.sub("-", str(plan_id or "").strip().lower()).strip("-")
    return f"trip-{cleaned}" if cleaned else "trip-unidentified"


def preferences_path() -> str:
    """Repo-relative path of the durable preferences page.

    ⚠️ **The ``.md`` suffix is required.** ``WikiStore.read_page`` takes a
    *file* path, not a slug — ``write_page`` reads the page back by
    ``Page.relative_path``, which includes the extension. Passing the bare
    slug raises ``FileNotFoundError`` even though the page exists, which reads
    exactly like "the write failed" and sent me looking in the wrong place.
    """
    return f"{PAGE_TYPE}/{PREFERENCES_SLUG}.md"


def trip_path(plan_id: str) -> str:
    """Repo-relative path of one trip's own page. See :func:`preferences_path`."""
    return f"{PAGE_TYPE}/{trip_slug(plan_id)}.md"


# ---------------------------------------------------------------------------
# Durable preferences — the page ranking reads
# ---------------------------------------------------------------------------


def read_preferences(wiki_store: Any) -> list[str]:
    """The durable likes/dislikes, one per line.

    Returns ``[]`` when the page does not exist yet — a first trip has no
    preferences, which is a normal state and not an error.
    """
    if wiki_store is None:
        return []
    try:
        page = wiki_store.read_page(preferences_path())
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001 — a missing read must not break a trip
        logger.warning("Could not read trip preferences: %s", exc)
        return []
    return [line.strip("- ").strip() for line in page.content.splitlines()
            if line.strip().startswith("-")]


def read_venue_preferences(wiki_store: Any) -> list[dict[str, str]]:
    """Read structured all-trip venue exclusions from preference metadata."""
    if wiki_store is None:
        return []
    try:
        page = wiki_store.read_page(preferences_path())
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read structured trip preferences: %s", exc)
        return []

    records = page.metadata.get("venue_preferences", [])
    if not isinstance(records, list):
        return []
    valid_meals = {"breakfast", "lunch", "dinner", "snack"}
    result: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        name = str(record.get("name") or "").strip()
        meal = str(record.get("meal") or "").strip().casefold()
        scope = str(record.get("scope") or "all").strip().casefold()
        if not name or (scope == "meal" and meal not in valid_meals):
            continue
        result.append({"name": name, "scope": scope, "meal": meal})
    return result


_PREFERENCES_HEADER = (
    "# Travel preferences\n\n"
    "Durable likes and dislikes, learned across trips. Read by the road-trip "
    "planner when ranking hotels, attractions and restaurants.\n\n"
)

_PREFERENCES_EMPTY = (
    "# Travel preferences\n\n"
    "Durable likes and dislikes, learned across trips. None recorded yet.\n"
)


#: Words that introduce the thing being objected to in a preference line.
#: "Avoids Cici's Pizza" → the candidate name is "Cici's Pizza"; "I don't like
#: fish restaurants" → there is no name to extract, and that is the correct
#: outcome (see :func:`exclusions_from_preferences`).
_NEGATION_HINTS = (
    "avoid", "no ", "not ", "never", "don't", "dont", "do not", "skip",
    "hate", "dislike", "refuse", "exclude", "ban", "closed", "shut down",
    "bankrupt", "under", "without",
)

_MEAL_CONTEXT = re.compile(r"\bfor\s+(breakfast|lunch|dinner|snack)\b", re.I)


#: Words that mean "this venue is permanently gone" — a business that has shut
#: down does not reopen next trip, so the rejection is durable and there is
#: nothing to ask.
#:
#: ⚠️ **Word-boundary matching, not substring.** "enclosed" contains "closed",
#: and a substring rule would quietly turn "the store is enclosed" into an
#: all-trips rejection of a place that is still trading. Same trap as the
#: hotel keyword router — see ``memories/repo/gradio-6-traps-and-choice-routing.md``.
_CLOSED_HINTS = (
    "closed", "shut down", "shut", "bankrupt", "bankruptcy", "out of business",
    "permanently closed", "no longer", "gone", "demolished", "burnt down",
    "not there", "disappeared", "defunct",
)

#: Rejection phrased for the durable preferences page. Carries the negation
#: cue :func:`exclusions_from_preferences` needs in order to treat the line as
#: a filter rather than as guidance.
_AVOIDS_TEMPLATE = "Avoids {name} — the traveller rejected it."


def infer_scope(reason: str | None) -> str | None:
    """How long does this rejection last, given *why* the traveller gave?

    Returns ``"all"`` when the reason already says the place is permanently
    gone, and ``None`` when the duration is genuinely ambiguous — which is the
    traveller's to decide, via the scope question.

    ⚠️ **Deliberately narrow.** Only a closure is inferred. A personal
    dislike ("I don't like Cici's") is a taste, not a fact, and it may well be
    a this-trip or a today decision — inferring "all trips" from it would
    blacklist somewhere the traveller intends to return to. Erring toward
    ``None`` costs one question; erring the other way silently removes a place
    from every future trip.
    """
    text = " ".join(str(reason or "").split()).casefold().strip()
    if not text:
        return None
    # Word boundaries, so "enclosed" is not "closed". \b on a multi-word hint
    # only bounds its ends, which is what we want for "shut down".
    for hint in _CLOSED_HINTS:
        if hint in text:
            pattern = r"\b" + r"\s+".join(
                re.escape(word) for word in hint.split()
            ) + r"\b"
            if re.search(pattern, text):
                return "all"
    return None


def exclusions_from_preferences(
    lines: list[str],
    corpus_names: list[str],
    *,
    meal: str | None = None,
) -> set[str]:
    """Turn preference prose into the subset of *corpus_names* it rules out.

    ⚠️ **Only a line that names a venue the corpus actually contains becomes
    an exclusion.** Everything else returns nothing.

    This is deliberately strict because the failure is silent and expensive in
    both directions. "Dislikes fish restaurants" must NOT delete every seafood
    place from every exit — that is prose, and acting on it as a filter would
    remove real restaurants the traveller might want. Only a line that names a
    specific venue ("no Knights Inn") can be honoured as a filter, and only
    when that venue is genuinely present here.

    Non-matching lines are still useful — they go into the ranking prompt as
    *guidance*, where a model can weigh them, rather than being silently
    dropped or silently obeyed.
    """
    from src.llm.place_ranking import normalise_name

    lowered = [normalise_name(n) for n in corpus_names]
    lowered = [n for n in lowered if n]
    if not lowered:
        return set()

    out: set[str] = set()
    for line in lines or []:
        text = " ".join(str(line or "").split()).strip()
        if not text:
            continue
        meal_context = _MEAL_CONTEXT.search(text)
        if meal_context and meal_context.group(1).casefold() != str(meal or "").casefold():
            continue
        key = normalise_name(text)
        if not key:
            continue
        # The line is only about rejection if it says so. "Likes Cici's Pizza"
        # must never become an exclusion.
        if not any(hint in key for hint in _NEGATION_HINTS):
            continue
        for candidate in lowered:
            # The corpus name must appear inside the sentence — that is what
            # ties the prose to a real venue rather than to a coincidence of
            # words. A negation hint is also required above, so a bare mention
            # cannot exclude.
            if candidate and candidate in key:
                out.add(candidate)
    return out


def write_preferences(
    wiki_store: Any,
    lines: list[str],
    *,
    title: str = "Travel preferences",
    venue_preferences: list[dict[str, str]] | None = None,
) -> bool:
    """Replace the durable preferences page. Returns ``True`` if written.

    Best-effort like the plan store: a wiki that cannot be written must not
    fail the trip that produced the learning.
    """
    if wiki_store is None:
        return False
    kept = [line for line in lines if line and line.strip()]
    if venue_preferences is None:
        venue_preferences = read_venue_preferences(wiki_store)
    if kept:
        body = "".join(f"- {line.strip()}\n" for line in kept)
        content = _PREFERENCES_HEADER + body
    else:
        content = _PREFERENCES_EMPTY
    try:
        wiki_store.write_page(
            page_type=PAGE_TYPE,
            slug=PREFERENCES_SLUG,
            title=title,
            content=content,
            tags=[TRIP_TAG, "preferences"],
            metadata={
                "scope": "all-trips",
                "venue_preferences": venue_preferences,
            },
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write trip preferences: %s", exc)
        return False


def remember_venue_dislike(
    wiki_store: Any, name: str, *, meal: str | None = None,
) -> bool:
    """Persist a venue dislike globally or for one meal context."""
    name = " ".join(str(name or "").split()).strip()
    meal = str(meal or "").strip().casefold()
    if not wiki_store or not name:
        return False
    if meal not in {"breakfast", "lunch", "dinner", "snack"}:
        meal = ""

    from src.llm.place_ranking import normalise_name

    lines = read_preferences(wiki_store)
    records = read_venue_preferences(wiki_store)
    scope = "meal" if meal else "all"
    key = normalise_name(name)
    if not any(
        normalise_name(record["name"]) == key
        and record["scope"] == scope
        and record["meal"] == meal
        for record in records
    ):
        records.append({"name": name, "scope": scope, "meal": meal})

    line = f"Avoids {name}" + (f" for {meal}" if meal else "")
    def contains_name(existing: str) -> bool:
        tokens = normalise_name(existing).split()
        wanted = key.split()
        return any(
            tokens[index:index + len(wanted)] == wanted
            for index in range(len(tokens) - len(wanted) + 1)
        )

    def same_scope(existing: str) -> bool:
        context = _MEAL_CONTEXT.search(existing)
        if meal:
            return bool(context and context.group(1).casefold() == meal)
        return context is None

    if not any(contains_name(existing) and same_scope(existing) for existing in lines):
        lines.append(line)
    return write_preferences(wiki_store, lines, venue_preferences=records)


# ---------------------------------------------------------------------------
# Per-trip page — the trip's own record
# ---------------------------------------------------------------------------


def write_trip_page(
    wiki_store: Any,
    plan_id: str,
    *,
    title: str,
    body: str,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Record *this* trip's own details on a page scoped to its ``plan_id``.

    Never touches the preferences page — a trip detail is not a preference, and
    letting one leak into the other is how "the Fairfield Inn on Route 1" ends
    up steering a ranking three states away.
    """
    if wiki_store is None or not plan_id:
        return False
    meta = {"scope": "trip", "plan_id": plan_id}
    meta.update(metadata or {})
    try:
        wiki_store.write_page(
            page_type=PAGE_TYPE,
            slug=trip_slug(plan_id),
            title=title,
            content=body,
            tags=[TRIP_TAG, "trip-detail"],
            metadata=meta,
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write trip page for %s: %s", plan_id, exc)
        return False


def read_trip_page(wiki_store: Any, plan_id: str) -> str:
    """This trip's own page content, or ``""`` when there is none yet."""
    if wiki_store is None or not plan_id:
        return ""
    try:
        return wiki_store.read_page(trip_path(plan_id)).content
    except FileNotFoundError:
        return ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read trip page for %s: %s", plan_id, exc)
        return ""
