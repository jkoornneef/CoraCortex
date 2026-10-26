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
from datetime import datetime, timezone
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
    """Read structured all-trip venue preferences from preference metadata.

    Each record carries ``polarity`` (``like`` / ``dislike``), ``kind``
    (``chain`` / ``venue``), ``scope`` (``all`` / ``meal``), ``meal``, and
    optionally ``regions`` (empty list = applies everywhere; a tag scopes
    the preference — see :func:`src.llm.regions.regions_apply`).

    Records written before polarity existed default to ``dislike`` — every
    structured record used to be an exclusion, so assuming the old meaning is
    the only reading that keeps an existing page behaving as it did. ``kind``
    defaults to ``chain`` for the same reason: the old matcher was substring,
    which is chain semantics.
    """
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
    valid_polarity = {"like", "dislike"}
    valid_kinds = {"chain", "venue"}
    result: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        name = str(record.get("name") or "").strip()
        meal = str(record.get("meal") or "").strip().casefold()
        scope = str(record.get("scope") or "all").strip().casefold()
        polarity = str(record.get("polarity") or "dislike").strip().casefold()
        kind = str(record.get("kind") or "chain").strip().casefold()
        regions = [
            str(r).strip() for r in (record.get("regions") or [])
            if str(r or "").strip()
        ]
        if not name or (scope == "meal" and meal not in valid_meals):
            continue
        if polarity not in valid_polarity:
            polarity = "dislike"
        if kind not in valid_kinds:
            kind = "chain"
        result.append({
            "name": name, "scope": scope, "meal": meal,
            "polarity": polarity, "kind": kind, "regions": regions,
        })
    return result


def split_venue_preferences(
    records: list[dict[str, str]], *, polarity: str, meal: str | None = None,
    region: str | None = None,
) -> tuple[set[str], set[str]]:
    """Split *records* by polarity (and meal/region) into chain/venue name sets.

    Returns ``(chain_names, venue_names)`` — the two match modes
    :func:`~src.llm.place_ranking.apply_exclusions` understands. A chain is
    matched by substring so every branch falls together; a venue is matched
    whole-name so one bad location does not blacklist the brand everywhere.

    ``region`` scopes the split: records tagged with regions that do not
    apply in *context* drop out entirely — neither excluded nor boosted (a
    preference scoped to Ontario must not steer a Pennsylvania exit).
    ``None`` applies everything, which is what callers that have no location
    (or tests with no wiki) should pass.
    """
    from src.llm.regions import regions_apply

    wanted = str(polarity or "").strip().casefold()
    meal_key = str(meal or "").strip().casefold()
    chains: set[str] = set()
    venues: set[str] = set()
    for record in records or []:
        if str(record.get("polarity") or "dislike").casefold() != wanted:
            continue
        if (
            str(record.get("scope") or "all").casefold() == "meal"
            and str(record.get("meal") or "").casefold() != meal_key
        ):
            continue
        if not regions_apply(record.get("regions"), region):
            continue
        name = str(record.get("name") or "").strip()
        if not name:
            continue
        if str(record.get("kind") or "chain").casefold() == "venue":
            venues.add(name)
        else:
            chains.add(name)
    return chains, venues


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

#: The ``(in Ontario)`` scoping suffix written by ``_remember_venue`` /
#: ``remember_cuisine``. Parsed back by :func:`preference_line_applies` so a
#: region-tagged prose line applies only where its structured twin does —
#: otherwise the prompt/filter tier would keep acting on every region while
#: the structured tier was scoped, and the two would disagree silently.
_REGION_SUFFIX_RE = re.compile(r"\s+\(in ([^)]+)\)\s*$")


def preference_line_region(line: str) -> list[str]:
    """The region tags on a preference line's ``(in …)`` suffix, or ``[]``."""
    match = _REGION_SUFFIX_RE.search(str(line or "").strip())
    if not match:
        return []
    return [part.strip() for part in match.group(1).split(",") if part.strip()]


def preference_line_applies(line: str, region: str | list[str] | None = None) -> bool:
    """Does a preference line with a region suffix apply in *context*?

    No suffix → always (the overwhelmingly common case, and every line
    written before regions existed). Suffix present → the same
    :func:`regions_apply` rule the structured records use, so the two tiers
    cannot drift: unknown/empty context applies; a spelled-out mismatch does
    not.
    """
    tags = preference_line_region(line)
    if not tags:
        return True
    from src.llm.regions import regions_apply

    return regions_apply(tags, region)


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
    region: str | list[str] | None = None,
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
        # A region-scoped line ("Avoids X (in Ontario)") only excludes where
        # its scope says — same rule as the structured tier (see
        # split_venue_preferences), so the two can never disagree.
        if not preference_line_applies(text, region):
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
    cuisine_preferences: list[dict[str, str]] | None = None,
) -> bool:
    """Replace the durable preferences page. Returns ``True`` if written.

    Best-effort like the plan store: a wiki that cannot be written must not
    fail the trip that produced the learning.

    ⚠️ Both structured lists default to *read-back*: the page's metadata is
    rewritten wholesale on every prose append, so a caller that knows only
    about venue records must still carry cuisine records through (and vice
    versa) — otherwise recording a dislike would silently erase the other
    kind. Pass an explicit list to change one; pass ``None`` to preserve.
    """
    if wiki_store is None:
        return False
    kept = [line for line in lines if line and line.strip()]
    if venue_preferences is None:
        venue_preferences = read_venue_preferences(wiki_store)
    if cuisine_preferences is None:
        cuisine_preferences = read_cuisine_preferences(wiki_store)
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
                "cuisine_preferences": cuisine_preferences,
            },
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write trip preferences: %s", exc)
        return False


def remember_venue_dislike(
    wiki_store: Any, name: str, *, meal: str | None = None,
    kind: str = "chain", regions: str | list[str] | None = None,
) -> bool:
    """Persist a venue dislike globally or for one meal context.

    ``kind`` is ``chain`` (substring — every branch) or ``venue`` (whole
    name — one location only). Defaults to ``chain`` because that is what the
    old matcher effectively did, and a silent behaviour change on existing
    pages is exactly the kind of thing nobody notices until a trip is missing
    its franchise.

    ``regions`` scopes the preference (empty/None = everywhere): a tagged
    record only applies where :func:`src.llm.regions.regions_apply` says so,
    and its prose line carries a matching `` (in …)`` suffix so the prompt
    tier cannot silently out-apply the structured tier.
    """
    return _remember_venue(
        wiki_store, name, polarity="dislike", meal=meal, kind=kind,
        regions=regions,
    )


def remember_venue_like(
    wiki_store: Any, name: str, *, meal: str | None = None,
    kind: str = "chain", regions: str | list[str] | None = None,
) -> bool:
    """Persist a venue *preference* — the positive twin of a dislike.

    Written as a positive prose line ("Likes X") so
    :func:`exclusions_from_preferences` cannot mistake it for a rejection: a
    like is ranking guidance, never a filter, and the prose readers require a
    negation cue before they will exclude anything.
    """
    return _remember_venue(
        wiki_store, name, polarity="like", meal=meal, kind=kind,
        regions=regions,
    )


def _coerce_regions(regions: str | list[str] | None) -> list[str]:
    """Region tags as a clean non-empty list of the traveller's spellings."""
    if regions is None:
        return []
    if isinstance(regions, str):
        regions = [regions]
    return [str(r).strip() for r in regions if str(r or "").strip()]


def _remember_venue(
    wiki_store: Any,
    name: str,
    *,
    polarity: str,
    meal: str | None = None,
    kind: str = "chain",
    regions: str | list[str] | None = None,
) -> bool:
    """Shared writer for one structured venue preference, both polarities."""
    name = " ".join(str(name or "").split()).strip()
    meal = str(meal or "").strip().casefold()
    polarity = polarity if polarity in {"like", "dislike"} else "dislike"
    kind = kind if kind in {"chain", "venue"} else "chain"
    region_list = _coerce_regions(regions)
    if not wiki_store or not name:
        return False
    if meal not in {"breakfast", "lunch", "dinner", "snack"}:
        meal = ""

    from src.llm.place_ranking import normalise_name

    lines = read_preferences(wiki_store)
    records = read_venue_preferences(wiki_store)
    scope = "meal" if meal else "all"
    key = normalise_name(name)
    record = next(
        (
            r for r in records
            if normalise_name(r["name"]) == key
            and r["scope"] == scope
            and r["meal"] == meal
            and r.get("polarity", "dislike") == polarity
        ),
        None,
    )
    regions_changed = False
    if record is None:
        records.append({
            "name": name, "scope": scope, "meal": meal,
            "polarity": polarity, "kind": kind, "regions": region_list,
        })
    else:
        # Latest statement wins for scope: re-remembering with different
        # regions (or none) replaces the tags rather than silently keeping
        # the first ones — otherwise "only in Ontario" could never be undone
        # or widened except by hand-editing the page.
        current = [str(r).strip() for r in record.get("regions") or []]
        if {c.casefold() for c in current} != {c.casefold() for c in region_list}:
            record["regions"] = region_list
            regions_changed = True

    verb = "Likes" if polarity == "like" else "Avoids"
    line = f"{verb} {name}" + (f" for {meal}" if meal else "")
    if region_list:
        # The suffix is load-bearing beyond display: it is what lets the
        # prose tier be region-filtered (see preference_line_applies) —
        # without it a scoped dislike would keep excluding everywhere.
        line += f" (in {', '.join(region_list)})"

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

    def same_polarity(existing: str) -> bool:
        return existing.strip().startswith(verb)

    matched = [
        index for index, existing in enumerate(lines)
        if contains_name(existing) and same_scope(existing)
        and same_polarity(existing)
    ]
    if regions_changed:
        # The old line (with its old suffix) is the dangerous half — it would
        # keep applying the previous scope from beyond the structured record.
        matched_set = set(matched)
        lines = [l for i, l in enumerate(lines) if i not in matched_set]
        lines.append(line)
    elif not matched:
        lines.append(line)
    return write_preferences(wiki_store, lines, venue_preferences=records)


# ---------------------------------------------------------------------------
# Cuisine preferences — a class of venue, not a venue
# ---------------------------------------------------------------------------
#
# "I don't like seafood" is not about a place the corpus can name-match; it
# is about a class. The structured record here feeds the CODE tier
# (place_ranking's cuisine lexicon → hard filter / ranking bonus), and the
# prose line feeds the prompt tier as guidance — the same two-tier split
# venue preferences use, for the same reason: prose can be *weighed* but
# only a structure can be *applied* without guessing.


def read_cuisine_preferences(wiki_store: Any) -> list[dict[str, str]]:
    """Structured cuisine preferences: ``[{cuisine, polarity, meal, regions}]``.

    Same defaulting discipline as venue records — a malformed entry is
    dropped rather than trusted, unknown polarity reads as ``dislike``
    (the historical meaning of any record on this page).
    """
    if wiki_store is None:
        return []
    try:
        page = wiki_store.read_page(preferences_path())
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read cuisine preferences: %s", exc)
        return []

    records = page.metadata.get("cuisine_preferences", [])
    if not isinstance(records, list):
        return []
    valid_meals = {"breakfast", "lunch", "dinner", "snack"}
    result: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        cuisine = str(record.get("cuisine") or "").strip()
        meal = str(record.get("meal") or "").strip().casefold()
        polarity = str(record.get("polarity") or "dislike").strip().casefold()
        if polarity not in {"like", "dislike"}:
            polarity = "dislike"
        if meal and meal not in valid_meals:
            meal = ""
        regions = [
            str(r).strip() for r in (record.get("regions") or [])
            if str(r or "").strip()
        ]
        if not cuisine:
            continue
        result.append({
            "cuisine": cuisine, "polarity": polarity, "meal": meal,
            "regions": regions,
        })
    return result


def split_cuisine_preferences(
    records: list[dict[str, str]], *, polarity: str, meal: str | None = None,
    region: str | list[str] | None = None,
) -> set[str]:
    """Cuisines of one polarity (and meal/region scope) as a name set.

    ``region`` scopes exactly as :func:`split_venue_preferences` does —
    an Ontario-only seafood aversion must not filter a Pennsylvania exit.
    """
    from src.llm.regions import regions_apply

    wanted = str(polarity or "").strip().casefold()
    meal_key = str(meal or "").strip().casefold()
    out: set[str] = set()
    for record in records or []:
        if str(record.get("polarity") or "").casefold() != wanted:
            continue
        scoped_meal = str(record.get("meal") or "").casefold()
        if scoped_meal and scoped_meal != meal_key:
            continue
        if not regions_apply(record.get("regions"), region):
            continue
        cuisine = str(record.get("cuisine") or "").strip()
        if cuisine:
            out.add(cuisine)
    return out


def remember_cuisine(
    wiki_store: Any,
    cuisine: str,
    *,
    polarity: str = "dislike",
    meal: str | None = None,
    regions: str | list[str] | None = None,
) -> bool:
    """Persist a cuisine-level preference, structured + prose.

    The prose line's polarity verbs match the venue writer's (``Likes`` /
    ``Dislikes``), including the ``(in …)`` region suffix, so every existing
    prose reader — guidance, meal context, region filtering — treats a
    cuisine line exactly like a venue line it happens not to name-match.
    """
    cuisine = " ".join(str(cuisine or "").split()).strip()
    meal = str(meal or "").strip().casefold()
    polarity = polarity if polarity in {"like", "dislike"} else "dislike"
    region_list = _coerce_regions(regions)
    if not wiki_store or not cuisine:
        return False
    if meal not in {"breakfast", "lunch", "dinner", "snack"}:
        meal = ""

    from src.llm.place_ranking import normalise_name

    lines = read_preferences(wiki_store)
    records = read_cuisine_preferences(wiki_store)
    key = normalise_name(cuisine)
    record = next(
        (
            r for r in records
            if normalise_name(r["cuisine"]) == key
            and r.get("polarity", "dislike") == polarity
            and r["meal"] == meal
        ),
        None,
    )
    regions_changed = False
    if record is None:
        records.append({
            "cuisine": cuisine, "polarity": polarity, "meal": meal,
            "regions": region_list,
        })
    else:
        current = [str(r).strip() for r in record.get("regions") or []]
        if {c.casefold() for c in current} != {c.casefold() for c in region_list}:
            record["regions"] = region_list
            regions_changed = True

    verb = "Likes" if polarity == "like" else "Dislikes"
    line = f"{verb} {cuisine}" + (f" for {meal}" if meal else "")
    if region_list:
        line += f" (in {', '.join(region_list)})"

    def same_entry(existing: str) -> bool:
        # The verb prefix pins the polarity (Likes… vs Dislikes…), the meal
        # context pins the scope, and the normalised cuisine appearing
        # anywhere in the line ties it to this entry ("Likes bbq" must not
        # match a future "Likes bbq sauce" line's neighbour — the verb +
        # meal already narrowed it, and cuisines are whole words).
        if not existing.strip().startswith(verb):
            return False
        context = _MEAL_CONTEXT.search(existing)
        if meal:
            if not (context and context.group(1).casefold() == meal):
                return False
        elif context is not None:
            return False
        return key in normalise_name(existing)

    matched = [i for i, existing in enumerate(lines) if same_entry(existing)]
    if regions_changed:
        matched_set = set(matched)
        lines = [l for i, l in enumerate(lines) if i not in matched_set]
        lines.append(line)
    elif not matched:
        lines.append(line)
    return write_preferences(
        wiki_store, lines, cuisine_preferences=records,
    )


# ---------------------------------------------------------------------------
# Venue observations — evidence extracted from documents and plans
# ---------------------------------------------------------------------------
#
# Phase 2, Tier 0+1 of the venue-preference work. A SEPARATE page from
# ``trip-preferences.md`` because the two make different claims:
#
# trip-preferences.md      "the traveller said so"  → drives ranking
# venue-observations.md    "we saw it in a document" → drives NOTHING yet
#
# ⚠️ **A visit is not a like.** A receipt, a card statement or a past plan
# proves *presence*, never preference. Nothing read from this page becomes an
# exclusion or a ranking bonus — it reaches the model as prose guidance and
# as graduation candidates ("you've been here 4 times; save it as a
# preference?"), nothing more. Conflating the two would have the system
# nudging venues the traveller merely transacted with.
#
# The split is also the safety property: preference reads
# (:func:`read_preferences` / :func:`read_venue_preferences`) touch only the
# preferences page, so no extraction bug can ever leak into a filter.

#: Wiki slug for the extracted-evidence page. Fixed, like the preferences
#: slug: one page forever, not one per trip.
OBSERVATIONS_SLUG = "venue-observations"

#: Distinct sources kept per observation. Beyond this the count still
#: increments but older sources drop out — the page exists to show *that*
#: something was seen repeatedly, not to be a citation database.
MAX_OBSERVATION_SOURCES = 20

#: How many distinct sources an observation needs before it becomes a
#: graduation candidate. Three: one sighting is an accident, two is a
#: coincidence in a personal corpus, three is a pattern worth putting in
#: front of the traveller once.
GRADUATION_MIN_SOURCES = 3

#: …and for a CUISINE candidate, at least this many *distinct venues* must
#: match before the class is offered. A single chain habit (one taco joint,
#: four receipts) graduates that VENUE — offering the whole cuisine right
#: after would be the same evidence asked twice in two wrappers. Two
#: different places is what makes it a claim about a class rather than about
#: one favourite.
GRADUATION_MIN_VENUES = 2

#: ``venue_observations[].graduation`` lifecycle. Absent/empty = eligible;
#: ``offered`` = the question was asked (marked at OFFER, like the calendar's
#: ``_CAL_ASKED`` — "no" and "ignored" are the same treatment, and a question
#: re-asked on every plan is worse than one that goes unanswered);
#: ``declined`` = traveller said no; ``graduated`` = promoted to a stated
#: preference on trip-preferences.md.
GRADUATION_OFFERED = "offered"
GRADUATION_DECLINED = "declined"
GRADUATION_GRADUATED = "graduated"

#: ``venue_observations[].polarity`` — Tier-2 opinion evidence, or ``""`` for
#: a plain sighting. Only *documented* opinion writes this (the span-verified
#: LLM pass); a venue merely named in a table or itinerary stays neutral.
#: Still guidance-only: a recorded "dislike" here never reaches an exclusion
#: input — it blocks graduation (offering to SAVE a documented dislike as a
#: preference would invert the writer's own words) and is phrased into
#: prompt lines with hint-free words.
POLARITY_LIKE = "like"
POLARITY_DISLIKE = "dislike"
_VALID_POLARITY = ("", POLARITY_LIKE, POLARITY_DISLIKE)

#: Strongest-evidence ordering, used when the same venue is seen again.
#: ``visited`` (a past plan put it on an actual itinerary) outranks
#: ``mentioned`` (some document names it — receipt, statement, *or* a future
#: itinerary we cannot date) which outranks ``planned`` (our own plan, whose
#: dates say the trip has not happened yet).
#:
#: ⚠️ Tier-1 document extraction records ``mentioned``, NOT ``visited``: an
#: ingested travel document is as likely to be a future itinerary as a
#: record of something done (an OneNote driving plan written days before the
#: trip), and the extractor has no date to tell them apart. Overclaiming a
#: visit from a future plan is exactly the presence→preference collapse this
#: page's design exists to prevent.
_EVIDENCE_RANK = {"planned": 0, "mentioned": 1, "visited": 2}


def observations_path() -> str:
    """Repo-relative path of the observations page. Needs the ``.md`` — see
    :func:`preferences_path` for why."""
    return f"{PAGE_TYPE}/{OBSERVATIONS_SLUG}.md"


def read_venue_observations(wiki_store: Any) -> list[dict[str, Any]]:
    """Structured observation records, or ``[]`` when there are none yet.

    Each record is normalised on read (name required; ``sources`` coerced to
    a list; ``count`` always ``len(sources)``) so a hand-edited frontmatter
    cannot inject a shape the readers do not expect. ``graduation`` passes
    through from the page (default ``""`` = never asked) — it is part of the
    record, not a cache, so it survives every read/modify/write cycle here.
    """
    if wiki_store is None:
        return []
    try:
        page = wiki_store.read_page(observations_path())
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001 — a missing read must not break anything
        logger.warning("Could not read venue observations: %s", exc)
        return []

    raw = page.metadata.get("venue_observations", [])
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for record in raw:
        if not isinstance(record, dict):
            continue
        name = str(record.get("name") or "").strip()
        if not name:
            continue
        sources = [
            str(s) for s in (record.get("sources") or []) if str(s or "").strip()
        ]
        evidence = str(record.get("evidence") or "mentioned").strip().casefold()
        if evidence not in _EVIDENCE_RANK:
            evidence = "mentioned"
        graduation = str(record.get("graduation") or "").strip().casefold()
        if graduation not in (
            GRADUATION_OFFERED, GRADUATION_DECLINED, GRADUATION_GRADUATED,
        ):
            graduation = ""
        polarity = str(record.get("polarity") or "").strip().casefold()
        if polarity not in _VALID_POLARITY:
            polarity = ""
        out.append({
            "name": name,
            "category": str(record.get("category") or "food").strip().casefold(),
            "kind": str(record.get("kind") or "chain").strip().casefold(),
            "evidence": evidence,
            "sources": sources[:MAX_OBSERVATION_SOURCES],
            "count": len(sources),
            "last_seen": str(record.get("last_seen") or ""),
            "graduation": graduation,
            "polarity": polarity,
        })
    return out


def record_venue_observation(
    wiki_store: Any,
    *,
    name: str,
    source: str,
    category: str = "food",
    evidence: str = "mentioned",
    kind: str = "chain",
    seen_at: str | None = None,
    polarity: str = "",
) -> bool:
    """Upsert one observation. Returns ``True`` if the page was written.

    ``source`` identifies *where* the sighting came from (``file:…`` or
    ``plan:<id>``) — dedupe runs on it, so re-draining the same document or
    re-saving the same plan increments nothing. Best-effort like every other
    wiki write here: a wiki that cannot be written must not fail the job that
    produced the observation.

    ``polarity`` (``""``/``like``/``dislike``) is Tier-2 opinion evidence.
    ⚠️ **First non-empty wins**: a later neutral sighting never clears an
    opinion, and a later contradicting opinion does not flip it either —
    without a rule the record would thrash on every re-drain of documents
    that disagree, and last-writer-wins would make the outcome depend on
    queue order rather than on evidence.
    """
    name = " ".join(str(name or "").split()).strip()
    source = str(source or "").strip()
    if wiki_store is None or not name or not source:
        return False
    evidence = str(evidence or "").strip().casefold()
    if evidence not in _EVIDENCE_RANK:
        evidence = "mentioned"
    polarity = str(polarity or "").strip().casefold()
    if polarity not in _VALID_POLARITY:
        polarity = ""

    from src.llm.place_ranking import normalise_name

    records = read_venue_observations(wiki_store)
    key = normalise_name(name)
    record = next(
        (r for r in records if normalise_name(r["name"]) == key), None
    )
    last_seen = seen_at or datetime.now(timezone.utc).isoformat()
    if record is None:
        records.append({
            "name": name,
            "category": str(category or "food").strip().casefold() or "food",
            "kind": str(kind or "chain").strip().casefold() or "chain",
            "evidence": evidence,
            "sources": [source],
            "count": 1,
            "last_seen": last_seen,
            "graduation": "",
            "polarity": polarity,
        })
    else:
        if source not in record["sources"]:
            record["sources"].append(source)
            record["count"] = len(record["sources"][:MAX_OBSERVATION_SOURCES])
        # Strongest evidence wins: one real visit outranks any number of plans.
        if _EVIDENCE_RANK[evidence] > _EVIDENCE_RANK.get(record["evidence"], 0):
            record["evidence"] = evidence
        # First non-empty opinion wins (see the docstring): a neutral
        # re-drain must not clear a recorded opinion, and two contradicting
        # documents must not flip-flop the record on every queue order.
        if polarity and not record.get("polarity"):
            record["polarity"] = polarity
        record["last_seen"] = last_seen
    return _write_observations(wiki_store, records)


def _write_observations(
    wiki_store: Any, records: list[dict[str, Any]],
    cuisine_graduations: dict[str, str] | None = None,
) -> bool:
    """Replace the observations page (content + metadata) atomically.

    ⚠️ ``cuisine_graduations`` defaults to *read-back* (the pattern
    ``write_preferences`` established): the page's metadata is rewritten
    wholesale on every venue-record write, so a caller updating venue state
    must still carry the cuisine-graduation map through — otherwise marking
    one venue graduated would silently un-ask every cuisine question.
    """
    if wiki_store is None:
        return False
    if cuisine_graduations is None:
        cuisine_graduations = read_cuisine_graduations(wiki_store)
    if records:
        lines = [""]
        for record in records:
            evidence = record.get("evidence", "visited")
            count = int(record.get("count") or 0)
            polarity = record.get("polarity") or ""
            tag = f", {polarity} opinion" if polarity else ""
            lines.append(
                f"- {record['name']} — {evidence}, {count} source(s){tag}"
            )
        body = _OBSERVATIONS_HEADER + "\n".join(lines) + "\n"
    else:
        body = _OBSERVATIONS_HEADER.rstrip() + "\n"
    try:
        wiki_store.write_page(
            page_type=PAGE_TYPE,
            slug=OBSERVATIONS_SLUG,
            title="Venue observations",
            content=body,
            tags=[TRIP_TAG, "observations"],
            metadata={
                "scope": "observations",
                "venue_observations": records,
                "cuisine_graduations": dict(cuisine_graduations or {}),
            },
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write venue observations: %s", exc)
        return False


def venue_observation_lines(wiki_store: Any) -> list[str]:
    """Prose guidance lines for the observation page, or ``[]``.

    ⚠️ **Guidance only, and structurally never a filter.** Callers add these
    to prompt text *without* passing them through
    :func:`exclusions_from_preferences` — presence evidence has no negation
    cue to honour, and the callers keep the two lists separate so no phrasing
    accident can turn "seen it four times" into "never show this". The
    phrasing below also deliberately avoids every negation hint (``no``,
    ``not``, ``never``, …) as belt-and-braces.
    """
    lines: list[str] = []
    for record in read_venue_observations(wiki_store):
        count = int(record.get("count") or 0)
        evidence = record.get("evidence")
        if evidence == "visited":
            base = f"{record['name']} — visited on past trips"
        elif evidence == "planned":
            base = f"{record['name']} — listed in a planned trip"
        else:
            base = f"{record['name']} — appears in the traveller's documents"
        # ⚠️ Sentiment phrased as "positive/negative mention" — every one of
        # the prose-filter's negation cues ("not", "dislike", "without", …)
        # is absent, so even a future caller that feeds these lines to
        # exclusions_from_preferences could not turn an observed opinion
        # into a filter. The structural separation is the guarantee; the
        # wording is the belt on the braces (pinned by test).
        polarity = str(record.get("polarity") or "")
        tag = ""
        if polarity == POLARITY_LIKE:
            tag = ", positive mention"
        elif polarity == POLARITY_DISLIKE:
            tag = ", negative mention"
        lines.append(f"{base} (per {count} source(s){tag})")
    return lines


# ---------------------------------------------------------------------------
# Graduation — observations the traveller is asked to promote, once
# ---------------------------------------------------------------------------


def graduation_candidates(
    wiki_store: Any, *, min_sources: int = GRADUATION_MIN_SOURCES,
) -> list[dict[str, Any]]:
    """Observations frequent enough to offer as a stated preference, best first.

    The filter is deliberately three-way:

    * **frequency** — under *min_sources* sightings, nothing to say; one
      receipt proves nothing about a habit.
    * **graduation state** — ``offered``, ``declined`` and ``graduated`` are
      all terminal. Asking twice reads as not having listened, and the
      traveller's "no" must stick as firmly as their "yes".
    * **already stated** — if trip-preferences.md already names the venue
      (either polarity — a stated *dislike* makes the question absurd), the
      observation has nothing left to graduate into.

    Food-category only: a hotel observation has no consumer on the meal
    preference page yet, and offering to save one promises a behaviour that
    does not exist (the write-only trap).
    """
    if wiki_store is None:
        return []
    from src.llm.place_ranking import normalise_name

    try:
        observations = read_venue_observations(wiki_store)
        stated = read_venue_preferences(wiki_store)
        stated_lines = read_preferences(wiki_store)
    except Exception as exc:  # noqa: BLE001 — an offer must never break anything
        logger.warning("Graduation candidates unavailable: %s", exc)
        return []

    stated_keys = {normalise_name(r["name"]) for r in stated if r.get("name")}
    # A prose line counts as stated too: preferences can be hand-edited into
    # the page without a structured record, and offering to save what they
    # already wrote is the same failure as re-asking a declined question.
    stated_keys |= {normalise_name(line) for line in stated_lines if line}

    out: list[dict[str, Any]] = []
    for record in observations:
        if record.get("category") != "food":
            continue
        if int(record.get("count") or 0) < max(1, int(min_sources)):
            continue
        if record.get("graduation"):
            continue
        # A documented dislike is never a graduation candidate: the only
        # graduation action writes a stated LIKE, so offering it would invert
        # the writer's own words. The dislike still reaches prompts as
        # guidance (see venue_observation_lines).
        if record.get("polarity") == POLARITY_DISLIKE:
            continue
        key = normalise_name(record["name"])
        if not key:
            continue
        # Substring either way: "Chili's" stated must cover the observed
        # "Chili's Grill & Bar", and vice versa — a brand is one entity in
        # both directions (the same logic apply_exclusions uses).
        if any(s and (s in key or key in s) for s in stated_keys if s):
            continue
        out.append(dict(record))
    out.sort(key=lambda r: (-int(r.get("count") or 0), r["name"].casefold()))
    return out


def set_graduation_state(
    wiki_store: Any, name: str, state: str,
) -> bool:
    """Transition one observation's graduation state. Returns if written.

    States come from the ``GRADUATION_*`` constants; ``""`` re-opens a
    previously offered question and exists for exactly one caller: a
    graduation whose *save* failed after the offer flag was already written.
    Any other value is rejected rather than stored, so a caller typo cannot
    silently un-block a question the traveller already answered.
    """
    if state not in ("", GRADUATION_OFFERED, GRADUATION_DECLINED,
                     GRADUATION_GRADUATED):
        logger.warning("Ignoring unknown graduation state %r", state)
        return False
    if wiki_store is None:
        return False
    from src.llm.place_ranking import normalise_name

    try:
        records = read_venue_observations(wiki_store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read observations for graduation: %s", exc)
        return False
    key = normalise_name(name)
    record = next(
        (r for r in records if normalise_name(r["name"]) == key), None
    )
    if record is None:
        return False
    record["graduation"] = state
    return _write_observations(wiki_store, records)


# -- Cuisine graduation: the class-level twin of the venue question --------


def read_cuisine_graduations(wiki_store: Any) -> dict[str, str]:
    """``{cuisine: state}`` from the observations page, or ``{}``.

    Lives on the OBSERVATIONS page (evidence side), not the preferences
    page — exactly where venue graduation state lives. The state says the
    question was asked, which is a claim about evidence, not a preference.
    """
    if wiki_store is None:
        return {}
    try:
        page = wiki_store.read_page(observations_path())
    except FileNotFoundError:
        return {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read cuisine graduations: %s", exc)
        return {}
    raw = page.metadata.get("cuisine_graduations", {})
    if not isinstance(raw, dict):
        return {}
    valid = (GRADUATION_OFFERED, GRADUATION_DECLINED, GRADUATION_GRADUATED)
    return {
        str(k): str(v)
        for k, v in raw.items()
        if str(v) in valid
    }


def set_cuisine_graduation_state(
    wiki_store: Any, cuisine: str, state: str,
) -> bool:
    """Transition one cuisine's graduation state. Returns if written.

    Same contract as :func:`set_graduation_state` for venues, including the
    ``""`` re-open (a graduation whose *save* failed must come back as a
    candidate rather than dead-end behind an offer flag that was already
    written). Keys are normalised so "BBQ" and "bbq" are the same question.
    """
    if state not in ("", GRADUATION_OFFERED, GRADUATION_DECLINED,
                     GRADUATION_GRADUATED):
        logger.warning("Ignoring unknown graduation state %r", state)
        return False
    if wiki_store is None:
        return False
    from src.llm.place_ranking import normalise_name

    key = normalise_name(cuisine)
    if not key:
        return False
    try:
        records = read_venue_observations(wiki_store)
        graduations = read_cuisine_graduations(wiki_store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read observations for graduation: %s", exc)
        return False
    if state:
        graduations[key] = state
    else:
        graduations.pop(key, None)
    return _write_observations(wiki_store, records, graduations)


def cuisine_graduation_candidates(
    wiki_store: Any, *,
    min_sources: int = GRADUATION_MIN_SOURCES,
    min_venues: int = GRADUATION_MIN_VENUES,
) -> list[dict[str, Any]]:
    """Cuisines frequent enough in the observations to offer once, best first.

    Fully DERIVED — no cuisine observations exist to store: a class becomes
    a candidate when the food venues already observed match it through the
    place-ranking lexicon. The three gates, each preventing a specific bad
    question:

    * **≥ min_venues distinct venues** — one chain habit graduates the VENUE,
      not the class (asking "save mexican?" straight after "save Taco Bell?"
      is the same evidence twice); two different places makes it a claim
      about a class.
    * **≥ min_sources combined sightings** — the same frequency bar venue
      graduation uses.
    * **no documented dislike among the matches** (polarity, like venue
      graduation), **no already-stated cuisine with a token-family overlap**
      (saying "no barbecue" blocks the "bbq" candidate — synonyms resolve
      through the lexicon, so "barbecue" and "bbq" are one family), and
      **no terminal graduation state** (offered/declined/graduated all mean
      the traveller has had their say).
    """
    if wiki_store is None:
        return []
    from src.llm.place_ranking import (
        CUISINE_TOKENS,
        cuisine_matches,
        cuisine_tokens,
        normalise_name,
    )

    try:
        observations = read_venue_observations(wiki_store)
        stated = read_cuisine_preferences(wiki_store)
        graduations = read_cuisine_graduations(wiki_store)
    except Exception as exc:  # noqa: BLE001 — an offer never breaks a reply
        logger.warning("Cuisine graduation candidates unavailable: %s", exc)
        return []

    pool = [
        o for o in observations
        if str(o.get("category") or "").casefold() == "food"
        and str(o.get("polarity") or "") != POLARITY_DISLIKE
    ]
    stated_families = [
        set(cuisine_tokens(s["cuisine"])) for s in stated if s.get("cuisine")
    ]
    terminal = (GRADUATION_OFFERED, GRADUATION_DECLINED, GRADUATION_GRADUATED)

    out: list[dict[str, Any]] = []
    for cuisine in CUISINE_TOKENS:
        if graduations.get(normalise_name(cuisine)) in terminal:
            continue
        family = set(cuisine_tokens(cuisine))
        if any(family & known for known in stated_families):
            continue
        matching = [
            o for o in pool if cuisine_matches(o["name"], "", {cuisine})
        ]
        if len(matching) < max(1, int(min_venues)):
            continue
        sources = sum(int(o.get("count") or 0) for o in matching)
        if sources < max(1, int(min_sources)):
            continue
        out.append({
            "cuisine": cuisine,
            "venues": len(matching),
            "sources": sources,
        })
    out.sort(key=lambda c: (-int(c["sources"]), c["cuisine"]))
    return out


_OBSERVATIONS_HEADER = (
    "# Venue observations\n\n"
    "Machine-extracted sightings from ingested documents and generated plans. "
    "Evidence of *presence*, never of preference: nothing here changes a "
    "ranking until the traveller promotes it to travel/trip-preferences.md.\n\n"
)


# ---------------------------------------------------------------------------
# Tier 0 — harvesting our own generated plans (zero LLM, zero regex)
# ---------------------------------------------------------------------------


def venue_from_label(label: str) -> str:
    """The venue name out of a rendered meal-stop label, or ``""``.

    Meal labels render as ``"Lunch at 12:00 — Chili's — exit 42 (5 min
    off highway)"``, so the venue is the second ``" — "``-delimited part. A
    stop with no venue yields ``""``. ⚠️ This is the ONE parser for the
    label format — ``road_trip_planner._venue_from_label`` delegates here so
    the ledger, the harvester and the alternatives picker cannot drift apart
    when the render changes.
    """
    parts = str(label or "").split(" — ")
    return parts[1].strip() if len(parts) > 1 else ""


def _plan_evidence(trip_plan: Any, *, today: str | None = None) -> str:
    """``visited`` when the plan's last day is in the past, else ``planned``.

    A written plan is a wish, not a trip: recording a future itinerary as
    "visited" would inflate exactly the evidence class that must stay honest.
    Dates are compared as ISO strings (``YYYY-MM-DD`` sorts lexicographically),
    so no datetime parsing is needed; a plan with no readable dates stays
    ``planned`` — conservative in the direction that never overclaims.
    """
    cutoff = today or datetime.now().date().isoformat()
    dates = [
        str(getattr(day, "date", "") or "")[:10]
        for day in (getattr(trip_plan, "days", None) or [])
    ]
    dates = [d for d in dates if len(d) == 10 and d[4] == "-" and d[7] == "-"]
    if not dates:
        return "planned"
    return "visited" if max(dates) < cutoff else "planned"


def harvest_plan_observations(
    wiki_store: Any, trip_plan: Any, *, evidence: str | None = None,
) -> int:
    """Record every meal venue on *trip_plan* as an observation.

    Tier 0 of the extraction pipeline — the plan is already a structured
    object in hand, so this is a walk, not an extraction: no LLM, no regex,
    no queue. Called from the trip-page writer (live path) and from the
    daily task (backfill of plans stored before this code existed); both
    are idempotent because the observation ``source`` is ``plan:<plan_id>``
    and a re-harvest of an unchanged plan changes nothing.

    Returns the number of records written. Failures are swallowed per the
    rules of every wiki write here: the trip page must not fail because the
    observation page could not be updated.
    """
    if wiki_store is None or trip_plan is None:
        return 0
    plan_id = str(getattr(trip_plan, "plan_id", "") or "")
    if not plan_id:
        return 0
    source = f"plan:{plan_id}"
    kind = evidence if evidence in {"visited", "planned"} else None
    kind = kind or _plan_evidence(trip_plan)
    written = 0
    for day in getattr(trip_plan, "days", None) or []:
        for stop in getattr(day, "stops", None) or []:
            stop_kind = getattr(stop, "kind", None)
            if stop_kind is None or getattr(stop_kind, "value", "") != "meal":
                continue
            name = venue_from_label(getattr(stop, "label", ""))
            if not name:
                continue
            if record_venue_observation(
                wiki_store, name=name, source=source,
                category="food", evidence=kind,
            ):
                written += 1
    return written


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
