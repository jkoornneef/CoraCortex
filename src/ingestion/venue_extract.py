"""Tier-1 venue extraction: pure code over the shadow queue, no LLM.

The funnel, and where the LLM would enter
-----------------------------------------
Phase 2 asks "what venues does this document mention?" without LLM-ing every
ingest. This module is the code half:

1. **Address form** — ``Chili's Grill & Bar, 3220 Fashion Center Blvd,
   Newark, DE 19702``. The name rides directly in front of a street address,
   so a regex finds it with no interpretation at all. Real travel documents
   are full of these (an OneNote driving plan carries three).

2. **Meal-verb form** — ``meet/eat/lunch/dinner at Franks Pub``. The meal
   verb plus "at" is the document's own venue marker; still no
   understanding required, only pattern shape.

Everything else — "we always stop somewhere quiet on the way down", sentiment,
who liked what — is *Tier 2*, deliberately absent here: that is the job that
genuinely needs a model, and it processes only what this tier flags rather
than the whole corpus. Adding a regex here that *almost* understands prose
would be worse than not having it: a wrong venue recorded with real-looking
confidence is the failure mode this whole pipeline is shaped to avoid.

⚠️ **Output is evidence, not preference.** Everything extracted is recorded
as an observation (``trip_memory.record_venue_observation``) — guidance for a
model to weigh, never a filter or a ranking bonus. See the module docstring
on ``venue-observations.md`` for why that line matters.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.plugins.skills.trip_memory import record_venue_observation
from src.stores.extract_queue import DEFAULT_BATCH_SIZE, ExtractQueue

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pattern 1 — "Name, 123 Street Suffix, City, ST|Province Postal"
# ---------------------------------------------------------------------------

#: Street-type tokens accepted between the house number and the city. Both
#: US and Canadian forms are wanted (the app's locale is Canadian): the
#: postal group accepts ``K1A 0B1`` beside the US ``90210``.
_ADDRESS_RE = re.compile(
    r"(?P<name>[^,\n|<]{1,60}?),\s*"
    r"\d{1,5}\s+[A-Za-z][\w.'-]*(?:\s+[A-Za-z][\w.'-]*){0,5}\s+"
    r"(?:st|street|ave|avenue|rd|road|blvd|boulevard|dr|drive|ln|lane|way|"
    r"ct|court|pkwy|parkway|hwy|highway|cir|circle|ter|terrace|pl|place|"
    r"sq|square|trl|trail)\.?"
    # Optional trailing qualifier: Canadian directionals ("St W", "Ave N")
    # and unit designators sit after the suffix, before the city comma.
    r"(?:\s+(?:[NSEW]\.?|east|west|north|south))?"
    r"\s*,\s*[A-Za-z][\w.'-]+(?:\s+[A-Za-z][\w.'-]+)*"
    r",\s*[A-Za-z]{2}\s+"
    r"(?:\d{5}(?:-\d{4})?|[A-Za-z]\d[A-Za-z]\s?\d[A-Za-z]\d)"
    r"\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Pattern 2 — "meal verb … at Venue Name"
# ---------------------------------------------------------------------------

#: Meal words that make an "at <name>" phrase a dining mention. `drinks` and
#: `food` included: "drinks at The Cannon" and "food at the cafeteria" are
#: exactly the shape we want.
#:
#: ⚠️ Scoped ``(?i:...)`` — sentence-initial "Dinner at ..." must match as
#: well as mid-sentence "for dinner at ...". Deliberately NOT a whole-regex
#: IGNORECASE: the venue-name pattern below depends on capitalisation for
#: precision ("lunch at theairport" must stay a non-match).
_MEAL_VERB = (
    "(?i:meet(?:ing)?|eat|ate|eating|dinner|lunch|breakfast|brunch|supper|"
    "drinks?|food|meal|sandwich(?:es)?|pizza|sushi|bbq)"
)

#: The venue name after "at". Capitalised words plus the connectives real
#: multi-word venue names use ("Bar and Grill", "Cafe de la") so a name is
#: not truncated at "and".
_VERB_WORD = r"[A-Z][\w&'.-]*|(?:and|of|the|de|la|del|da|van|von|bin)"
_VERB_NAME = (
    rf"(?P<name>(?:{_VERB_WORD})(?:\s+(?:{_VERB_WORD}|\d{{1,4}})){{0,4}})"
)
_MEAL_AT_RE = re.compile(
    rf"\b{_MEAL_VERB}\b[^.\n|]{{0,40}}?\bat\s+(?:the\s+)?{_VERB_NAME}"
)

#: Venue-name shapes that are prose, not places. Weekdays/months appear in
#: travel documents constantly ("meet at Friday"); plain nouns are the
#: residue of a pattern that matched a sentence. Word-matched casefolded.
_NON_VENUE_NAMES = frozenset({
    "home", "work", "house", "office", "school", "the", "a", "an", "our",
    "my", "their", "his", "her", "its", "one", "two", "place", "somewhere",
    "anywhere", "hotel", "motel", "restaurant", "cafe", "bar", "pub",
    # weekdays and months, any casing (documents date everything)
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
})

#: Words that make an address-form extract food rather than "some place".
_FOOD_HINTS = (
    "grill", "diner", "restaurant", "pizza", "kitchen", "cafe", "café",
    "coffee", "bbq", "barbecue", "bistro", "eatery", "steakhouse",
    "tavern", "pub", "burger", "taco", "chicken", "seafood", "sushi",
    "bakery", "bagel", "sub", "sandwich", "noodle", "ramen", "curry",
    "pasta", "italian", "mexican", "chinese", "indian", "thai", "greek",
    "doughnut", "donut", "ice cream", "creamery", "deli", "wings",
    "roadhouse", "grill house", "steak", "rib", "bbq joint", "taqueria",
    "trattoria", "pizzeria", "panineria", "waffle", "pancake", "crepe",
)


# ---------------------------------------------------------------------------
# Tier 2 — sentiment over what Tier 1 flagged (the only LLM in this module)
# ---------------------------------------------------------------------------

#: How close to a venue mention an opinion cue must sit to flag the document.
#: Proximity, not document-wide: a receipt that says "we loved the view" a
#: page away from a venue line is not an opinion about the venue, and every
#: false flag costs a model call from a bounded daily budget.
SENTIMENT_WINDOW = 160

#: Opinion cues — words that mean somebody is *evaluating* something. Kept
#: deliberately cue-shaped rather than clever: this regex only decides
#: whether a flagged document earns a model call, and a missed cue degrades
#: to "no sentiment recorded" while a greedy one wastes budget.
_SENTIMENT_CUE_RE = re.compile(
    r"\b(?:love[sd]?|hate[sd]?|dislike[sd]?|terrible|awful|amazing|"
    r"delicious|disgusting|gross|favorite|favourite|best|worst|"
    r"overrated|underrated|never\s+again|must\s+try|yuck|yum|"
    r"excellent|horrible|brilliant|fantastic|disappoint(?:ed|ing)|"
    r"bland|greasy|ruined|recommend(?:s|ed)?)\b",
    re.IGNORECASE,
)

#: Never send more than this to the opinion model — a personal document is
#: evidence, not context, and the venue names are already known.
MAX_OPINION_CHARS = 6000

#: Hard cap on opinions accepted from one response.
MAX_OPINIONS = 10

#: System text for the opinion call. Structured extraction, no tools, no
#: history — the contract every profile-less "extract JSON" call in this
#: codebase already follows.
OPINION_SYSTEM = (
    "Extract venue opinions as JSON only. No commentary, no markdown fence."
)

#: Default opinion-call budget per drain run (see ``drain``).
DEFAULT_OPINION_BUDGET = 10


def _near_a_mention(text: str, mentions: list[dict[str, str]]) -> bool:
    """Does a sentiment cue sit within :data:`SENTIMENT_WINDOW` of a mention?"""
    if not mentions or not text:
        return False
    folded = text.casefold()
    for mention in mentions:
        needle = mention["name"].casefold()
        if not needle:
            continue
        idx = folded.find(needle)
        while idx != -1:
            start = max(0, idx - SENTIMENT_WINDOW)
            stop = idx + len(mention["name"]) + SENTIMENT_WINDOW
            if _SENTIMENT_CUE_RE.search(text[start:stop]):
                return True
            idx = folded.find(needle, idx + 1)
    return False


def needs_sentiment_pass(text: str, mentions: list[dict[str, str]]) -> bool:
    """True when *text* warrants the Tier-2 opinion call.

    Two gates, both required: Tier 1 must have found a venue (Tier 2
    processes only what the funnel flags — an anchorless document would make
    the model invent what to opine about), and an opinion cue must sit near
    one of those mentions.
    """
    return bool(mentions) and _near_a_mention(text, mentions)


def build_opinion_prompt(text: str, venue_names: list[str]) -> str:
    """The Tier-2 prompt: opinions about *these* venues, verbatim spans only."""
    snippet = text[:MAX_OPINION_CHARS]
    listed = ", ".join(dict.fromkeys(venue_names))[:500]
    return (
        "Document:\n---\n"
        f"{snippet}\n---\n\n"
        f"Venues mentioned in it: {listed}\n\n"
        "Extract every opinion the writer expresses about any of these "
        "venues. Return JSON only, in this exact shape:\n"
        '{"opinions": [{"venue": "<verbatim text from the document>", '
        '"polarity": "like"|"dislike"}]}\n\n'
        "Rules:\n"
        '- "venue" MUST be copied VERBATIM from the document — an exact span, '
        "same spelling and capitalisation. A name that is not in the document "
        "is wrong even if it is a real restaurant.\n"
        "- Only opinions actually written there; never infer one from a visit "
        "alone.\n"
        f"- At most {MAX_OPINIONS} opinions, most explicit first.\n"
        '- Empty answer: {"opinions": []}'
    )


def _locate_span(needle: str, text: str) -> str | None:
    """*needle* as it actually appears in *text*, or ``None``.

    The verification half of the no-hallucination guarantee: a returned name
    must exist in the source. Case-tolerant (a model lowercasing "Chili's" is
    not inventing it) but round-trip-checked — the caller records the
    DOCUMENT's spelling, exactly like ``apply_ranking`` renders the corpus
    spelling rather than the model's.
    """
    needle = str(needle or "")
    if not needle or needle in text:
        return needle or None
    idx = text.casefold().find(needle.casefold())
    if idx < 0:
        return None
    found = text[idx:idx + len(needle)]
    # Round-trip: slicing by casefolded offset can drift on exotic case
    # mappings (ß/İ); if the slice does not read back as the needle, drop it
    # rather than record a mangled span.
    return found if found.casefold() == needle.casefold() else None


def parse_opinions(response: str, text: str) -> list[dict[str, str]]:
    """Opinions from *response* that are verifiably about *text*, or ``[]``.

    Every row is span-checked against the document before it can exist —
    a hallucinated venue has nowhere to survive, because its name simply is
    not a substring of the input (the ``apply_ranking`` membership check,
    restated for extraction). Malformed JSON is a quiet empty answer: this
    call is background advice, never load-bearing.
    """
    raw = str(response or "").strip()
    if not raw:
        return []
    # Tolerate a ```json fence; nothing else is worth forgiving.
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    try:
        import json

        data = json.loads(raw)
    except (ValueError, TypeError):
        logger.debug("Opinion response was not JSON; ignoring")
        return []
    rows = (data or {}).get("opinions") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return []

    from src.llm.place_ranking import normalise_name

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows[:MAX_OPINIONS]:
        if not isinstance(row, dict):
            continue
        span = _locate_span(str(row.get("venue") or ""), text)
        polarity = str(row.get("polarity") or "").strip().casefold()
        if not span or polarity not in ("like", "dislike"):
            continue
        key = normalise_name(span)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append({"name": span, "polarity": polarity, "key": key})
    return out


#: Words that may sit between a venue's own words without ending the name:
#: "Shuttle and Cruise Parking" must not be cut at "and", but "We loved
#: Chili's…" must be cut at "Chili's" — so a lowercase *connective* never
#: opens a boundary while an ordinary lowercase word does.
_NAME_CONNECTIVES = frozenset({
    "and", "of", "the", "at", "in", "on", "for", "to", "de", "la", "van",
    "von", "bin", "del", "da", "&",
})


def _strip_sentence_lead_in(name: str) -> str:
    """Drop prose that ran into an address with no delimiter to split on.

    Measured against real text: ``"We loved Chili's Grill & Bar, 3220
    Fashion Center Blvd, …"`` has no colon, pipe or tag between the sentence
    and the venue, so the address pattern's name capture takes the whole
    sentence — which then reaches the observation page as a venue called
    "We loved Chili's Grill & Bar". The venue is located at the last
    capitalised word that follows a non-connective lowercase word.
    """
    words = name.split()
    for i in range(len(words) - 1, 0, -1):
        current, previous = words[i], words[i - 1]
        if (
            current[:1].isupper()
            and previous[:1].islower()
            and previous.casefold().strip(".,") not in _NAME_CONNECTIVES
        ):
            return " ".join(words[i:])
    return name


def _clean_address_name(raw: str) -> str:
    """Name residue from the address pattern, stripped of markup around it.

    The pattern's name class deliberately tolerates whatever sat in the cell
    before the address (markdown pipes are excluded, but HTML like
    ``...black'>Chili's`` is not), so the cleanup takes the last segment
    after ``>`` **and** after ``:`` — covering both the corpus's ``<span>``
    table cells and prose prefixes like "Stop was here: Chili's Grill & Bar" —
    then drops any sentence lead-in that had no delimiter at all (see
    :func:`_strip_sentence_lead_in`). Colons inside a venue name itself are
    vanishingly rare; prose leading into an address is common.
    """
    name = raw.split(">")[-1]
    name = name.split(":")[-1]
    name = name.strip(" \t'\"“”‘’=")
    name = re.sub(r"\s+", " ", name)
    name = _strip_sentence_lead_in(name)
    return name.strip(" -–—,;")


def _plausible(name: str) -> str:
    """The venue name if it reads like one, else ``""``.

    Conservative on purpose — this tier's value is precision. Every guard
    here corresponds to something travel documents actually contain that the
    patterns over-capture: markup residue, times, bare prose nouns.
    """
    name = _clean_address_name(name)
    if not name or len(name) > 60:
        return ""
    if not name[0].isalpha():
        return ""  # "8:30", "12" — times and numbers are not venues
    words = name.split()
    # ⚠️ 5, not 6: measured against real text — "We loved Chili's Grill &
    # Bar, 3220 Fashion Center Blvd, …" came through as a SIX-word venue
    # named "We loved Chili's Grill & Bar", polluting the observation page
    # with a sentence fragment. A genuine venue name that long is rare and
    # can still arrive via the meal-verb pattern (shorter capture); a
    # prose-lead address is common and cannot self-correct.
    if len(words) > 5:
        return ""
    if not any(c.isalpha() for c in name):
        return ""
    if name.casefold().strip(".") in _NON_VENUE_NAMES:
        return ""
    if all(w.casefold().strip(".,") in _NON_VENUE_NAMES for w in words):
        return ""
    return name


def extract_venue_mentions(text: str) -> list[dict[str, str]]:
    """Venue mentions in *text*, deduplicated, in document order.

    Each result: ``{"name", "category", "pattern"}`` where category is
    ``food`` (a meal verb or a food-shaped name carried the mention) or
    ``place`` (an address with no dining signal — could be a hotel or a
    store). The category is recorded, not acted on: no consumer filters on it
    yet, and inventing a consumer for unread evidence is how a write-only
    feature starts looking like it works.
    """
    if not text:
        return []
    seen: set[str] = set()
    out: list[dict[str, str]] = []

    def _emit(name: str, category: str, pattern: str) -> None:
        key = name.casefold()
        if not name or key in seen:
            return
        seen.add(key)
        out.append({"name": name, "category": category, "pattern": pattern})

    for match in _ADDRESS_RE.finditer(text):
        name = _plausible(match.group("name"))
        if not name:
            continue
        lowered = name.casefold()
        category = (
            "food" if any(hint in lowered for hint in _FOOD_HINTS) else "place"
        )
        _emit(name, category, "address")

    for match in _MEAL_AT_RE.finditer(text):
        name = _plausible(match.group("name"))
        if not name:
            continue
        _emit(name, "food", "meal_verb")

    return out


# ---------------------------------------------------------------------------
# The drain — one bounded run over the queue
# ---------------------------------------------------------------------------


def drain(
    queue: ExtractQueue | None,
    wiki_store: Any,
    *,
    max_docs: int = DEFAULT_BATCH_SIZE,
    llm: Any = None,
    llm_budget: int = DEFAULT_OPINION_BUDGET,
    source: str = "file",
) -> dict[str, int]:
    """Process up to *max_docs* queued documents into observations.

    ⚠️ **Bounded and self-clearing.** Claims a batch (the rest waits for the
    next scheduled run — a backlog delays extraction, never ingest and never
    planning), records what it finds, and **deletes each row as it is
    processed**, so steady-state queue depth is "new since the last run".
    A failure marks the row for retry rather than losing it; three failures
    drop it with a warning rather than blocking the queue.

    Per document, the two tiers run in order:

    1. **Tier 1** (always, pure code) — address/meal-verb mentions, recorded
       neutral.
    2. **Tier 2** (only if :func:`needs_sentiment_pass` flags the document)
       — one narrow LLM call via *llm*, opinions span-verified against the
       source before they can be recorded. Budget = ``llm_budget`` calls per
       run; **exhausted budget defers the row** (``queue.release``) to the
       front of the next run instead of dropping the pass. When *llm* is
       ``None`` — tests, or an install without a model — the row finishes on
       Tier 1 alone rather than pending forever.

    Idempotent by construction: re-draining a document hits the same
    ``source`` key in ``record_venue_observation`` and changes nothing — which
    is what makes crash recovery (stale ``processing`` rows reclaimed on the
    next run) safe to do blindly.
    """
    empty = {
        "claimed": 0, "extracted": 0, "observations": 0,
        "opinions": 0, "deferred": 0, "failed": 0,
    }
    if queue is None:
        return dict(empty)
    try:
        queue.reclaim_stale()
        batch = queue.claim_batch(max_docs)
    except Exception as exc:  # noqa: BLE001 — the job failing must be visible, not fatal
        logger.warning("Venue extract queue unreadable: %s", exc)
        return dict(empty)

    extracted = observations = opinions = deferred = failed = 0
    budget = max(0, int(llm_budget))
    for row in batch:
        try:
            text = str(row.get("text") or "")
            mentions = extract_venue_mentions(text)
            for mention in mentions:
                if record_venue_observation(
                    wiki_store,
                    name=mention["name"],
                    source=f"{source}:{row['file_path']}",
                    category=mention["category"],
                    evidence="mentioned",
                ):
                    observations += 1

            if needs_sentiment_pass(text, mentions):
                if llm is None:
                    # No model wired: finish on Tier 1 rather than parking
                    # the row until an LLM that may never be configured.
                    pass
                elif budget <= 0:
                    queue.release(row["content_hash"])
                    deferred += 1
                    continue
                else:
                    budget -= 1
                    response = llm(
                        build_opinion_prompt(
                            text, [m["name"] for m in mentions],
                        ),
                        OPINION_SYSTEM,
                    )
                    for opinion in parse_opinions(response, text):
                        if record_venue_observation(
                            wiki_store,
                            name=opinion["name"],
                            source=f"{source}:{row['file_path']}",
                            category=_opinion_category(opinion, mentions),
                            evidence="mentioned",
                            polarity=opinion["polarity"],
                        ):
                            opinions += 1

            queue.mark_done(row["content_hash"])
            extracted += 1
        except Exception as exc:  # noqa: BLE001 — one bad document must not stop the drain
            logger.warning(
                "Venue extraction failed for %s: %s", row["file_path"], exc
            )
            queue.mark_failed(row["content_hash"])
            failed += 1

    if batch:
        logger.info(
            "Venue extraction: %d document(s) drained, %d observation(s), "
            "%d opinion(s), %d deferred, %d failed",
            extracted, observations, opinions, deferred, failed,
        )
    return {
        "claimed": len(batch),
        "extracted": extracted,
        "observations": observations,
        "opinions": opinions,
        "deferred": deferred,
        "failed": failed,
    }


def _opinion_category(opinion: dict[str, str], mentions: list[dict[str, str]]) -> str:
    """Category for an opinion, from the Tier-1 mention it belongs to.

    Matched by normalised containment in either direction — the model may
    quote "Chili's" where Tier 1 recorded "Chili's Grill & Bar". Unmatched
    falls back to ``food``: an opinion is almost always about a dining
    venue (the prompt anchors on Tier-1 finds), and mislabeling a hotel's
    opinion as food costs at most a non-graduating observation.
    """
    from src.llm.place_ranking import normalise_name

    key = normalise_name(opinion.get("name") or "")
    if key:
        for mention in mentions:
            mkey = normalise_name(mention["name"])
            if mkey and (mkey in key or key in mkey):
                return str(mention.get("category") or "food")
    return "food"


def enqueue_document(
    queue: ExtractQueue | None,
    *,
    content: str,
    content_hash: str,
    doc_metadata: dict[str, Any],
) -> bool:
    """Queue one freshly stored document. Never raises.

    The write-side shim for ``generic_processor._store_document``: one call,
    guarded, because a queue problem must cost a missed extraction — never a
    failed ingest. Returns whether the queue accepted the row (``False`` for
    a queue-less processor, a missing hash, or an already-queued document).
    """
    if queue is None or not content or not content_hash:
        return False
    try:
        return queue.enqueue(
            content=content,
            content_hash=content_hash,
            file_path=str(doc_metadata.get("file_path") or ""),
            file_name=str(doc_metadata.get("file_name") or ""),
            source_type=str(doc_metadata.get("source_type") or ""),
            file_type=str(doc_metadata.get("file_type") or ""),
        )
    except Exception as exc:  # noqa: BLE001 — ingest path; never propagate
        logger.warning("Could not queue document for venue extraction: %s", exc)
        return False
