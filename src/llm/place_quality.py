"""Decide which imported places are worth *offering* as places to stop.

The exit corpus is OpenStreetMap via pit-stop-app.com, and it is honest about
what it contains: 41,213 places across 883 exits, of which 7,636 are filed as
``lodging``. Some of those are not places to sleep.

    Discover luxury                          <- a marketing phrase, not a property
    West Haven Italian American Club          <- a club
    Homestead Inn – Thomas Henkelmann        <- an art gallery
    Union Lodge No. 5 AF&AM Stamford CT       <- a Masonic lodge
    Union Hotel Bar / ... Hotel Supply Service<- businesses named "Hotel"

A user picking an overnight from this list is choosing where to sleep, so the
filter's job is to make sure **"bookable room"** is what survives. Getting it
wrong is not a cosmetic error: an unbookable suggestion costs the traveller a
wasted detour at 6pm.

Why this is code and not a model
--------------------------------
The obvious alternative is to ask the LLM "which of these are hotels?". That is
the exact failure this project exists to prevent — a small local model asked to
classify a list will confidently approve a Masonic lodge as a hotel, because the
name contains "Lodge". The signal here is *structural* (a junk subtype, a
missing name token), and structure is what code is for.

The rules
---------
Three gates, in order of how cheap and how certain they are:

1. **Subtype rejection** — an explicit deny-list. ``hotel bar`` and
   ``hotel supply service`` are OSM categories that merely *sound* like lodging.
2. **Name evidence** — must carry a lodging word in its name, or be a known
   chain. This is what removes clubs, galleries and lodges that are not for
   travellers.
3. **Bookability hints** — a phone number, or the source's editorial ♥, ranks a
   place *up*. Neither is required; they only order the list.

A place that fails is dropped **silently**, not reported as an error. The
alternative — "I found 12, filtered out 4 that are probably not hotels" — is
noise about data the user did not ask to audit.

Staleness is deliberately **not** a filter
------------------------------------------
Per the product decision: venues are **labelled** with their age, never hidden
because they are old. A hotel confirmed 14 months ago may well have closed, but
that is the traveller's call, not the code's. See :func:`age_phrase`.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gate 1 — subtypes that only sound like lodging
# ---------------------------------------------------------------------------

#: OSM categories that land in ``lodging`` but describe a business, not a bed.
#: Measured on the imported corpus: 6 x "hotel bar", 30 x "hotel supply service".
_NON_LODGING_SUBTYPES = frozenset({
    "hotel bar",
    "hotel supply service",
    "hostel bar",
    "motel supply service",
})

# ---------------------------------------------------------------------------
# Gate 2 — name evidence
# ---------------------------------------------------------------------------

#: Words that indicate a place offering rooms. Matched case-insensitively as a
#: whole word, so "Innisfree" does not pass on "inn".
_ROOM_WORDS = (
    "hotel", "inn", "lodge", "suites", "suite", "resort", "motel",
    "hostel", "bed and breakfast", "bed & breakfast", "bnb", "b&b",
    "guest house", "guesthouse", "boarding house", "innkeeper",
)

#: Chains a traveller can actually book. These pass even without a room word,
#: which covers the "Americas Best Value Inn" style names and any rebrands.
_CHAIN_WORDS = (
    "hilton", "marriott", "hyatt", "wyndham", "choice", "marriott",
    "radisson", "sheraton", "westin", "holiday inn", "best western",
    "super 8", "days inn", "motel 6", "quality inn", "economy lodge",
    "red roof", "days hotel", "travelodge", "knights inn", "rite aid",
    "residence inn", "courtyard", "fairfield", "springhill", "homewood",
    "aloft", "element", "four points", "embassy suites", "aloft",
    "extended stay", "ramada", "wingate", "clarion", "doubletree",
    "drury", "empire hotel", "four seasons", "omni", "sonesta", "essex",
    "country inn", "country inn and suites", "applewood", "archegos",
    "staybridge", "campton", "value place", "woodspring", "solar sphere",
    "great wolf", "vgbo", "hilton garden", "autograph", "alo",
    "microtel", "motel", "hotel",  # last-resort generic room words
)

#: A marketing phrase or a fragment, not a property name.
_MARKETING = re.compile(
    r"^(discover|experience|relax|escape|enjoy|welcome to)\b",
    re.IGNORECASE,
)

#: Names too short to identify a property ("Inn", "Hotel", "Lodge" alone).
_MIN_NAME = 5

#: Words that mean "this is not a bed" even if another word looks like one.
#: `Union Lodge No. 5 AF&AM` is a Masonic lodge; a lodge that is *not* a
#: accommodation is a false positive we can see coming from the name itself.
_NON_LODGING_NAME_HINTS = (
    " af&am",
    " lodge no.",
    " club",
    " hall ",
    " association",
    " fraternal",
    " museum",
    " gallery",
    " art ",
    " restaurant",
    "supply",
    " bar ",
    " civic",
)

_WORD_SPLIT = re.compile(r"[^a-z0-9]+")


def _tokens(name: str) -> set[str]:
    return {t for t in _WORD_SPLIT.split(name.lower()) if t}


def _singular_forms(word: str) -> set[str]:
    """The spellings of *word* that should count as a match.

    ⚠️ This exists because an earlier version compared whole tokens exactly and
    silently dropped **150 distinct property names** — including
    ``Candlewood Suites``, ``Choice Hotels``, ``Aloft Hotels``, ``Best Western
    Hotels & Resorts`` and ``Comfort Suites``. Those are among the most
    recognisable names in the corpus, so the filter was rejecting precisely the
    places a traveller is most likely to want.

    An earlier fix here was over-eager in the other direction: ``Casialodgeranch``
    and ``Colwen Hotels`` show that OSM names contain typos and concatenations,
    so a bare substring test would let non-lodging through. Matching per token,
    with the usual English plural endings, keeps both sides honest.
    """
    w = word.lower()
    forms = {w}
    if w.endswith("ies") and len(w) > 4:
        forms.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        forms.add(w[:-2])
        forms.add(w[:-1])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        forms.add(w[:-1])
    return forms


def _has_word(haystack: str, words: Iterable[str]) -> bool:
    """True when *haystack* contains any of *words* as a whole word.

    Word-boundary matching is what keeps ``Innisfree`` from passing on "inn" and
    ``Colwen`` from passing on "hotel" as a fragment. Plurals are handled by
    :func:`_singular_forms`.
    """
    tokens = _tokens(haystack)
    if not tokens:
        return False
    # Expand both sides once; the vocabularies here are tiny and this is called
    # per row across ~7.6k places.
    expanded = set(tokens)
    for token in tokens:
        expanded |= _singular_forms(token)
    for word in words:
        parts = [p for p in _WORD_SPLIT.split(word.lower()) if p]
        if not parts:
            continue
        if len(parts) == 1:
            if _singular_forms(parts[0]) & expanded:
                return True
        elif all(_singular_forms(p) & expanded for p in parts):
            return True
    return False


# ---------------------------------------------------------------------------
# The predicate
# ---------------------------------------------------------------------------

def is_offerable_lodging(place: Any) -> bool:
    """True when *place* could reasonably be booked as a room for the night.

    ``place`` is an :class:`~src.llm.exits.ExitPlace` or anything exposing the
    same ``name`` / ``subtype`` / ``category`` attributes, so this is usable
    against a test double without constructing a real dataclass.
    """
    category = str(getattr(place, "category", "") or "").lower()
    if category and category != "lodging":
        return False

    subtype = str(getattr(place, "subtype", "") or "").strip().lower()
    if subtype in _NON_LODGING_SUBTYPES:
        return False

    name = str(getattr(place, "name", "") or "").strip()
    if len(name) < _MIN_NAME:
        return False
    if _MARKETING.match(name):
        return False

    # A bare category word identifies nothing.  ``Hotel`` clears the length
    # check, but "Hotel" as a whole name tells the traveller no more than the
    # category already did, and offering it wastes one of five slots. Require a
    # second token — a brand, a place, or a qualifier — before offering.
    tokens = _tokens(name)
    if len(tokens) < 2:
        log.debug("lodging place dropped, name is a bare category word: %r", name)
        return False

    lowered = f" {name.lower()} "
    if any(hint in lowered for hint in _NON_LODGING_NAME_HINTS):
        return False

    if _has_word(name, _ROOM_WORDS) or _has_word(name, _CHAIN_WORDS):
        return True

    log.debug("lodging place dropped: %r", name)
    return False


def lodging_quality(place: Any) -> tuple[int, int, float, str]:
    """Sort key for offerable lodging — best first. Lower sorts first.

    Components, in priority order:

    1. ``rank`` — ``0`` at the ramp, ``1`` a recognisable chain, ``2`` other.
    2. ``bookable`` — a phone number or the source's editorial ♥ first. Not
       required; it only breaks ties between two places of equal standing.
    3. ``distance`` — the source's own figure. ``at_exit`` (distance unknown)
       sorts as 0.0 so "right at the ramp" beats "1.2 miles".
    4. ``name`` — the deterministic tiebreak. **This is load-bearing.** Without
       it, two properties at the same distance can swap between turns, so a
       selection token ("3") names a different hotel and the plan silently books
       the wrong one. Same failure class as the National Mall stop: a
       plausible-looking specific answer that is wrong.
       See ``notes/vacation_orchestrator_architecture.md`` §4.1a.
    """
    name = str(getattr(place, "name", "") or "")
    at_exit = bool(getattr(place, "at_exit", False))
    has_phone = bool(getattr(place, "has_phone", False))
    editorial = bool(getattr(place, "editorial", False))

    if at_exit:
        rank = 0
    elif _has_word(name, _CHAIN_WORDS):
        rank = 1
    else:
        rank = 2

    # `None` means "at the exit" per the source's convention, so it must not
    # compare against a float — normalise it to 0.0 rather than letting a
    # TypeError escape from sort.
    raw_distance = getattr(place, "distance_mi", None)
    try:
        distance = 0.0 if raw_distance is None else float(raw_distance)
    except (TypeError, ValueError):
        distance = 0.0

    bookable = 0 if (has_phone or editorial) else 1
    return (rank, bookable, distance, name.lower())


def offerable_lodging(
    places: Sequence[Any],
    *,
    limit: int = 5,
) -> list[Any]:
    """The subset of *places* worth showing, best first, capped at *limit*.

    Returned as the place objects themselves so the caller keeps ``url``,
    ``exit_ref`` and the staleness fields for free.
    """
    kept = [p for p in (places or ()) if is_offerable_lodging(p)]
    kept.sort(key=lodging_quality)
    if limit and limit > 0:
        return kept[:limit]
    return kept


# ---------------------------------------------------------------------------
# Staleness — labelled, never used to hide data
# ---------------------------------------------------------------------------

def age_days(place: Any, *, now: datetime | None = None) -> int | None:
    """Days since this place was last confirmed, or ``None`` if unknown.

    Unknown is genuinely ``None`` and not ``0``: a place with no stamp has not
    been confirmed *zero* days ago, and reporting it as fresh is the confident
    "no" that this project has already been bitten by once.
    """
    stamp = str(getattr(place, "imported_at", "") or "").strip()
    if not stamp:
        return None
    try:
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    return max(0, (reference - parsed).days)


def age_phrase(place: Any, *, now: datetime | None = None) -> str:
    """A short, honest provenance note — e.g. ``"confirmed 14 months ago"``.

    Shown beside a proposal so the traveller can judge it. Deliberately not a
    warning: the data is a year old at travel time and the user, not the code,
    decides whether that matters.
    """
    days = age_days(place, now=now)
    if days is None:
        return "date not recorded"
    if days == 0:
        return "confirmed today"
    if days < 14:
        return f"confirmed {days} day{'s' if days != 1 else ''} ago"
    if days < 60:
        weeks = round(days / 7)
        return f"confirmed {weeks} week{'s' if weeks != 1 else ''} ago"
    # Months, not a fractional "1.4 years".  Round to whole months so the
    # figure reads as a number the traveller would say out loud, and switch to
    # years only past 18 months, where months stop being useful.
    months = max(1, round(days / 30.44))
    if months < 18:
        return f"confirmed {months} month{'s' if months != 1 else ''} ago"
    years = round(months / 12)
    return f"confirmed {years} year{'s' if years != 1 else ''} ago"