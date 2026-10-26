"""Rank real places from the exit corpus, one category per LLM call.

Why one call per category
-------------------------
A single prompt asking for hotels *and* attractions *and* restaurants returns
a worse answer than three narrow ones, and the failure is quiet: the model
blends the categories, invents a plausible name to fill a slot, and the
invented name is indistinguishable from a real one in the output. Measured on
this machine (2026-10-04), one combined call asking for the full day structure
timed out three times at 60s; a bounded single-category call answered in 10s.

So each call is deliberately narrow:

* **one category** per call (``lodging``, ``attraction``, ``food``),
* **a candidate list the code already knows is real**, so the model's job is
  to *order and explain*, never to *name*,
* **a hard cap on output**, so it cannot run until the request times out.

The last point is the important one. Every name in the result came from
:mod:`src.llm.exits`, so a hallucinated venue is not merely unlikely — it is
structurally impossible: a returned name that is not in ``candidates`` is
dropped, not rendered.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

#: Corpus category -> the label shown while this category is being ranked.
CATEGORY_LABELS = {
    "lodging": "Ranking hotels",
    "attraction": "Ranking attractions",
    "food": "Ranking restaurants",
    # Plan D1 (step 6): rest areas are a first-class planner category;
    # gas/park appear only in on-request views.
    "restArea": "Ranking rest areas",
    "gas": "Ranking fuel stops",
    "park": "Ranking parks",
}

#: Never send more than this to the model. A long list invites a long answer,
#: and a long answer is what times out.
MAX_CANDIDATES = 12

#: Attraction subtypes that are for children, dropped before the model sees
#: them.
#:
#: ⚠️ **This filter exists because the model will not do it.** Measured
#: 2026-10-04: given the 15 exit-129 attractions with "the user is not with
#: children", mistral returned **all 15**, with the three playgrounds ranked
#: #8, #9 and #10 — each carrying a sentence about why the user would not want
#: it ("since the user is not with children, this might not be their first
#: choice"). It *explains* irrelevance instead of omitting, so a prompt
#: instruction to exclude does nothing except add 15 rows of noise to read.
#:
#: The taxonomy is small on purpose: the I-95 corpus has just **20 distinct
#: attraction subtypes**, so this is an exhaustive list, not a heuristic. If a
#: new subtype appears it is kept by default and ranked like anything else —
#: an unknown venue is not assumed to be a playground.
CHILD_ATTRACTION_SUBTYPES = frozenset({
    "playground",
    "amusement park",
    "water park",
    "theme park",
    "theme_park",
    "zoo",
})

#: Substrings that mark a venue as child-oriented even when its subtype is
#: something else. Observed in real corpus names: "(J. Hood Wright Park
#: Playground) Children's Play Area" carries subtype ``playground``, but
#: "Children's Museum" would not be caught by subtype alone.
_CHILD_NAME_HINTS = (
    "playground", "play area", "children's", "childrens", "kids ",
    "theme park", "amusement",
)

#: Ranked output is capped in code, never by asking the model to be brief.
#: See :func:`apply_ranking`.
MAX_PICKS = 5

# ---------------------------------------------------------------------------
# Cuisine matching — a code-owned lexicon over venue names and brands
# ---------------------------------------------------------------------------
#
# ⚠️ The corpus's ``subtype`` column is EMPTY for every food row (measured
# 2026-10-25: 116,013 rows, one distinct value), so the original Phase-3 plan
# of "filter by corpus subtype, only if subtypes are rich" has no substrate.
# Cuisine therefore matches against what the corpus *does* have: the venue's
# ``name`` and ``brand``. The lexicon is deliberately small and code-owned —
# an LLM is never asked "is this place italian?", because "a wrong filter
# removes a real restaurant the traveller might want" is the failure mode
# prose filters already document.
#
# User cuisines outside the lexicon are not rejected: :func:`cuisine_tokens`
# falls back to the normalised word itself, so "ethiopian" matches any venue
# whose name contains it, and everything the lexicon does not know stays
# visible to the prompt tier as guidance (the standing two-tier rule).

CUISINE_TOKENS: dict[str, tuple[str, ...]] = {
    "seafood": ("seafood", "fish", "lobster", "shrimp", "crab", "oyster",
                "clam", "salmon", "tuna"),
    "italian": ("italian", "trattoria", "ristorante", "osteria"),
    "pizza": ("pizza", "pizzeria"),
    "mexican": ("mexican", "taqueria", "taco", "tacos", "cantina", "burrito"),
    "chinese": ("chinese", "szechuan", "sichuan", "cantonese", "dim sum", "wok"),
    "japanese": ("japanese", "sushi", "ramen", "izakaya", "teriyaki", "bento"),
    "thai": ("thai",),
    "indian": ("indian", "curry", "tandoori", "biryani"),
    "greek": ("greek", "gyro", "souvlaki"),
    "korean": ("korean",),
    "vietnamese": ("vietnamese", "pho"),
    "bbq": ("bbq", "barbecue", "smokehouse", "smoked"),
    "burger": ("burger", "burgers"),
    "chicken": ("chicken", "wing", "wings"),
    "steak": ("steak", "steakhouse"),
    "breakfast": ("breakfast", "pancake", "waffle", "diner"),
    "coffee": ("coffee", "espresso", "cafe", "latte"),
    "dessert": ("ice cream", "frozen yogurt", "donut", "doughnut", "bakery",
                "cupcake"),
    "sandwich": ("sandwich", "sandwiches", "sub", "subs", "deli"),
}


def cuisine_tokens(cuisine: str) -> tuple[str, ...]:
    """Matching tokens for one traveller-worded cuisine.

    Lexicon key first (``fish`` → the seafood token set via the synonym
    pass), then any key the word *is a token of*, and failing both just the
    word itself — an unknown cuisine degrades to a name match rather than
    silently matching nothing.
    """
    key = normalise_name(cuisine)
    if not key:
        return ()
    if key in CUISINE_TOKENS:
        return CUISINE_TOKENS[key]
    for tokens in CUISINE_TOKENS.values():
        if key in tokens:
            return tokens
    return (key,)


def _token_in_haystack(token: str, haystack: str) -> bool:
    """Substring for real words; whole-word (±plural) for short ones.

    Short tokens are the traps in both directions: ``pho`` mid-word inside
    ``photo``, and ``sub`` as a PREFIX of ``suburban`` — a bare start-boundary
    would fix the first and still commit the second. ``\b{token}s?\b`` is the
    shape that gets both right: ``subs`` and ``pho 88`` match, ``suburban``
    and ``photo`` do not. Four-character tokens and up go substring (``wing``
    must reach ``wings``, ``taco`` must reach ``tacos``, and those plurals are
    where a word-boundary would over-tighten).
    """
    if len(token) >= 4:
        return token in haystack
    return re.search(r"\b" + re.escape(token) + r"s?\b", haystack) is not None


def cuisine_matches(name: str, brand: str, cuisines: set[str] | None) -> bool:
    """Do *cuisines* describe the venue ``name``/``brand``?

    Both fields are normalised and searched together — the corpus often puts
    the style in ``brand`` ("Taco Bell") where the name is generic.
    """
    if not cuisines:
        return False
    haystack = f"{normalise_name(name)} {normalise_name(brand)}".strip()
    if not haystack:
        return False
    for cuisine in cuisines:
        if any(
            _token_in_haystack(token, haystack)
            for token in cuisine_tokens(cuisine)
        ):
            return True
    return False


def _cuisine_reverse() -> dict[str, str]:
    """``term → canonical cuisine key`` for exact-word routing (built per
    call — the table is tiny and call sites are rare; no cache to invalidate
    when the lexicon is edited)."""
    index: dict[str, str] = {}
    for key, tokens in CUISINE_TOKENS.items():
        index.setdefault(key, key)
        for token in tokens:
            index.setdefault(token, key)
    return index


def cuisine_for_term(term: str) -> str | None:
    """The canonical cuisine a bare word *is*, or ``None``.

    Exact-word only: "seafood" is a cuisine, "Joe's Seafood" is a venue —
    a substring match here would route a real restaurant's name into the
    cuisine store and quietly stop it being graduable as the place it is.
    "dim sum" resolves (it is a lexicon token); "joe's seafood" does not.
    """
    key = normalise_name(term)
    if not key:
        return None
    return _cuisine_reverse().get(key)


def is_child_oriented(place: Any) -> bool:
    """True when *place* is a venue aimed at children.

    Checks the subtype first, then the name, because the corpus is
    inconsistent: "Children's Play Area" is filed under ``playground`` while
    a similarly childish venue could be filed under anything.

    ⚠️ Deliberately conservative. This drops rows from a list the user may
    legitimately want — someone travelling *with* grandchildren would lose
    them. That trade is the user's explicit call (2026-10-04): the honest
    version of the playground question depends on who is travelling, which the
    planner does not know, so it removes the obvious cases and lets the
    traveller ask for the rest back.
    """
    subtype = str(getattr(place, "subtype", "") or "").strip().lower()
    if subtype in CHILD_ATTRACTION_SUBTYPES:
        return True
    name = str(getattr(place, "name", "") or "").strip().lower()
    return any(hint in name for hint in _CHILD_NAME_HINTS)


def apply_static_filter(places: list[Any]) -> list[Any]:
    """Drop venues we can rule out without asking anyone.

    Applies to attractions only. Lodging and food are not filtered: there is
    no "childish hotel", and removing a restaurant because its subtype is
    ``burger`` would be the code taste-making on the user's behalf, which is
    the opposite of the point.
    """
    return [p for p in places if not is_child_oriented(p)]


def apply_exclusions(
    places: list[Any],
    exclude: set[str] | None,
    *,
    exact_exclude: set[str] | None = None,
) -> list[Any]:
    """Drop places the traveller has rejected, by name.

    ⚠️ **This is the read side of a rejection, and it was missing.** The
    ``dislikes`` list and the durable preferences page were both faithfully
    written by ``remove_stop`` and then never consulted — so a traveller who
    rejected Cici's was offered Cici's again on the next pass. Storage without
    behaviour is worse than no storage, because it looks like it works.

    Deliberately a **filter, not a prompt hint**. Asking the model to "avoid
    Cici's" is not enforcement; the name simply must not be in the list it is
    asked to rank, so there is nothing for it to pick.

    Two match modes, because a rejection has two scopes and conflating them is
    a trap that fires silently and permanently:

    ``exclude``
        **Substring**, deliberately — a brand rejection ("no Knights Inn") has
        to take every branch ("Knights Inn", "Knights Inn Suites") in one go,
        and a brand is not a single venue. The alternative is the traveller
        saying the same thing again for each location of a chain they have
        excluded everywhere.

    ``exact_exclude``
        **Whole-name only** — for a rejection aimed at *one* venue ("the
        McDonald's at exit 42 was filthy"). Substring matching would quietly
        blacklist every McDonald's on every future trip, which is a different
        and much larger claim than the one the traveller made.

    Both use :func:`normalise_name` — casefold, collapsed whitespace, no
    leading article — because the record was written from what the traveller
    *typed* ("cici") and the corpus spells it its own way. No fuzzy matching:
    "close enough" is how one real venue becomes a different real venue.
    """
    if not exclude and not exact_exclude:
        return list(places)
    needles = [n for n in (normalise_name(x) for x in exclude or ()) if n]
    exacts = {n for n in (normalise_name(x) for x in exact_exclude or ()) if n}
    if not needles and not exacts:
        return list(places)
    return [
        p for p in places
        if not _name_is_excluded(
            normalise_name(getattr(p, "name", "")), needles, exacts
        )
    ]


def _name_is_excluded(key: str, needles: list[str], exacts: set[str]) -> bool:
    """One place name against both match modes. An empty key never excludes."""
    if not key:
        return False
    return key in exacts or any(n in key for n in needles)


def preference_bonus_s(
    place: Any,
    preferred: set[str] | None,
    *,
    exact_preferred: set[str] | None = None,
    full_bonus_s: float = 600.0,
    cuisine_preferred: set[str] | None = None,
) -> float:
    """How many seconds a preferred venue is worth off its detour cost.

    A *nudge*, never a mandate: the bonus is bounded, so a liked chain at the
    next exit only wins when the detour difference is small. An unbounded
    preference would drag the traveller twenty minutes off route for a
    franchise they merely like, which is worse than ignoring the preference.

    ``preferred`` matches by substring (a chain is every branch); the
    optional ``exact_preferred`` matches whole names for single venues; and
    ``cuisine_preferred`` matches the venue's name/brand against the cuisine
    lexicon — "we like thai" nudges every thai place the same bounded amount
    and filters none of them.
    """
    return preference_bonus_for_name(
        str(getattr(place, "name", "") or ""),
        preferred,
        exact_preferred=exact_preferred,
        full_bonus_s=full_bonus_s,
        cuisine_preferred=cuisine_preferred,
        brand=str(getattr(place, "brand", "") or ""),
    )


def preference_bonus_for_name(
    name: Any,
    preferred: set[str] | None,
    *,
    exact_preferred: set[str] | None = None,
    full_bonus_s: float = 600.0,
    cuisine_preferred: set[str] | None = None,
    brand: str = "",
) -> float:
    """Name/brand-only twin of :func:`preference_bonus_s`, for dict-shaped
    options and callers that hold no place object."""
    if cuisine_preferred and cuisine_matches(name, brand, cuisine_preferred):
        return float(full_bonus_s)
    key = normalise_name(name)
    if not key or not (preferred or exact_preferred):
        return 0.0
    if key in {n for n in (normalise_name(x) for x in exact_preferred or ()) if n}:
        return float(full_bonus_s)
    needles = [n for n in (normalise_name(x) for x in preferred or ()) if n]
    return float(full_bonus_s) if any(n in key for n in needles) else 0.0


_DINNER_SNACK_ONLY = re.compile(
    r"\b(ice cream|frozen yogurt|juice|smoothie|dessert|candy|baskin\s+robbins)\b",
    re.I,
)


def apply_meal_context_filter(places: list[Any], meal: str | None) -> list[Any]:
    """Keep explicitly snack-oriented food venues out of dinner options."""
    if str(meal or "").strip().casefold() != "dinner":
        return list(places)
    return [
        place for place in places
        if not _DINNER_SNACK_ONLY.search(
            " ".join((
                str(getattr(place, "name", "") or ""),
                str(getattr(place, "subtype", "") or ""),
            ))
        )
    ]


def candidates_for(
    exit_, category: str, *, limit: int = MAX_CANDIDATES,
    static_filter: bool = True, exclude: set[str] | None = None,
    context_exclude: set[str] | None = None, meal: str | None = None,
    exact_exclude: set[str] | None = None,
    cuisine_exclude: set[str] | None = None,
) -> list[Any]:
    """The real places of one category at one exit, nearest first.

    ⚠️ The static filter runs **here**, before the prompt is built, not on the
    model's answer. Measured 2026-10-04: asked to rank while "not with
    children", mistral returned every playground anyway, ranked low and
    annotated with why the user would not want them. Filtering the *output*
    would have worked; filtering the *input* is cheaper, keeps the prompt
    readable, and means the model spends its attention on venues the user
    could actually choose.

    ``exclude`` carries the traveller's recorded rejections and runs alongside
    that filter, for the same reason and with more force — see
    :func:`apply_exclusions`. ``exact_exclude`` is the whole-name variant for
    venue-scoped rejections.

    ``cuisine_exclude`` drops venues whose ``name``/``brand`` match a stated
    cuisine aversion (``{"seafood"}`` removes every lobster shack) — food
    category only, because a cuisine class has no business filtering hotels,
    and because the match runs on name/brand, the empty corpus ``subtype``
    column notwithstanding (see :data:`CUISINE_TOKENS`).
    ``cuisine_preferred`` is NOT a filter and is therefore not accepted here:
    a preference buys a ranking bonus at the scorer, never a shorter list.

    ⚠️ **The cap is applied last**, after both filters. Filtering after the cap
    would mean telling us a good option is bad *shrinks* the list rather than
    promoting the next-nearest one — the traveller would get fewer choices as
    a direct consequence of rejecting something.

    ``static_filter=False`` is the escape hatch for a traveller who *does* want
    child-oriented venues, and the reason the flag exists rather than being
    hardcoded.
    """
    try:
        places = exit_.places_in(category)
    except Exception:  # noqa: BLE001 — a store shape we don't recognise
        return []
    usable = [p for p in places if str(getattr(p, "name", "") or "").strip()]
    if static_filter and category == "attraction":
        usable = apply_static_filter(usable)
    if category == "food":
        usable = apply_meal_context_filter(usable, meal)
        if cuisine_exclude:
            usable = [
                p for p in usable
                if not cuisine_matches(
                    str(getattr(p, "name", "") or ""),
                    str(getattr(p, "brand", "") or ""),
                    cuisine_exclude,
                )
            ]
    usable = apply_exclusions(usable, exclude, exact_exclude=exact_exclude)
    usable = apply_exclusions(usable, context_exclude)
    # Nearest first (established UX), then plan §7: the precomputed
    # reachability score breaks distance ties — same-distance candidates,
    # the cheaper drive wins. Unscored sorts last within a tie.
    usable.sort(
        key=lambda p: (
            p.distance_mi is None,
            p.distance_mi or 0.0,
            -(getattr(p, "reachability_s", None) or 0),
        )
    )
    return usable[:limit]


def _describe(place: Any) -> str:
    bits = [str(getattr(place, "name", "")).strip()]
    subtype = str(getattr(place, "subtype", "") or "").strip()
    if subtype:
        bits.append(f"({subtype})")
    distance = getattr(place, "distance_mi", None)
    if isinstance(distance, (int, float)):
        bits.append(f"{distance:.1f} mi")
    return " ".join(bits)


def build_ranking_prompt(
    exit_,
    category: str,
    places: list[Any],
    *,
    context: str = "",
    preferences: list[str] | None = None,
) -> str:
    """A prompt that can only reorder ``places``.

    The instruction is explicit that unknown names must be omitted rather than
    invented, because "rank these" is otherwise read as "list some".

    ``preferences`` are durable, cross-trip likes/dislikes. They are passed as
    *guidance* only — anything the traveller actually rejected has already
    been removed from ``places`` by :func:`apply_exclusions`, so the model has
    nothing to honour and cannot re-add it. A line with no matching name ("no
    fish") can only be weighed here, which is the honest place for it.
    """
    label = CATEGORY_LABELS.get(category, "Ranking places")
    listing = "\n".join(f"  - {_describe(p)}" for p in places)
    prefs = ""
    if preferences:
        listed = "\n".join(f"  - {line}" for line in preferences)
        prefs = (
            "\nThings the traveller has said they prefer or avoid "
            "(general preferences — weigh them, but the list below is already "
            f"correct):\n{listed}\n"
        )
    return f"""{label} near {exit_.label()}, {exit_.state}.

{context}{prefs}
Here are the only places available. Choose and order the best ones.

{listing}

Rules:
- Use ONLY names from the list above. If something is not listed, leave it out.
  Never suggest a place from memory — a wrong name is worse than a short list.
- Return at most 5, best first.
- One short reason each, in the traveller's terms (why they'd want it).

Return JSON only:
{{"picks": [{{"name": "exact name from the list", "reason": "why"}}]}}
"""


def normalise_name(name: Any) -> str:
    """A comparison key for a venue name, tolerant of the model's spelling.

    ⚠️ **Without this, the guard threw away the best answer it ever got.**
    Measured 2026-10-04: given the real I-95 exit-129 list, mistral ranked
    "**The** Cloisters Museum and Garden" first. The corpus stores it as
    "Cloisters Museum and Garden". Exact-match comparison classified that as an
    invented venue and silently dropped the model's **top pick**, leaving a
    worse list that still looked plausible — a failure with no visible symptom.

    Three normalisations, each earning its place against observed output:

    * **casefold** — trivially needed.
    * **collapse whitespace** — models re-wrap long names when they echo them
      back inside prose rather than JSON.
    * **drop a leading article** ("the", "a", "an") — observed on a real name,
      and the article is the most likely decoration, because English speakers
      add it automatically.

    What this deliberately does **not** do: fuzzy-match, stem, or allow
    substring hits. The guard's whole value is that a name is either a real
    candidate or it is dropped, and "close enough" is how a real venue becomes
    a different real venue. A near-miss that survives the article rule is still
    dropped, which is the correct failure — the code falls back to its own
    ordering rather than rendering something unverified.
    """
    text = " ".join(str(name or "").split()).casefold().strip()
    for article in ("the ", "a ", "an "):
        if text.startswith(article):
            text = text[len(article):]
            break
    return text.strip()


def apply_ranking(
    picks: list[dict[str, Any]],
    places: list[Any],
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Keep only picks that name a real candidate, in the model's order.

    The membership check is the whole point of this module: it is the boundary
    between "the model chose" and "the model invented".
    """
    by_name: dict[str, Any] = {}
    for place in places:
        key = normalise_name(getattr(place, "name", ""))
        if key and key not in by_name:
            by_name[key] = place

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pick in picks or []:
        if not isinstance(pick, dict):
            continue
        name = str(pick.get("name") or "").strip()
        key = normalise_name(name)
        place = by_name.get(key)
        if place is None or key in seen:
            continue
        seen.add(key)
        # ⚠️ The rendered name is the **corpus** spelling, never the model's.
        # The model may write "The Cloisters Museum and Garden" for an entry
        # stored as "Cloisters Museum and Garden"; resolving back to the
        # candidate means a near-miss still displays the name we can actually
        # vouch for, and the model's embellishment never reaches the user.
        entry = place.to_dict() if hasattr(place, "to_dict") else {"name": name}
        entry["category"] = category_of(place)
        reason = str(pick.get("reason") or "").strip()
        if reason:
            entry["reason"] = reason
        out.append(entry)
        if len(out) >= limit:
            break
    return out


def category_of(place: Any) -> str:
    return str(getattr(place, "category", "") or "other")
