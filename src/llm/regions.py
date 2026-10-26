"""Region names and codes — one table, two consumers.

Both halves of the system that need to understand "Ontario" vs "on" read it
from here:

* **Query parsing** (the road-trip skill): "drive to Savannah GA", "405
  Dundas St W, Whitby, ON" — recognising a region token in free text and
  stripping it from geocoder queries.
* **Preference scoping** (Phase 3): a preference record may carry
  ``regions`` — empty means everywhere, a tag means "only here". Matching a
  tag against the current context (an exit's state; the locale's home
  province/country for a near-home query) goes through
  :func:`regions_apply`, so both sides normalise through the same table.

Country-level entries (``canada``, ``united states``, ``usa``) sit beside
the state/province names because the locale config speaks countries
(``country: "CA"``) while exits speak subdivisions (``"Pennsylvania"``).
That shared ``ca`` code is exactly why :func:`regions_apply` requires
*spelled-out* agreement when both sides spelled their region out — a
``["California"]`` tag must not match a Canadian home context. The locale
side of that comparison is built by :func:`locale_home_regions`, which
carries both spellings of each configured region (the one place field
semantics resolve code↔name ambiguity).

``regions_expand`` itself is forward-only (name → code): ``"Ontario"`` gains
``on``, but a bare code does not gain a name — ambiguous ``ca`` cannot be
expanded honestly without knowing whether it meant California or Canada.

Deliberately dependency-free: ``trip_memory`` (which the road-trip skill
itself imports) needs the scoping helpers, so anything heavier here would
close an import cycle.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

#: Spelled-out region name → code. US states, Canadian provinces and
#: territories, plus country-level entries for the locale config.
#:
#: Moving here from ``road_trip_planner`` (2026-10-25): preference scoping
#: needed the exact table query parsing already had, and duplicating it would
#: guarantee the two disagreed about what "ON" means.
ABBREV_BY_NAME: dict[str, str] = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar",
    "california": "ca", "colorado": "co", "connecticut": "ct", "delaware": "de",
    "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne",
    "nevada": "nv", "new hampshire": "nh", "new jersey": "nj",
    "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "district of columbia": "dc", "alberta": "ab",
    "british columbia": "bc", "manitoba": "mb",
    "new brunswick": "nb", "newfoundland and labrador": "nl",
    "nova scotia": "ns", "northwest territories": "nt",
    "nunavut": "nu", "ontario": "on", "prince edward island": "pe",
    "quebec": "qc", "saskatchewan": "sk", "yukon": "yt",
    # Countries, for locale-config contexts ("country: CA") and tags written
    # at country granularity ("only in Canada").
    "canada": "ca",
    "united states": "us", "united states of america": "us", "usa": "us",
}

#: Tokens that are two letters and therefore *look* like a state code, but are
#: street/place suffixes.  Stripping these would turn "123 Main St" into
#: "123 Main" — a different address, silently.
NOT_A_REGION_ABBREV: frozenset[str] = frozenset({
    "st", "rd", "ave", "av", "blvd", "dr", "ln", "ct", "pl", "sq", "way",
    "hwy", "pkwy", "cir", "ter", "trl", "pk", "expy", "fwy", "n", "s",
    "e", "w", "ne", "nw", "se", "sw",
})

#: Every code the table can produce. Derived rather than hand-listed so a
#: future table entry cannot leave its code behind — this is the set the
#: original query parser matched bare tokens against (``_STATE_ABBREV`` in
#: the road-trip skill, moved here with it).
STATE_ABBREV: frozenset[str] = frozenset(ABBREV_BY_NAME.values())

#: Country code → spelled-out name, for locale configs that speak ISO codes
#: (``country: "CA"``). Only the two countries this table carries.
COUNTRY_BY_CODE: dict[str, str] = {
    "ca": "canada",
    "us": "united states",
}

#: Spelled-out province/territory names — used to reverse-map a province
#: CODE to its name so a locale like ``province: "ON"`` can produce
#: ``"ontario"`` as well as ``"on"``. Without both spellings the spelled-out
#: guard below could never engage for a code-only locale, and a
#: ``["California"]`` tag would match Canada on the shared ``ca``.
PROVINCE_NAMES: frozenset[str] = frozenset({
    "alberta", "british columbia", "manitoba", "new brunswick",
    "newfoundland and labrador", "nova scotia", "northwest territories",
    "nunavut", "ontario", "prince edward island", "quebec", "saskatchewan",
    "yukon",
})

_NAME_BY_PROVINCE_CODE: dict[str, str] = {
    ABBREV_BY_NAME[name]: name for name in PROVINCE_NAMES
}


def locale_home_regions(
    province: str | None = None, country: str | None = None,
) -> list[str]:
    """The locale's home context as BOTH spellings of each region.

    Codes and names both go in on purpose: an ``"ON"`` locale must match an
    ``["Ontario"]`` tag (needs ``ontario`` present to satisfy the
    spelled-agreement guard) *and* an ``["on"]`` tag (needs ``on`` present
    for the code fallback). This is the one place code↔name ambiguity is
    resolved from FIELD semantics — the province field is a province, the
    country field is a country — which is exactly what a bare
    ``regions_expand`` cannot do for the shared ``ca``.
    """
    out: list[str] = []
    prov = str(province or "").strip().casefold()
    if prov:
        out.append(prov)
        if prov in _NAME_BY_PROVINCE_CODE:
            out.append(_NAME_BY_PROVINCE_CODE[prov])  # code → "ontario"
        else:
            out.extend(abbrevs_for(prov))  # full name → + its code
    country_token = str(country or "").strip().casefold()
    if country_token:
        out.append(country_token)
        if country_token in COUNTRY_BY_CODE:
            out.append(COUNTRY_BY_CODE[country_token])  # "ca" → "canada"
        else:
            out.extend(abbrevs_for(country_token))  # "canada" → + "ca"
    return out


def abbrevs_for(region: str) -> set[str]:
    """Abbreviations for a spelled-out region name, plus the name itself.

    Expects already-lowercased input (both original callers lowercased
    first); the output is likewise lowercase — comparisons anywhere else
    should go through :func:`regions_expand` rather than hand-lowercasing.
    """
    found = {region} if region else set()
    # Multi-word names are stored under their full spelling, and the original
    # code also tried the first word ("new" for "new jersey") — kept for
    # behavioural parity with the query-parsing path it came from.
    for candidate in (region, region.split()[0] if region else ""):
        if candidate in ABBREV_BY_NAME:
            found.add(ABBREV_BY_NAME[candidate])
    return found


def region_tokens(text: str) -> set[str]:
    """Region names/abbreviations present in *text*, lowercased.

    Moved verbatim from the road-trip skill (where a test pins its exact
    output): two-letter codes pass unless in :data:`NOT_A_REGION_ABBREV`,
    and spelled-out names contribute both spellings.
    """
    tokens = set(re.findall(r"[a-z]+", (text or "").lower()))
    regions = {t for t in tokens if t in STATE_ABBREV}
    # Two-letter region codes are useful outside the US too, but street
    # suffixes and compass directions must not be mistaken for region codes.
    regions |= {
        t for t in tokens
        if len(t) == 2 and t not in NOT_A_REGION_ABBREV
    }
    normalized = (text or "").lower()
    for name, abbreviation in ABBREV_BY_NAME.items():
        if re.search(rf"\b{re.escape(name)}\b", normalized):
            regions.update((name, abbreviation))
    return regions


def regions_expand(values: str | Iterable[str] | None) -> set[str]:
    """Normalise region tags/codes to a comparable lowercase set.

    ``"Pennsylvania"`` → ``{"pennsylvania", "pa"}``, ``"ON"`` → ``{"on",
    "ontario"}``, ``"CA"`` → ``{"ca", "canada"}`` (country entry, not
    California — the full spelling disambiguates on the other side: a
    California *tag* expands to include ``california`` while the Canadian
    locale context expands to include ``canada``, and only the code is
    shared).

    Single tokens are expected — a tag is one region, not a sentence.
    """
    if values is None:
        return set()
    if isinstance(values, str):
        values = [values]
    out: set[str] = set()
    for value in values:
        token = str(value or "").strip().casefold()
        if not token:
            continue
        out.add(token)
        out |= abbrevs_for(token)
    return out


def _spelled(tokens: set[str]) -> set[str]:
    """The spelled-out region names in *tokens* (codes are two letters)."""
    return {t for t in tokens if len(t) > 2}


def regions_apply(tags: str | Iterable[str] | None, context: str | Iterable[str] | None) -> bool:
    """Does a preference tagged *tags* apply in *context*?

    The scoping rule, in full:

    * **no tags** → applies everywhere. Untagged is the default so every
      record written before regions existed keeps working unchanged.
    * **empty context** → applies. When we do not know where we are (a
      general query with no location, an exit with no state), dropping the
      preference would be a silent behaviour change for the worse — a
      preference is only ignored when we positively know it is scoped
      elsewhere.
    * **both sides spelled their region out** → they must share a spelling.
      This is the ``ca`` guard: ``["California"]`` vs a Canadian locale
      (``country: "CA"`` + ``province: "ON"``) expands to overlapping CODES
      but disjoint NAMES, and a code collision is not a location match.
    * **otherwise** → any shared token matches (a code-only tag like
      ``["pa"]`` still matches a ``Pennsylvania`` exit, and ``["Ontario"]``
      still matches an ``"ON"`` context, because the expansion carries the
      full spelling on the other side).

    Tags are a union: ``["Ontario", "Florida"]`` applies in either.
    """
    tag_set = regions_expand(tags)
    if not tag_set:
        return True
    ctx_set = regions_expand(context)
    if not ctx_set:
        return True
    tag_names, ctx_names = _spelled(tag_set), _spelled(ctx_set)
    if tag_names and ctx_names:
        return bool(tag_names & ctx_set)
    return bool(tag_set & ctx_set)
