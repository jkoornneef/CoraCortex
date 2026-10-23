"""Parse a pit-stop-app.com exit page into :class:`Exit` records.

Separated from the fetcher (:mod:`src.llm.exit_enrichment`) so parsing can be
tested against saved HTML with no network at all — the only way to know a
markup change broke something before a long crawl discovers it.

What is parsed, and how
------------------------
Each page has a ``<p class="lead">`` summary, a ``<h1>``, four category
sections, and one table of places per section::

    <p class="lead">Harlem River Drive To FDR Drive;Manhattan · Milepost 2 ·
      <span class="badge">Open 24h</span> · 73 places at this exit.</p>
    <h2>Gas · 16</h2>
    <table>
      <tr><th>Place</th><th>Off the ramp</th><th></th></tr>
      <tr><td>Exxon</td>
          <td class="muted">0.3 mi · gas station</td>
          <td><a href="tel:+12125430010">call</a></td></tr>

**The "worth the stop" heart lives in the table cell**, appended to the name
as a trailing ``♥``.  That is the authoritative signal and is what this module
uses.  The page also repeats the same places in a prose line ("Worth the stop
♥: A · B · C"), and the two agree exactly, but prose is a secondary convenience
and the heart is read straight off the row.

The page also carries an ``application/ld+json`` ``ItemList``.  **It is
truncated** — exit 2 on I-95 New York declares ``"numberOfItems": 73`` but
lists only 50 — so the tables, not the JSON-LD, are the source of truth.  The
JSON-LD is the one thing here that must never be trusted to be complete.

Two encoding hazards, both observed on live pages:

* the middle dot that separates distance from subtype arrives inconsistently
  (U+00B7, or mojibake), so the split tolerates several spellings;
* the page declares UTF-8 but the console this was developed against does not,
  so nothing in this module prints.

⚠️ Licensing: the underlying data is OpenStreetMap (ODbL).  Attribution is
required and a derived database carries share-alike obligations.
"""

from __future__ import annotations

import html as htmllib
import re
from typing import Iterable

from src.llm.exits import (
    Exit,
    ExitPlace,
    normalise_category,
    normalise_exit_number,
    normalise_highway,
)


class ParseError(ValueError):
    """A page could not be turned into an exit.

    Subclasses ``ValueError`` so one malformed page cannot abort a long
    import: the caller catches it, records the failure against the corridor,
    and carries on.
    """


# ---------------------------------------------------------------------------
# Patterns and helpers
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_HEART_RE = re.compile("[♥♡\u2665\u2661]")

# Separators the source uses between "0.3 mi" and "gas station".  The middle
# dot is the intended one; the others are what it degrades to in transit.
_SEPARATORS = ("\u00b7", "\u2022", "\ufffd", "|")

_TABLE_RE = re.compile(r"<table[^>]*>(.*?)</table>", re.S | re.I)
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_HEADING_RE = re.compile(r"<h([23])[^>]*>(.*?)</h\1>", re.S | re.I)
_LEAD_RE = re.compile(
    r"""<p[^>]*class=["'][^"']*\blead\b[^"']*["'][^>]*>(.*?)</p>""",
    re.S | re.I,
)
_TEL_RE = re.compile(r'href="tel:([^"]+)"', re.I)
_MILEPOST_RE = re.compile(r"\bMilepost\s+([0-9]+(?:\.[0-9]+)?)\b", re.I)
_COUNT_RE = re.compile(r"\s*[\u00b7\u2022\ufffd|]\s*[0-9]+\s*$")
_DISTANCE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*(?:mi\b|miles?\b)", re.I)
#: The exit-number suffix of a guide slug.
#:
#: Real shapes, measured across all 19,559 exit URLs in the sitemap:
#: ``13``, ``27a``, ``1b-c``, ``205ab``, ``143a-b``.  Letters follow the digits
#: **either** hyphenated (``143a-b``) or run straight on (``205ab``, ``82abc``).
#:
#: ⚠️ The un-hyphenated form was missed originally — the pattern required a
#: separator, so ``-exit-205ab`` matched nothing and the importer's "the page
#: shape has probably changed" guard halted an otherwise healthy run at 146 of
#: 883.  Four URLs are affected, but a guard that fires on valid data trains
#: you to ignore it, which is the real cost.
_SLUG_EXIT_RE = re.compile(
    r"-exit-([0-9]+(?:[a-z]+)?(?:-[a-z0-9]+)*)$", re.I
)

#: Headings that are not categories ("Nearby exits", "About") must not be
#: treated as one, or every row after them files as "other".
_CATEGORY_STOPWORDS = ("nearby", "about", "related", "see also", "advert")


def _text(fragment: str) -> str:
    """Strip tags, unescape entities, and collapse whitespace.

    Order matters: tags first, so an entity inside an attribute cannot
    introduce a spurious ``<`` or ``&`` into the extracted text.
    """
    return _WS_RE.sub(" ", htmllib.unescape(_TAG_RE.sub(" ", fragment or ""))).strip()


def _split_on_separator(text: str) -> tuple[str, str]:
    """Split on the first separator, whichever spelling it arrived as."""
    for sep in _SEPARATORS:
        if sep in text:
            left, _, right = text.partition(sep)
            return left.strip(), right.strip()
    return text, ""


def _heading_category(label: str) -> str:
    """Turn ``"Gas · 16"`` into ``"gas"``.

    The trailing count is stripped here rather than inside
    :func:`src.llm.exits.normalise_category`, so that function stays a pure
    heading-to-key mapping carrying no knowledge of presentation.
    """
    text = _COUNT_RE.sub("", _text(label)).strip()
    if any(word in text.casefold() for word in _CATEGORY_STOPWORDS):
        return ""
    return normalise_category(text)


# ---------------------------------------------------------------------------
# Editorial ("worth the stop") detection
# ---------------------------------------------------------------------------

def editorial_names(page_html: str) -> set[str]:
    """Names the page flags as worth the stop, case-folded.

    Read from the prose line — "Worth the stop ♥: A · B · C" — and used as a
    **fallback only**.  The primary signal is the heart inside the table cell,
    which is unambiguous and survives a reworded summary.  Prose is kept
    because it costs nothing and covers the case where a heart is rendered in
    CSS rather than in the text.
    """
    found: set[str] = set()
    for m in re.finditer(
        r"Worth\s+the\s+stop[^:]*:\s*(.+?)(?:</p>|</div>|</section>|<)",
        page_html, re.S | re.I,
    ):
        for name in _split_names(m.group(1)):
            found.add(name.casefold())
    return found


def _split_names(fragment: str) -> Iterable[str]:
    """Split an ``A · B · C`` list of names, stripped of hearts."""
    text = _text(fragment)
    for sep in _SEPARATORS[:3]:
        if sep in text:
            text = text.replace(sep, "\n")
            break
    for part in text.split("\n"):
        name = _HEART_RE.sub("", part).strip(" ,;")
        if name:
            yield name


# ---------------------------------------------------------------------------
# The parse
# ---------------------------------------------------------------------------

def parse_exit_page(
    page_html: str,
    *,
    highway: str,
    state: str,
    url: str = "",
    max_places: int = 120,
) -> Exit:
    """Turn one exit page into an :class:`Exit`.

    *highway* and *state* are passed in rather than re-derived from the title,
    because the caller already knows them — it built the URL from the sitemap
    slug — and a second source of truth for the same fact is a second thing
    that can disagree with the first.

    *max_places* is applied after ordering, so the cap keeps the editorially
    recommended and the nearest places rather than an arbitrary prefix.

    An exit with **no places** is a real, meaningful result — I-90 exit 0 at
    Lookout Pass is a genuine interchange with nothing beside the ramps — and
    is returned as an :class:`Exit` with an empty ``places``.  That is worth
    storing: "there is an exit here and there is nothing at it" is information
    the planner needs, and it is different from "we never checked".

    Raises :class:`ParseError` when the page is neither of those — no table
    *and* no statement of a place count.  That is the signal the markup has
    changed and every later page will fail too, so the importer treats it as
    worth halting for.
    """
    milepost, cross_streets = _parse_lead(page_html)
    declared = _declared_place_count(page_html)

    if not page_html or "<table" not in page_html.lower():
        # No table at all.  Fine only if the page says it has no places.
        if declared != 0:
            raise ParseError("page has no place table (markup may have changed)")
        return _empty_exit(highway, state, url, milepost, cross_streets)

    prose_editorial = editorial_names(page_html)

    # Category headings in document order, so walking the page once and asking
    # "what was the most recent heading?" attributes each table to a section.
    headings: list[tuple[int, str]] = sorted(
        (m.start(), _heading_category(m.group(2)))
        for m in _HEADING_RE.finditer(page_html)
    )

    def category_at(pos: int) -> str:
        current = ""
        for at, label in headings:
            if at > pos:
                break
            current = label
        return current

    places: list[ExitPlace] = []
    for table in _TABLE_RE.finditer(page_html):
        category = category_at(table.start())
        for row in _ROW_RE.findall(table.group(1)):
            cells = _CELL_RE.findall(row)
            if len(cells) < 2:
                continue

            raw_name = _text(cells[0])
            # The heart rides inside the name cell.  Take the flag from it and
            # leave it out of the name, so a search for "Bryant Park" matches
            # "Bryant Park" and not "Bryant Park ♥".
            editorial = bool(_HEART_RE.search(raw_name))
            name = _HEART_RE.sub("", raw_name).strip()
            if not name or name.casefold() in ("place", "off the ramp"):
                continue

            distance_text, subtype = _split_on_separator(_text(cells[1]))

            at_exit = False
            distance_mi: float | None = None
            if distance_text.casefold().startswith("at the exit"):
                at_exit = True
            else:
                dm = _DISTANCE_RE.match(distance_text)
                if dm:
                    try:
                        distance_mi = float(dm.group(1))
                    except ValueError:  # pragma: no cover - regex guarantees digits
                        distance_mi = None

            places.append(ExitPlace(
                name=name,
                category=category or "other",
                raw_category=category,
                subtype=subtype,
                distance_mi=distance_mi,
                at_exit=at_exit,
                editorial=editorial or name.casefold() in prose_editorial,
                has_phone=bool(_TEL_RE.search(row)),
                url=url,
            ))

    if not places:
        if declared == 0:
            return _empty_exit(highway, state, url, milepost, cross_streets)
        raise ParseError("page yielded no places")

    exit_number = exit_number_from_url(url)
    if not exit_number:
        raise ParseError(f"cannot determine exit number from url {url!r}")

    return Exit(
        highway=highway,
        state=state,
        exit_number=normalise_exit_number(exit_number),
        milepost=milepost,
        url=url,
        slug=url.rstrip("/").rsplit("/", 1)[-1] if url else "",
        cross_streets=cross_streets,
        places=tuple(order_places(places)[:max_places]),
    )


#: "…· 73 places at this exit."  — the page's own statement of its size.
_PLACE_COUNT_RE = re.compile(
    r"\b([0-9]+)\s+places?\s+at\s+this\s+exit\b", re.I,
)


def _declared_place_count(page_html: str) -> int | None:
    """The count the page claims in its lead, or ``None`` if it says nothing.

    Used to tell "this exit genuinely has nothing" from "we could not read
    this page".  Only an explicit ``0`` is treated as a deliberate statement;
    ``None`` means the page did not commit to a number and cannot be trusted
    to be intact.
    """
    m = _LEAD_RE.search(page_html or "")
    if not m:
        return None
    pm = _PLACE_COUNT_RE.search(_text(m.group(1)))
    if not pm:
        return None
    try:
        return int(pm.group(1))
    except ValueError:  # pragma: no cover - regex guarantees digits
        return None


def _empty_exit(
    highway: str,
    state: str,
    url: str,
    milepost: float | None,
    cross_streets: str,
) -> Exit:
    """Build a valid exit that simply has nothing beside the ramps."""
    exit_number = exit_number_from_url(url)
    if not exit_number:
        raise ParseError(f"cannot determine exit number from url {url!r}")
    return Exit(
        highway=highway,
        state=state,
        exit_number=normalise_exit_number(exit_number),
        milepost=milepost,
        url=url,
        slug=url.rstrip("/").rsplit("/", 1)[-1] if url else "",
        cross_streets=cross_streets,
        places=(),
    )


def _parse_lead(page_html: str) -> tuple[float | None, str]:
    """Return ``(milepost, cross_streets)`` from the ``<p class="lead">``.

    The lead reads ``"<cross streets> · Milepost <n> · <badges> · <n> places
    at this exit."``.  The cross streets are whatever precedes ``Milepost``;
    everything after it is badges and the count, neither of which is needed —
    the tables already give the exact place count.

    Both are best-effort.  A page with no lead still parses; it simply carries
    no milepost, which the caller reads as "position unknown" rather than 0.
    """
    m = _LEAD_RE.search(page_html)
    if not m:
        return None, ""

    lead = _text(m.group(1))

    mp = _MILEPOST_RE.search(lead)
    milepost: float | None = None
    if mp:
        try:
            milepost = float(mp.group(1))
        except ValueError:  # pragma: no cover - regex guarantees digits
            milepost = None

    cross = lead[: mp.start()].strip() if mp else ""
    # Trim separators and the sentence's trailing full stop.
    cross = cross.strip(" ,;\u00b7\u2022\ufffd|.")

    return milepost, cross


def order_places(places: Iterable[ExitPlace]) -> list[ExitPlace]:
    """Most-useful first: editorial, at-the-exit, nearest, then name.

    Mirrors the SQL ordering used when reading rows back, so a page parsed and
    a row queried produce the same sequence.
    """
    return sorted(
        places,
        key=lambda p: (
            not p.editorial,
            not p.at_exit,
            p.distance_mi is None,
            p.distance_mi if p.distance_mi is not None else 0.0,
            p.name.casefold(),
        ),
    )


# ---------------------------------------------------------------------------
# Slug decoding
# ---------------------------------------------------------------------------

def exit_number_from_url(url: str) -> str:
    """``.../i-95-new-york-exit-1b-c`` -> ``"1B-C"``.

    Read from the URL rather than the page title: the URL is what the sitemap
    published and is therefore stable, whereas a title could be reworded.
    """
    m = _SLUG_EXIT_RE.search((url or "").rstrip("/"))
    return m.group(1).upper() if m else ""


def highway_state_from_slug(slug: str) -> tuple[str, str] | None:
    """``i-95-new-york-exit-2`` -> ``("i-95", "New York")``.

    The sitemap slug is ``<highway tokens>-<state tokens>-exit-<number>``.  The
    exit suffix is removed first, then designation tokens are consumed in
    pairs from the front — every designation is ``(kind, number)`` — and
    whatever remains is the state.

    The state is title-cased because the slug is lower-case, and a state
    stored lower-case would sort and group wrongly against the same state
    arriving from anywhere else.  ``None`` comes back when there is no
    recognisable highway prefix, rather than a guess: a corridor we cannot name
    is a corridor we cannot store.
    """
    text = (slug or "").strip().lower()
    if not text:
        return None

    # Drop any query or fragment, then the exit suffix.
    text = text.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    m = _SLUG_EXIT_RE.search(text)
    if m:
        text = text[: m.start()]

    tokens = [t for t in text.split("-") if t]
    collected: list[str] = []
    index = 0
    while index + 1 < len(tokens):
        candidate = f"{tokens[index]}-{tokens[index + 1]}"
        if not normalise_highway(candidate):
            break
        collected.append(candidate)
        index += 2
    if not collected:
        return None

    highway = "-".join(collected)
    state = " ".join(tokens[index:]).strip()
    if not state:
        return None
    return highway, state.title()
