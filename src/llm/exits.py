"""Highway exits and the places at them — a locally-importable dataset.

Why this exists
---------------
The routing service (:mod:`src.llm.routing`) tells us *which exits a route
passes*.  It cannot tell us *what is at them*: "there's an exit 27 at mile 412"
is useless to a driver who wants lunch.  That second half is a separate
dataset, and this module owns it.

The data comes from pit-stop-app.com, which is a static, crawlable,
sitemap-driven site whose robots.txt explicitly welcomes machine readers
(``User-agent: * -> Allow: /``, and named AI crawlers are allowed outright).
It is ~19,500 exit pages carrying ~206,000 places.  That is finite and small
enough to hold locally, so the strategy is **import once, serve offline** —
never scrape at trip time.

⚠️ **Licensing:** the underlying data is OpenStreetMap, **ODbL**.  Attribution
is required and derived databases carry share-alike obligations.  Fine for
personal use; a real consideration if this ever ships.  Some fields (the "worth
the stop" heart marker, phone numbers) may carry rights beyond ODbL, so
:attr:`ExitPlace.editorial` and ``has_phone`` are kept as separate columns
rather than merged into the free-text name.

Being a good citizen is not optional here
-----------------------------------------
This site's robots.txt documents a crawler that walked 1,400 URLs overnight and
cost it a Google demotion.  Three rules follow, and the importer enforces them:

1. **1 request/second**, always.  Not a default to tune — a floor.
2. **An identifying User-Agent**, so an operator can see who is calling.
3. **Resumable and scoped.**  A run is checkpointed, so a crash or a Ctrl-C
   never restarts from zero, and you import the corridors you will actually
   drive rather than all 213.

Corridor inference
------------------
The obvious design — a hand-maintained list of highways — is wrong for a tool
that routes dynamically, because the route already knows.  A Baltimore →
Savannah drive touches I-95, I-395, I-695 and US-17, and those are exactly the
datasets worth having.  :func:`corridors_for_route` reads the road references
off the route timeline and derives the list, so the config list is only ever a
*seed* for pre-warming (see ``corridors:`` in ``config/capabilities_plugins.yaml``).

Spur highways count.  I-395 and I-695 are separate datasets on the site (83 and
77 pages) and are genuinely part of an I-95 drive, so they are inferred rather
than filtered out.

Schema
------
Two tables, mirroring what a stop actually is:

``exits``
    One row per exit: highway, state, exit number, milepost, the cross-street
    names, and the page URL.
``places``
    One row per place at an exit: name, category, subtype, distance, the
    editorial marker, whether a phone exists, and an OSM id when present.

Both carry ``highway``/``exit_number`` rather than a foreign key, so a query
for "everything on I-95 between exits 27 and 40" is a single indexed scan with
no join — which is the query the planner actually issues.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)


class ExitDataError(ValueError):
    """Raised when exit data is unusable.

    Subclasses ``ValueError`` so callers already handling :class:`RouteError`
    or :class:`GeoError` keep working unchanged.
    """


# ---------------------------------------------------------------------------
# The four categories the source publishes
# ---------------------------------------------------------------------------

#: Canonical category keys, mapped from the headings the site uses.
#:
#: The pit-stop entries are source headings; the lower-cased OpenInterstate
#: entries are raw CSV values (``park``, ``restArea``, ``evCharging``,
#: ``dogPark``) mapped to their canonical camelCase keys — see
#: ``notes/openinterstate_migration_plan.md`` §7 (D1: restArea is
#: planner-facing, park is children-only, attraction never comes from
#: OpenInterstate at all).
CATEGORIES: dict[str, str] = {
    "gas": "gas",
    "food & restaurants": "food",
    "hotels & stays": "lodging",
    "things to see": "attraction",
    # OpenInterstate raw values (normalise_category lowercases first):
    "park": "park",
    "dogpark": "dogPark",
    "restarea": "restArea",
    "evcharging": "evCharging",
    "food": "food",
    "lodging": "lodging",
    "attraction": "attraction",
}

_CATEGORY_ORDER = ("gas", "food", "lodging", "attraction")

#: Combined attribution surfaced wherever exit/place data is credited
#: (stay offers, plan footer — plan §2/D2). geoBoundaries is CC-BY-4.0;
#: OpenInterstate and pit-stop are ODbL (OpenStreetMap).
ATTRIBUTION_TEXT = (
    "Exit, place and route data © OpenStreetMap contributors, Open Database "
    "License (ODbL), via OpenInterstate. State/province boundaries from "
    "geoBoundaries (wmgeolab.org), CC-BY-4.0. Some exit guides enriched "
    "from pit-stop-app.com (ODbL)."
)


def normalise_category(raw: str) -> str:
    """Map a source category heading onto a canonical key.

    Unrecognised headings become ``"other"`` rather than being dropped: losing
    a place entirely because a heading changed is worse than filing it loosely,
    and the raw value is preserved on the row either way.
    """
    text = " ".join(str(raw or "").split()).lower()
    return CATEGORIES.get(text, "other")


# ---------------------------------------------------------------------------
# Highway normalisation
# ---------------------------------------------------------------------------

#: Highways the source covers.  Anything else cannot be imported, so it is
#: recognised and rejected explicitly rather than silently producing zero pages.
KNOWN_PREFIXES = ("i", "us", "ca")

# Long forms a person may type in full.  Stripped before the abbreviation is
# matched, because "interstate" itself begins with "i" and a single combined
# pattern cannot tell the two apart.
# No trailing \b: "interstate95" has no word boundary between "e" and "9", but
# it is an unambiguous spelling and should not be rejected over punctuation.
_LONG_FORM_RE = re.compile(
    r"^\s*(?:interstate\s+highway|interstate|ih)(?![\s]?[a-z])[\s\-._]*",
    re.IGNORECASE,
)

# Bare designation: the kind, an optional separator, and the number.  Anchored
# at both ends so "MD-295" cannot match on the "295".
_HIGHWAY_RE = re.compile(
    r"^(?P<kind>i|us|ca)[\s\-._]*?(?P<num>\d+)\s*$",
    re.IGNORECASE,
)


def normalise_highway(raw: str) -> str | None:
    """Canonicalise a highway the way a person would write it.

    Returns ``"i-95"`` / ``"us-1"`` / ``"ca-1"``, or ``None`` when the input
    is not an interstate/US/state-highway designation at all.

    Accepts every spelling that turns up in practice, because the three sources
    disagree and a human editing the config will not guess the canonical one::

        "i95"  "I-95"  "i 95"  "I95"  "interstate 95"  "Interstate-95"
        "us1"  "US-1"  "us 1"  "US 1"
        "ca1"  "CA-1"  "ca 1"

    All of the above return ``"i-95"`` / ``"us-1"`` / ``"ca-1"``.

    ⚠️ State routes (``MD-295``, ``GA-25 Connector``) return ``None``.  The
    source publishes no per-state-route exit guides, so treating them as
    importable would silently request URLs that do not exist.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    # "interstate 95" is the long form of "i-95": the word *replaces* the
    # abbreviation rather than preceding it, so it is removed and the kind is
    # supplied.  Matching the bare pattern against the stripped text would
    # fail, because nothing is left to match the "i" against.
    long_form = _LONG_FORM_RE.match(text)
    if long_form:
        text = text[long_form.end():]
        kind = "i"
    else:
        m = _HIGHWAY_RE.match(text)
        if not m:
            return None
        kind = m.group("kind").lower()
        text = m.group("num")
    if not text.isdigit():
        return None
    return f"{kind}-{text}"


def normalise_exit_number(raw: str) -> str:
    """Canonicalise an exit number without losing its letter suffix.

    Exit numbers are not integers: ``"27"``, ``"1B-C"``, ``"143A-B"``, ``"84A"``
    are all real and all distinct, and ``"27A"`` must not collapse onto ``"27"``.
    Uppercase and whitespace are normalised; the rest is preserved verbatim.
    """
    text = str(raw or "").strip().upper()
    text = " ".join(text.split())
    return text


# ---------------------------------------------------------------------------
# Inference — which highways does this route need?
# ---------------------------------------------------------------------------

def corridors_for_route(steps: Iterable[Any]) -> list[str]:
    """Derive the pit-stop corridors a route needs, from the route itself.

    This is the mechanism that replaces a hand-maintained highway list.  The
    road references are already on the route timeline (``RouteStep.ref``), so
    the corridors are a *read* of the route rather than a second thing to
    maintain.

    Two details make this work on real data:

    * **Concurrent routes are semicolon-joined.**  OSRM sends ``"I 17;US 60"``
      and ``"US 17;GA 404 Spur"``; only the first designation is an
      importable corridor, and the second is a state route we cannot fetch.
      Each segment is normalised separately and non-importable ones drop out.
    * **A route collects roads it merely crosses.**  An I-95 drive also touches
      I-395, I-695 and assorted US routes.  Those *are* separate datasets on
      the site, so they are kept rather than filtered — but the caller gets a
      count per corridor and can decide.

    Returns canonical keys (``["i-95", "i-395", "us-17"]``), deduplicated and
    sorted by descending prevalence so the biggest corridor comes first.
    """
    counts: dict[str, int] = {}
    for step in steps or ():
        ref = getattr(step, "ref", None) or ""
        for segment in str(ref).split(";"):
            canonical = normalise_highway(segment)
            if canonical:
                counts[canonical] = counts.get(canonical, 0) + 1
    # Most-used corridor first: it is usually the one being driven, and on a
    # cross-country route the trunk road dwarfs the spurs it touches.
    return sorted(counts, key=lambda k: (-counts[k], k))


@dataclass(frozen=True)
class ExitPlace:
    """One place at one exit."""

    name: str
    category: str = "other"
    raw_category: str = ""
    subtype: str = ""
    distance_mi: float | None = None
    at_exit: bool = False
    editorial: bool = False
    has_phone: bool = False
    osm_id: str = ""
    url: str = ""
    #: ISO timestamp of the import that last confirmed this place.
    #:
    #: ⚠️ Inherited from the parent exit's row, because ``places`` has no
    #: ``imported_at`` column of its own and adding one would mean a migration
    #: plus a re-import to backfill it. The exit page is fetched as a unit, so
    #: the exit's timestamp is the place's timestamp to the day.
    #:
    #: This is what lets staleness be *stated* rather than guessed: businesses
    #: close, and a venue last confirmed 14 months ago should be offered with
    #: that caveat attached instead of being presented as current.
    imported_at: str = ""

    # -- OpenInterstate-sourced fields (plan §3) ----------------------------
    # All optional; pit-stop rows leave them empty. Adding them with defaults
    # keeps every existing ExitPlace(...) keyword constructor valid.

    #: Where this place is, when the source publishes coordinates
    #: (OpenInterstate always does; pit-stop never does).
    lat: float | None = None
    lon: float | None = None
    #: Straight-line metres from the linked exit (OpenInterstate link table).
    distance_m: float | None = None
    #: Proximity rank at this exit, 1 = nearest (OpenInterstate link table).
    rank: int | None = None
    #: Which corpus produced the row: 'openinterstate' | 'pitstop'.
    source: str = ""
    #: Precomputed OSRM drive time from the exit to this place, in seconds,
    #: when the reachability release scored the pair. ``None`` = unscored —
    #: never treat it as 0 (plan §5: None means "not costed", not "on the way").
    reachability_s: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "subtype": self.subtype,
            "distance_mi": self.distance_mi,
            "at_exit": self.at_exit,
            "editorial": self.editorial,
            "has_phone": self.has_phone,
            "osm_id": self.osm_id,
            "url": self.url,
            "imported_at": self.imported_at,
            "lat": self.lat,
            "lon": self.lon,
            "distance_m": self.distance_m,
            "rank": self.rank,
            "source": self.source,
            "reachability_s": self.reachability_s,
        }


@dataclass(frozen=True)
class Exit:
    """One highway exit, with its places."""

    highway: str
    state: str
    exit_number: str
    milepost: float | None = None
    url: str = ""
    slug: str = ""
    cross_streets: str = ""
    places: tuple[ExitPlace, ...] = field(default_factory=tuple)
    #: ISO timestamp of the import that last confirmed this exit.
    #:
    #: ⚠️ Set when the row is *read back*, not when it is written:
    #: The importer stamps ``datetime.now()`` itself so a re-import
    #: refreshes the row rather than duplicating it. Carrying the value on the
    #: dataclass is what lets a caller say how old the data actually is.
    imported_at: str = ""

    # -- OpenInterstate-sourced fields (plan §3) ----------------------------
    # All optional with defaults; pit-stop rows leave them empty.

    #: OSM-derived identity ('node/338162665') — present on every
    #: OpenInterstate row, empty on pit-stop rows.
    exit_id: str = ""
    #: Which carriageway this ramp serves ('north'|'south'|'east'|'west').
    #: The same exit number exists on both directions; direction is part of
    #: identity in the interstate store.
    direction_code: str = ""
    #: The directional corridor this row was read from (0 = unknown). One
    #: node can be a member of several corridors; each membership is its
    #: own row with its own sequence and synthetic milepost.
    corridor_id: int = 0
    lat: float | None = None
    lon: float | None = None

    @property
    def key(self) -> str:
        # OpenInterstate rows identify by OSM id (direction-safe, stable);
        # pit-stop rows keep the legacy composite key. The crawl-era writer
        # builds its PK from this, so the two stores never collide.
        if self.exit_id:
            return self.exit_id
        return exit_key(self.highway, self.state, self.exit_number)

    def age_days(self, *, now: datetime | None = None) -> int | None:
        """Whole days since this exit was last confirmed, or ``None``.

        ``None`` means "we do not know", which is different from "brand new" and
        must not render as either.  A venue with an unreadable timestamp gets no
        staleness claim made about it.
        """
        raw = str(self.imported_at or "").strip()
        if not raw:
            return None
        try:
            stamp = datetime.fromisoformat(raw)
        except (TypeError, ValueError):
            return None
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        return max(0, (reference - stamp).days)

    def places_in(self, category: str) -> list[ExitPlace]:
        return [p for p in self.places if p.category == category]

    def label(self) -> str:
        """``"I-95 exit 27"`` — the form a driver would say."""
        return f"{self.highway.upper()} exit {self.exit_number}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "highway": self.highway,
            "state": self.state,
            "exit_number": self.exit_number,
            "milepost": self.milepost,
            "url": self.url,
            "label": self.label(),
            "cross_streets": self.cross_streets,
            "places": [p.to_dict() for p in self.places],
            "exit_id": self.exit_id,
            "direction_code": self.direction_code,
            "corridor_id": self.corridor_id,
            "lat": self.lat,
            "lon": self.lon,
        }


def exit_key(highway: str, state: str, exit_number: str) -> str:
    """The composite identity of an exit.

    ``state`` participates because exit numbering restarts per state: I-95 exit
    27 exists in Georgia, Florida and North Carolina, and they are different
    places with different businesses.

    ⚠️ The highway is **canonicalised** rather than merely lowercased.  Without
    that, a caller passing ``"I-95"`` would build the key ``I-95|georgia|27``
    while the row was stored under ``i-95|georgia|27``, and the lookup would
    silently return nothing — the worst failure mode, because it looks like
    "no data imported" rather than a mismatch.  Every path that builds a key
    therefore accepts any spelling a human or a provider might use.
    """
    canonical = normalise_highway(highway) or str(highway or "").strip().lower()
    return f"{canonical}|{(state or '').strip().lower()}|{normalise_exit_number(exit_number)}"


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards so a brand name containing ``%`` is literal."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass(frozen=True)
class ProjectedExit:
    """One imported exit placed on a concrete route (plan §3/§4).

    Carries both halves the planner needs: the corpus row (places, state,
    coordinates) and where along *this* route the ramp sits, so a day
    boundary or meal window can be answered without re-projecting.
    """

    exit: "Exit"
    #: Seconds from the route origin at which the ramp is passed.
    offset_s: float
    #: Lateral metres from the exit node to the route polyline. Larger
    #: values are expected on chord-cut rural steps; see
    #: :meth:`InterstateStore.exits_along_route`.
    detour_m: float

    @property
    def label(self) -> str:
        return self.exit.label()


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle metres between two WGS84 points (projection helpers)."""
    import math

    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing 1→2 in degrees (0 = north, clockwise)."""
    import math

    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


#: Corridor direction -> acceptable route-bearing arc (±45°).
_DIRECTION_ARCS: dict[str, tuple[float, float]] = {
    "north": (315.0, 45.0),   # wraps through 0
    "east": (45.0, 135.0),
    "south": (135.0, 225.0),
    "west": (225.0, 315.0),
}


def _direction_matches(bearing_deg: float, direction_code: str) -> bool:
    arc = _DIRECTION_ARCS.get(str(direction_code or "").strip().lower())
    if arc is None:
        return True  # unknown direction: cannot disagree
    lo, hi = arc
    if lo > hi:
        return bearing_deg >= lo or bearing_deg <= hi
    return lo <= bearing_deg <= hi


def _project_onto_route(
    route: Any, lat: float, lon: float
) -> tuple[float, float] | None:
    """(offset_s, detour_m) for a coordinate on *route*, or ``None``.

    Prefers the routing module's shared projection primitive
    (``Route._project_onto_route`` — the same maths ``offset_of`` uses, so
    this join cannot disagree with place matching). Falls back to plain
    ``offset_of`` for duck-typed stub routes that only provide that.
    """
    primitive = getattr(route, "_project_onto_route", None)
    if callable(primitive):
        try:
            match = primitive(lat, lon)
        except Exception:  # noqa: BLE001 — projection failure = no match
            return None
        if match is None:
            return None
        return float(match[0]), float(match[2])
    try:
        offset = route.offset_of(lat, lon)
    except Exception:  # noqa: BLE001
        return None
    if offset is None:
        return None
    return float(offset), 0.0


def _heading_allows(route: Any, offset_s: float, direction_code: str) -> bool:
    """Does the route's travel heading at *offset_s* agree with the corridor?

    Sampled around the exit so a single interchange's loop ramp cannot flip
    the verdict. The window widens (±90 s, then ±600 s) when the first pair
    lands on the same position (clamped route ends, step vertices), and
    still-degenerate pairs say nothing, so they allow — never drop an exit
    for want of evidence.
    """
    direction = str(direction_code or "").strip().lower()
    if direction not in _DIRECTION_ARCS:
        return True
    for window in (90.0, 600.0):
        try:
            before = route.point_at(max(0.0, float(offset_s) - window))
            after = route.point_at(float(offset_s) + window)
        except Exception:  # noqa: BLE001 — no positions: allow
            return True
        if before is None or after is None:
            return True
        if _haversine_m(before.lat, before.lon, after.lat, after.lon) < 50.0:
            continue  # degenerate pair: try a wider window, then allow
        bearing = _bearing_deg(before.lat, before.lon, after.lat, after.lon)
        return _direction_matches(bearing, direction)
    return True


# ===========================================================================
# InterstateStore — the OpenInterstate-backed corpus (plan §1, §3)
# ===========================================================================
#
# Why this is a second class, not a mutation: during the migration the
# planner switched over in one step (rollout step 3, plan §15) and the
# crawl-era store was deleted at cutover (step 7, §19). This class owns the
# schema guard above, so a stale file from either era fails loudly with an
# actionable message instead of dying later on a missing column.

_INTERSTATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS exits (
    -- Identity is (exit_id, corridor_id): a physical ramp node legitimately
    -- belongs to several corridors (I-10/I-405 concurrencies, ramps serving
    -- both carriageways). The release carries 95,422 such membership rows
    -- over 42,797 unique nodes — exit_id alone cannot be the primary key.
    exit_id         TEXT NOT NULL,       -- OSM id, e.g. 'node/338162665'
    corridor_id     INTEGER NOT NULL,    -- directional corridor this row belongs to
    highway         TEXT NOT NULL,       -- canonical 'i-95'
    direction_code  TEXT NOT NULL,       -- 'north'|'south'|'east'|'west'
    sequence_index  INTEGER NOT NULL,
    exit_number     TEXT NOT NULL DEFAULT '',
    exit_name       TEXT NOT NULL DEFAULT '',
    lat             REAL NOT NULL,
    lon             REAL NOT NULL,
    state           TEXT NOT NULL DEFAULT '',
    -- Synthetic milepost: cumulative metres along the directional corridor
    -- from its first exit, in miles. NOT an official state milepost — it
    -- exists so exits_between_mileposts() and the planner's range queries
    -- keep working (plan §2). Monotonic per corridor, which is the property
    -- the queries actually rely on.
    milepost        REAL,
    imported_at     TEXT NOT NULL,
    PRIMARY KEY (exit_id, corridor_id)
);
-- Node-level lookups (places join, enrichment keys) need the bare exit_id.
CREATE INDEX IF NOT EXISTS idx_exits_node     ON exits (exit_id);
CREATE INDEX IF NOT EXISTS idx_exits_hwy_mp   ON exits (highway, milepost);
CREATE INDEX IF NOT EXISTS idx_exits_hwy_num  ON exits (highway, exit_number);
CREATE INDEX IF NOT EXISTS idx_exits_state    ON exits (highway, state);

CREATE TABLE IF NOT EXISTS places (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    exit_id       TEXT NOT NULL,
    place_id      TEXT NOT NULL DEFAULT '',  -- OSM id; '' for pit-stop rows
    source        TEXT NOT NULL DEFAULT 'openinterstate',
    name          TEXT NOT NULL,
    category      TEXT NOT NULL DEFAULT 'other',
    raw_category  TEXT NOT NULL DEFAULT '',
    subtype       TEXT NOT NULL DEFAULT '',
    brand         TEXT NOT NULL DEFAULT '',
    lat           REAL,
    lon           REAL,
    distance_m    REAL,
    rank          INTEGER,
    at_exit       INTEGER NOT NULL DEFAULT 0,
    editorial     INTEGER NOT NULL DEFAULT 0,
    has_phone     INTEGER NOT NULL DEFAULT 0,
    osm_id        TEXT NOT NULL DEFAULT '',
    url           TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_places_exit ON places (exit_id);
CREATE INDEX IF NOT EXISTS idx_places_cat  ON places (category, exit_id);

CREATE TABLE IF NOT EXISTS reachability (
    exit_id           TEXT NOT NULL,
    place_id          TEXT NOT NULL,
    route_distance_m  INTEGER,
    route_duration_s  INTEGER,
    reachable         INTEGER NOT NULL DEFAULT 1,
    score             REAL,
    confidence        REAL,
    PRIMARY KEY (exit_id, place_id)
);

CREATE TABLE IF NOT EXISTS corpus (
    highway     TEXT PRIMARY KEY,
    status      TEXT NOT NULL DEFAULT 'pending',  -- pending|complete|failed
    corridors   INTEGER NOT NULL DEFAULT 0,
    exits       INTEGER NOT NULL DEFAULT 0,
    places      INTEGER NOT NULL DEFAULT 0,
    release_id  TEXT NOT NULL DEFAULT '',
    score_id    TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);

-- Pit-stop lazy enrichment state (plan §6); written by the enrichment
-- fetcher, which lands in rollout step 5. Table exists from step 1 so the
-- schema is one shape. Keyed (exit_id, highway): one ramp node can carry
-- two pit-stop pages when it serves two interstates (I-10/I-405), and each
-- page is fetched separately.
CREATE TABLE IF NOT EXISTS enrichment (
    exit_id     TEXT NOT NULL,
    highway     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',  -- pending|fetched|absent|failed
    fetched_at  TEXT,
    page_url    TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (exit_id, highway)
);
"""


class InterstateStore:
    """SQLite-backed store for the OpenInterstate corpus.

    Same discipline as the original store: reads never raise on missing data
    (an absent corridor is an empty list, not an error), writes go through a
    transaction, thread-safe behind one lock.  Differences:

    * Identity is ``exit_id`` (OSM node), not ``highway|state|number`` — the
      same exit number exists on both carriageways, so rows also carry
      ``direction_code``.
    * Every exit and every OpenInterstate place has coordinates, which is
      what makes projection-based matching possible at all.
    * ``reachability`` rides alongside: precomputed OSRM drive times per
      (exit, place) pair, attached to places on read when scored.

    Opening a pit-stop crawl database (or vice versa) raises
    :class:`ExitDataError` with a pointer at the right class rather than
    failing later on a missing column.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._assert_compatible()
        self._conn.executescript(_INTERSTATE_SCHEMA)
        self._conn.commit()

    def _assert_compatible(self) -> None:
        """Refuse a database that belongs to the other schema — or an older
        build of this one.

        Checked *before* CREATE TABLE IF NOT EXISTS runs: both the crawl
        schema and a previous iteration of this schema also have an ``exits``
        table, so IF NOT EXISTS would silently keep the wrong columns (or
        the wrong primary key) and every query would fail later on a missing
        column or a surprise UNIQUE violation — the worst failure mode,
        because it looks like data corruption rather than a mix-up.
        """
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='exits'"
        ).fetchone()
        if rows is None:
            return  # fresh file
        info = list(self._conn.execute("PRAGMA table_info(exits)"))
        cols = {r[1] for r in info}
        if "exit_id" not in cols:
            raise ExitDataError(
                f"{self._path} holds the pit-stop crawl schema (no exit_id "
                "column). That file predates the OpenInterstate cutover and "
                "is no longer read — delete it, then run "
                "scripts/import_openinterstate.py to build the corpus."
            )
        # Membership identity: PRIMARY KEY (exit_id, corridor_id). A file
        # from an older build (PK on exit_id alone) would keep that shape
        # forever under CREATE TABLE IF NOT EXISTS.
        pk = {r[1]: r[5] for r in info}  # column -> pk ordinal (0 = not in PK)
        if pk.get("exit_id", 0) != 1 or pk.get("corridor_id", 0) != 2:
            raise ExitDataError(
                f"{self._path} has a stale interstate schema (exits PK is not "
                "(exit_id, corridor_id)). It is a build artifact — delete the "
                "file and re-run scripts/import_openinterstate.py."
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "InterstateStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- corpus bookkeeping -------------------------------------------------

    def corpus_status(self) -> dict[str, dict[str, Any]]:
        """State of every imported interstate."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM corpus").fetchall()
        return {row["highway"]: dict(row) for row in rows}

    def have_corridor(self, highway: str) -> bool:
        """Is this interstate fully imported (both directions)?"""
        canonical = normalise_highway(highway) or highway
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM corpus WHERE highway = ?", (canonical,)
            ).fetchone()
        return bool(row) and row["status"] == "complete"

    def missing_corridors(self, highways: Sequence[str]) -> list[str]:
        """Which of *highways* are not fully imported yet."""
        return [h for h in highways if not self.have_corridor(h)]

    def record_status(
        self,
        highway: str,
        *,
        status: str,
        corridors: int = 0,
        exits: int = 0,
        places: int = 0,
        release_id: str = "",
        score_id: str = "",
    ) -> None:
        """Record one interstate's import state (release-traceable)."""
        canonical = normalise_highway(highway) or highway
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO corpus (highway, status, corridors, exits, places,
                                    release_id, score_id, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(highway) DO UPDATE SET
                    status = excluded.status,
                    corridors = excluded.corridors,
                    exits = excluded.exits,
                    places = excluded.places,
                    release_id = excluded.release_id,
                    score_id = excluded.score_id,
                    updated_at = excluded.updated_at
                """,
                (
                    canonical, status, int(corridors), int(exits), int(places),
                    release_id, score_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._conn.commit()

    # -- reads --------------------------------------------------------------

    #: One shared projection for every "attach this exit's places" read.
    #: reachability LEFT JOINs on (exit_id, place_id): unscored pairs arrive
    #: as NULL reachability_s, which the dataclass already documents as
    #: "not costed" rather than "free".
    _PLACES_SELECT = """
        SELECT p.*, r.route_duration_s AS reach_s
        FROM places p
        LEFT JOIN reachability r
          ON r.exit_id = p.exit_id AND r.place_id = p.place_id
        WHERE p.exit_id = ?
        ORDER BY p.editorial DESC,
                 (p.rank IS NULL), p.rank,
                 (p.distance_m IS NULL), p.distance_m,
                 p.name
    """

    def find_corridor(
        self, highway: str, *, direction_code: str = ""
    ) -> list[Exit]:
        """Every imported exit on one interstate, by synthetic milepost.

        ``direction_code`` narrows to one carriageway ('north' etc.); empty
        returns both directions, which is what a human asking "what's on
        I-95" means and what a route join avoids by passing the heading.
        """
        canonical = normalise_highway(highway) or highway
        # WHERE clauses must be assembled before ORDER BY — appending a
        # filter afterwards would parse as an ORDER BY expression and
        # silently not filter.
        sql = "SELECT * FROM exits WHERE highway = ?"
        params: list[Any] = [canonical]
        if direction_code:
            sql += " AND direction_code = ?"
            params.append(direction_code)
        sql += " ORDER BY (milepost IS NULL), milepost, sequence_index"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._exit_from_row(row) for row in rows]

    def exits_between_mileposts(
        self,
        highway: str,
        low_mi: float,
        high_mi: float,
        *,
        direction_code: str = "",
        state: str = "",
    ) -> list[Exit]:
        """Exits on *highway* between two **synthetic** mileposts.

        Same contract the planner was built against (the original
        core query): milepost ranges are monotonic where exit numbers are
        not. The mileposts are corridor-relative distances computed at import
        — see the column comment — so they order the road correctly but do
        not match posted mile markers.
        """
        canonical = normalise_highway(highway) or highway
        sql = "SELECT * FROM exits WHERE highway = ? AND milepost IS NOT NULL"
        params: list[Any] = [canonical]
        if direction_code:
            sql += " AND direction_code = ?"
            params.append(direction_code)
        if state:
            sql += " AND LOWER(state) = ?"
            params.append(state.strip().lower())
        sql += " AND milepost BETWEEN ? AND ? ORDER BY milepost"
        params.extend((float(low_mi), float(high_mi)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._exit_from_row(row) for row in rows]

    def exits_by_number(
        self,
        highway: str,
        exit_numbers: Sequence[str],
        *,
        direction_code: str = "",
        state: str = "",
    ) -> list[Exit]:
        """Specific exits by posted number. Numbers repeat across states and
        directions — callers that care pass ``state`` and/or
        ``direction_code``; callers that don't get every match on purpose."""
        canonical = normalise_highway(highway) or highway
        wanted = [normalise_exit_number(n) for n in exit_numbers if str(n).strip()]
        if not wanted:
            return []
        placeholders = ",".join("?" * len(wanted))
        sql = (
            f"SELECT * FROM exits WHERE highway = ? "
            f"AND exit_number IN ({placeholders})"
        )
        params: list[Any] = [canonical, *wanted]
        if direction_code:
            sql += " AND direction_code = ?"
            params.append(direction_code)
        if state:
            sql += " AND LOWER(state) = ?"
            params.append(state.strip().lower())
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._exit_from_row(row) for row in rows]

    def places_for_exit(
        self,
        exit_: Exit | str,
        *,
        category: str = "",
        sources: Sequence[str] = ("openinterstate",),
        limit: int = 0,
    ) -> list[ExitPlace]:
        """Merged places at one exit, closest/most-useful first.

        ``sources`` selects corpora — defaults to OpenInterstate only;
        rollout step 5 adds ``("openinterstate", "pitstop")`` once the lazy
        enrichment exists. ``category`` matches the canonical key.
        The drive-distance filter from plan §6 is applied by the enrichment
        layer when pit-stop rows arrive; OpenInterstate rows are already
        spatially linked within metres of the ramp.
        """
        exit_id = exit_ if isinstance(exit_, str) else exit_.exit_id
        if not exit_id:
            return []
        sql = self._PLACES_SELECT
        params: list[Any] = [exit_id]
        if sources:
            srcs = tuple(sources)
            sql = sql.replace(
                "WHERE p.exit_id = ?",
                f"WHERE p.exit_id = ? AND p.source IN "
                f"({','.join('?' * len(srcs))})",
            )
            params.extend(srcs)
        if category:
            sql = sql.replace(
                "ORDER BY", "AND p.category = ? ORDER BY"
            )
            params.append(category)
        if limit:
            sql = sql.rstrip() + " LIMIT ?"
            params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._place_from_row(row) for row in rows]

    def detour_s_for(self, exit_id: str, place_id: str) -> dict[str, Any] | None:
        """Reachability facts for one (exit, place) pair.

        ``None`` = the pair was never scored (coverage is partial: 285k of
        708k links). A returned dict may still carry
        ``reachable=False`` / ``route_duration_s=None`` — that is a measured
        "no route", which is different from unscored. Callers must keep
        those two apart (plan §5).
        """
        if not exit_id or not place_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM reachability WHERE exit_id = ? AND place_id = ?",
                (exit_id, place_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "route_distance_m": row["route_distance_m"],
            "route_duration_s": row["route_duration_s"],
            "reachable": bool(row["reachable"]),
            "score": row["score"],
            "confidence": row["confidence"],
        }

    def search_places(
        self,
        name_contains: str,
        *,
        highway: str = "",
        category: str = "",
        limit: int = 50,
    ) -> list[tuple[str, ExitPlace]]:
        """Find places by name — the query the planner has always issued,

        Returns ``(label, place)`` pairs; the label is the exit the place
        sits at (``"I-95 exit 27"``), built from the row so it names the
        carriageway's exit rather than a fuzzy match.
        """
        sql = (
            "SELECT p.*, e.highway AS e_hwy, e.exit_number AS e_num, "
            "e.direction_code AS e_dir "
            "FROM places p JOIN exits e ON e.exit_id = p.exit_id "
            "WHERE p.name LIKE ? ESCAPE '\\'"
        )
        params: list[Any] = [f"%{_escape_like(name_contains)}%"]
        canonical = normalise_highway(highway) if highway else ""
        if canonical:
            sql += " AND e.highway = ?"
            params.append(canonical)
        if category:
            sql += " AND p.category = ?"
            params.append(category)
        sql += " ORDER BY p.editorial DESC, (p.rank IS NULL), p.rank, p.name LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[tuple[str, ExitPlace]] = []
        for r in rows:
            label = (
                f"{str(r['e_hwy']).upper()} exit {r['e_num']}"
                f" ({r['e_dir']})"
            )
            out.append((label, self._place_from_row(r)))
        return out

    # -- projection ---------------------------------------------------------

    def exits_along_route(
        self,
        route: Any,
        *,
        corridors: Sequence[str] = (),
        max_detour_m: float = 2500.0,
    ) -> list["ProjectedExit"]:
        """Exits the route actually passes, projected onto its timeline.

        The replacement for exit-number matching (plan §4): every imported
        exit on *corridors* is projected onto the route polyline; the ones
        that miss by more than *max_detour_m* are dropped, as are ramps
        whose corridor direction disagrees with the route's heading at that
        point (opposite carriageways sit within a few hundred metres of
        each other, so radius alone cannot separate them).

        *max_detour_m* is deliberately generous: the route polyline is the
        step timeline, and a long mainline step between interchanges is a
        chord across the real road's curves — a correct exit can measure
        several hundred metres off the chord.  The direction check is what
        keeps that generosity honest.

        Returns ``ProjectedExit`` rows sorted by route offset (seconds from
        the origin).  Empty list when no corridors match, the route carries
        no positions, or nothing projects cleanly — a missing corpus is a
        normal state, never an error.
        """
        wanted: list[str] = []
        for raw in corridors or ():
            canonical = normalise_highway(raw) or str(raw or "").strip().lower()
            if canonical and canonical not in wanted:
                wanted.append(canonical)
        if not wanted:
            return []
        placeholders = ",".join("?" * len(wanted))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM exits WHERE highway IN ({placeholders})",
                wanted,
            ).fetchall()
        out: list[ProjectedExit] = []
        for row in rows:
            match = _project_onto_route(route, row["lat"], row["lon"])
            if match is None:
                continue
            offset_s, detour_m = match
            if detour_m > float(max_detour_m):
                continue
            if not _heading_allows(route, offset_s, row["direction_code"]):
                continue
            out.append(
                ProjectedExit(
                    exit=self._exit_from_row(row),
                    offset_s=offset_s,
                    detour_m=detour_m,
                )
            )
        out.sort(key=lambda p: p.offset_s)
        return out

    # -- enrichment (plan §6, rollout step 5) -------------------------------

    def enrichment_status(self, exit_id: str) -> str:
        """``''`` | 'pending' | 'fetched' | 'absent' | 'failed' for one node."""
        if not exit_id:
            return ""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM enrichment WHERE exit_id = ?",
                (exit_id,),
            ).fetchone()
        return str(row["status"]) if row else ""

    def _highway_for(self, exit_id: str) -> str:
        """Highway of this node's first membership — enrichment keys on
        (exit_id, highway) because one ramp can serve two interstates with
        two different pit-stop pages."""
        row = self._conn.execute(
            "SELECT highway FROM exits WHERE exit_id = ? LIMIT 1",
            (exit_id,),
        ).fetchone()
        return str(row["highway"]) if row else ""

    def record_enrichment(
        self, exit_ids: Sequence[str], *, status: str, page_url: str = ""
    ) -> None:
        """Upsert enrichment state for each node (fetched/absent/failed)."""
        if not exit_ids:
            return
        stamp = datetime.now(timezone.utc).isoformat()
        with self._lock:
            for exit_id in exit_ids:
                self._conn.execute(
                    """
                    INSERT INTO enrichment (exit_id, highway, status,
                                            fetched_at, page_url)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(exit_id, highway) DO UPDATE SET
                        status = excluded.status,
                        fetched_at = excluded.fetched_at,
                        page_url = excluded.page_url
                    """,
                    (exit_id, self._highway_for(exit_id), status, stamp,
                     page_url),
                )
            self._conn.commit()

    def replace_enrichment_places(
        self,
        exit_ids: Sequence[str],
        places: Sequence[ExitPlace],
        *,
        page_url: str = "",
        status: str = "fetched",
    ) -> int:
        """Replace the pit-stop rows for *exit_ids* atomically.

        Replace-not-merge, same rule as the crawl's ``add_exit``: a venue
        that closed since the last fetch must disappear. ``places`` is
        expected to be **pre-filtered** (``exit_enrichment.filter_pit_places``
        — plan §6's distance rule runs before this call, so only vetted
        rows ever land). Returns rows written.
        """
        if not exit_ids:
            return 0
        stamp = datetime.now(timezone.utc).isoformat()
        written = 0
        with self._lock:
            try:
                for exit_id in exit_ids:
                    self._conn.execute(
                        "DELETE FROM places WHERE exit_id = ? AND source = 'pitstop'",
                        (exit_id,),
                    )
                    for place in places:
                        metres = (
                            float(place.distance_mi) * 1609.344
                            if place.distance_mi is not None else None
                        )
                        self._conn.execute(
                            """
                            INSERT INTO places (exit_id, place_id, source, name,
                                category, raw_category, subtype, brand, lat, lon,
                                distance_m, rank, at_exit, editorial, has_phone,
                                osm_id, url)
                            VALUES (?, '', 'pitstop', ?, ?, ?, ?, '', NULL, NULL,
                                    ?, NULL, ?, ?, ?, ?, ?)
                            """,
                            (
                                exit_id,
                                place.name,
                                place.category,
                                place.raw_category or place.category,
                                place.subtype,
                                metres,
                                int(place.at_exit),
                                int(place.editorial),
                                int(place.has_phone),
                                place.osm_id,
                                place.url,
                            ),
                        )
                        written += 1
                    self._conn.execute(
                        """
                        INSERT INTO enrichment (exit_id, highway, status,
                                                fetched_at, page_url)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(exit_id, highway) DO UPDATE SET
                            status = excluded.status,
                            fetched_at = excluded.fetched_at,
                            page_url = excluded.page_url
                        """,
                        (exit_id, self._highway_for(exit_id), status, stamp,
                         page_url),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise ExitDataError(
                    f"could not store enrichment for {exit_ids}: {exc}"
                ) from exc
        return written

    # -- row builders -------------------------------------------------------

    def _place_from_row(self, row: sqlite3.Row) -> ExitPlace:
        return ExitPlace(
            name=row["name"],
            category=row["category"],
            raw_category=row["raw_category"],
            subtype=row["subtype"],
            distance_mi=(
                (row["distance_m"] / 1609.344)
                if row["distance_m"] is not None else None
            ),
            at_exit=bool(row["at_exit"]),
            editorial=bool(row["editorial"]),
            has_phone=bool(row["has_phone"]),
            osm_id=row["place_id"] or row["osm_id"],
            url=row["url"],
            lat=row["lat"],
            lon=row["lon"],
            distance_m=row["distance_m"],
            rank=row["rank"],
            source=row["source"],
            reachability_s=(
                row["reach_s"] if "reach_s" in row.keys() else None
            ),
        )

    def _exit_from_row(self, row: sqlite3.Row) -> Exit:
        with self._lock:
            prows = self._conn.execute(
                self._PLACES_SELECT, (row["exit_id"],)
            ).fetchall()
        return Exit(
            highway=row["highway"],
            state=row["state"],
            exit_number=row["exit_number"],
            milepost=row["milepost"],
            url="",
            slug="",
            cross_streets=row["exit_name"],
            places=tuple(self._place_from_row(p) for p in prows),
            imported_at=row["imported_at"],
            exit_id=row["exit_id"],
            direction_code=row["direction_code"],
            corridor_id=row["corridor_id"],
            lat=row["lat"],
            lon=row["lon"],
        )


_INTERSTATE_STORE: InterstateStore | None = None
_INTERSTATE_STORE_LOCK = threading.Lock()


def get_interstate_store(path: str | Path | None = None) -> InterstateStore:
    """Process-wide :class:`InterstateStore` (same singleton pattern used elsewhere).

    Resolution order: explicit ``path`` argument → ``CORA_INTERSTATE_DB``
    env var → ``exits.data_file`` from config. The env var is
    the test-suite hermeticity switch (``tests/conftest.py`` points it at
    an empty file): without it every planning test would read the real
    machine's corpus and schedule meal stops the author never wrote —
    the same class of coupling ``CORA_CONFIG`` exists to prevent. The
    caveat recorded on :func:`get_store` applies here too: a value cached
    on this function is not invalidated by a later ``set_interstate_store``.
    """
    global _INTERSTATE_STORE
    with _INTERSTATE_STORE_LOCK:
        if _INTERSTATE_STORE is None or path is not None:
            if path is None:
                import os

                path = os.environ.get("CORA_INTERSTATE_DB") or None
            if path is None:
                from src.config import AppConfig

                path = str(AppConfig.from_file().exits.data_file)
            _INTERSTATE_STORE = InterstateStore(path)
        return _INTERSTATE_STORE


def set_interstate_store(store: InterstateStore | None) -> None:
    """Replace the process-wide interstate store.  Provided for tests."""
    global _INTERSTATE_STORE
    with _INTERSTATE_STORE_LOCK:
        _INTERSTATE_STORE = store