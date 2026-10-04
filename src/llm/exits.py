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
CATEGORIES: dict[str, str] = {
    "gas": "gas",
    "food & restaurants": "food",
    "hotels & stays": "lodging",
    "things to see": "attraction",
}

_CATEGORY_ORDER = ("gas", "food", "lodging", "attraction")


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


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS exits (
    highway       TEXT NOT NULL,
    state         TEXT NOT NULL DEFAULT '',
    exit_number   TEXT NOT NULL,
    exit_key      TEXT NOT NULL,      -- "<highway>|<state>|<exit_number>"
    milepost      REAL,
    url           TEXT NOT NULL,
    slug          TEXT NOT NULL DEFAULT '',
    cross_streets TEXT NOT NULL DEFAULT '',
    imported_at   TEXT NOT NULL,
    PRIMARY KEY (exit_key)
);

CREATE TABLE IF NOT EXISTS places (
    -- A surrogate key, deliberately.  There is no natural one: I-95 exit 2 in
    -- New York lists two separate "76" gas stations at the same distance with
    -- the same subtype, and they are only distinguishable by phone number,
    -- which is not stored.  An earlier schema keyed on
    -- (highway, state, exit_number, name) and could not hold real data.
    --
    -- Uniqueness is instead guaranteed by the writer: add_exit() deletes the
    -- exit's rows before inserting, so re-importing a page replaces it rather
    -- than accumulating.  That is what the constraint would have protected.
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    highway     TEXT NOT NULL,
    state       TEXT NOT NULL DEFAULT '',
    exit_number TEXT NOT NULL,
    exit_key    TEXT NOT NULL,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL DEFAULT 'other',
    raw_category TEXT NOT NULL DEFAULT '',
    subtype     TEXT NOT NULL DEFAULT '',
    distance_mi REAL,
    at_exit     INTEGER NOT NULL DEFAULT 0,
    editorial   INTEGER NOT NULL DEFAULT 0,   -- the "worth the stop" heart
    has_phone   INTEGER NOT NULL DEFAULT 0,
    osm_id      TEXT NOT NULL DEFAULT '',
    url         TEXT NOT NULL DEFAULT ''
);

-- The planner's actual query: exits on a corridor within a mile range.
CREATE INDEX IF NOT EXISTS idx_exits_hwy_mile ON exits (highway, milepost);
CREATE INDEX IF NOT EXISTS idx_places_exit ON places (highway, state, exit_number);
CREATE INDEX IF NOT EXISTS idx_places_category ON places (category, highway);

-- Which corridors are present, and whether a fetch is still in flight.
CREATE TABLE IF NOT EXISTS corpus (
    highway        TEXT PRIMARY KEY,
    exit_count     INTEGER NOT NULL DEFAULT 0,
    place_count    INTEGER NOT NULL DEFAULT 0,
    pages_expected INTEGER NOT NULL DEFAULT 0,
    pages_done     INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'pending',
    updated_at     TEXT NOT NULL
);
"""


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
    #: :meth:`ExitStore.add_exit` stamps ``datetime.now()`` itself so a re-import
    #: refreshes the row rather than duplicating it. Carrying the value on the
    #: dataclass is what lets a caller say how old the data actually is.
    imported_at: str = ""

    @property
    def key(self) -> str:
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


class ExitStore:
    """SQLite-backed local store for exits and their places.

    Reads never raise on missing data — an absent corridor returns an empty
    list, because "we do not have I-88 imported" is a normal state, not an
    error.  Writes go through a transaction and update the ``corpus`` counters
    so a partially-imported corridor is visibly partial.

    Thread-safe: a single connection guarded by a lock, matching the cache
    pattern used elsewhere in this codebase.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ExitStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- corpus bookkeeping -------------------------------------------------

    def corpus_status(self) -> dict[str, dict[str, Any]]:
        """State of every known corridor."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM corpus").fetchall()
        return {row["highway"]: dict(row) for row in rows}

    def have_corridor(self, highway: str) -> bool:
        """Is this corridor fully imported?

        ``pending`` and ``in_progress`` both answer False, so a caller that
        asks mid-import is told "not yet" rather than given a partial answer
        that looks complete.
        """
        canonical = normalise_highway(highway) or highway
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM corpus WHERE highway = ?", (canonical,)
            ).fetchone()
        return bool(row) and row["status"] == "complete"

    def missing_corridors(self, highways: Sequence[str]) -> list[str]:
        """Which of *highways* are not fully imported yet."""
        return [h for h in highways if not self.have_corridor(h)]

    # -- writes ------------------------------------------------------------

    def record_status(
        self,
        highway: str,
        *,
        status: str,
        pages_expected: int = 0,
        pages_done: int = 0,
    ) -> None:
        """Note a corridor's import state, so a resume knows where to start."""
        from datetime import datetime, timezone

        canonical = normalise_highway(highway) or highway
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO corpus (highway, pages_expected, pages_done,
                                    status, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(highway) DO UPDATE SET
                    pages_expected = excluded.pages_expected,
                    pages_done = excluded.pages_done,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    canonical,
                    int(pages_expected),
                    int(pages_done),
                    status,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._conn.commit()

    def add_exit(self, exit: Exit) -> None:
        """Insert or replace one exit and its places, atomically.

        Replace rather than merge: a place that closed since the last import
        must disappear, and accumulating rows across imports would report a
        restaurant that no longer exists as still being there.
        """
        key = exit.key

        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO exits (highway, state, exit_number, exit_key,
                                       milepost, url, slug, cross_streets,
                                       imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(exit_key) DO UPDATE SET
                        milepost = excluded.milepost,
                        url = excluded.url,
                        slug = excluded.slug,
                        cross_streets = excluded.cross_streets,
                        imported_at = excluded.imported_at
                    """,
                    (
                        exit.highway, exit.state, exit.exit_number, key,
                        exit.milepost, exit.url, exit.slug,
                        exit.cross_streets,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                self._conn.execute(
                    "DELETE FROM places WHERE exit_key = ?", (key,)
                )
                for place in exit.places:
                    self._conn.execute(
                        """
                        INSERT INTO places (highway, state, exit_number, exit_key,
                                            name, category, raw_category, subtype,
                                            distance_mi, at_exit, editorial,
                                            has_phone, osm_id, url)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            exit.highway, exit.state, exit.exit_number, key,
                            place.name, place.category, place.raw_category,
                            place.subtype, place.distance_mi,
                            int(place.at_exit), int(place.editorial),
                            int(place.has_phone), place.osm_id, place.url,
                        ),
                    )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise ExitDataError(f"could not store exit {key}: {exc}") from exc

    def recount_corridor(self, highway: str) -> tuple[int, int]:
        """Recompute and store the (exit, place) counts for one corridor."""
        canonical = normalise_highway(highway) or highway
        with self._lock:
            exits = self._conn.execute(
                "SELECT COUNT(*) FROM exits WHERE highway = ?", (canonical,)
            ).fetchone()[0]
            places = self._conn.execute(
                "SELECT COUNT(*) FROM places WHERE highway = ?", (canonical,)
            ).fetchone()[0]
            self._conn.execute(
                "UPDATE corpus SET exit_count = ?, place_count = ? WHERE highway = ?",
                (exits, places, canonical),
            )
            self._conn.commit()
        return exits, places

    # -- reads -------------------------------------------------------------

    def exits_between_mileposts(
        self,
        highway: str,
        low_mi: float,
        high_mi: float,
        *,
        state: str = "",
    ) -> list[Exit]:
        """Exits on *highway* between two mileposts.

        This is the planner's core query: given a route position, find the
        exits around it.  Milepost range is preferred over exit-number range
        because exit numbers are not monotonic along a road (``1B-C`` then
        ``84A`` then a service exit), whereas mileposts always increase.
        """
        canonical = normalise_highway(highway) or highway
        sql = "SELECT * FROM exits WHERE highway = ? AND milepost IS NOT NULL"
        params: list[Any] = [canonical]
        if state:
            # Compare case-insensitively.  The stored value is title-cased
            # ("New York"), while the caller may pass any casing; a plain
            # ``state = ?`` after lowercasing only the *query* silently matched
            # nothing.
            sql += " AND LOWER(state) = ?"
            params.append(state.strip().lower())
        sql += " AND milepost BETWEEN ? AND ? ORDER BY milepost"
        params.extend((float(low_mi), float(high_mi)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._exit_from_row(row, with_places=True) for row in rows]

    def exits_by_number(
        self,
        highway: str,
        exit_numbers: Sequence[str],
        *,
        state: str = "",
    ) -> list[Exit]:
        """Fetch specific exits by number — used when a route names one."""
        canonical = normalise_highway(highway) or highway
        wanted = [normalise_exit_number(n) for n in exit_numbers if str(n).strip()]
        if not wanted:
            return []
        placeholders = ",".join("?" * len(wanted))
        sql = (
            f"SELECT * FROM exits WHERE highway = ? AND exit_number IN ({placeholders})"
        )
        params: list[Any] = [canonical, *wanted]
        if state:
            # Case-insensitive, for the same reason as
            # exits_between_mileposts: the stored value is title-cased.
            sql += " AND LOWER(state) = ?"
            params.append(state.strip().lower())

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._exit_from_row(row, with_places=True) for row in rows]

    def find_corridor(self, highway: str) -> list[Exit]:
        """Every exit imported for one corridor, ordered by milepost."""
        canonical = normalise_highway(highway) or highway
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM exits WHERE highway = ?
                ORDER BY (milepost IS NULL), milepost, exit_number
                """,
                (canonical,),
            ).fetchall()
            return [self._exit_from_row(row, with_places=True) for row in rows]

    def search_places(
        self,
        name_contains: str,
        *,
        highway: str = "",
        category: str = "",
        limit: int = 50,
    ) -> list[tuple[str, ExitPlace]]:
        """Find places by name — the "do we like anywhere here?" query.

        Name matching rather than proximity, because the source publishes a
        place's *distance from the exit*, not coordinates.  So the shortlist
        has to be chosen by name/category first, and only the handful actually
        shown get geocoded for a detour figure.
        """
        sql = "SELECT * FROM places WHERE name LIKE ? ESCAPE '\\'"
        params: list[Any] = [f"%{_escape_like(name_contains)}%"]
        canonical = normalise_highway(highway) if highway else ""
        if canonical:
            sql += " AND highway = ?"
            params.append(canonical)
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY editorial DESC, at_exit DESC, distance_mi LIMIT ?"
        params.append(max(1, int(limit)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            (f"{r['highway'].upper()} exit {r['exit_number']}", self._place_from_row(r))
            for r in rows
        ]

    def _place_from_row(self, row: sqlite3.Row, *,
                     imported_at: str = "") -> ExitPlace:
        return ExitPlace(
            name=row["name"],
            category=row["category"],
            raw_category=row["raw_category"],
            subtype=row["subtype"],
            distance_mi=row["distance_mi"],
            at_exit=bool(row["at_exit"]),
            editorial=bool(row["editorial"]),
            has_phone=bool(row["has_phone"]),
            osm_id=row["osm_id"],
            url=row["url"],
            # Supplied by the caller from the parent exit's row: the ``places``
            # table has no timestamp column of its own, and the exit page is
            # fetched as a unit, so the exit's stamp is the place's stamp.
            imported_at=(imported_at
                         or (row["imported_at"]
                             if "imported_at" in row.keys() else "")),
        )

    def _exit_from_row(self, row: sqlite3.Row, *, with_places: bool) -> Exit:
        places: tuple[ExitPlace, ...] = ()
        # The exit's own timestamp, read first: it is the only place staleness
        # lives, because ``places`` has no ``imported_at`` column.  Deriving it
        # here rather than inferring it later at render time keeps "how old is
        # this venue" a fact read off a column, not a guess.
        stamp = row["imported_at"] if "imported_at" in row.keys() else ""
        if with_places:
            with self._lock:
                prows = self._conn.execute(
                    """
                    -- Most-useful first, in this order:
                    --   editorial ("worth the stop" -- the strongest signal the
                    --     source publishes, and the whole point of importing it)
                    --   at the exit (distance_mi IS NULL marks "at the exit")
                    --   nearest
                    --   name, for a stable order on ties
                    SELECT * FROM places WHERE exit_key = ?
                    ORDER BY editorial DESC,
                             at_exit DESC,
                             (distance_mi IS NULL),
                             distance_mi,
                             name
                    """,
                    (row["exit_key"],),
                ).fetchall()
            places = tuple(
                self._place_from_row(r, imported_at=stamp) for r in prows
            )
        return Exit(
            highway=row["highway"],
            state=row["state"],
            exit_number=row["exit_number"],
            milepost=row["milepost"],
            url=row["url"],
            slug=row["slug"],
            cross_streets=row["cross_streets"],
            places=places,
            imported_at=stamp,
        )


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards so a brand name containing ``%`` is literal."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_STORE: ExitStore | None = None
_STORE_LOCK = threading.Lock()


def get_store(path: str | Path | None = None) -> ExitStore:
    """Return the process-wide :class:`ExitStore`, creating it on first use.

    Mirrors :func:`src.llm.routing.get_service` and the other module-level
    accessors in this codebase.  The caveat recorded there applies equally: a
    value cached on this function is not invalidated by a later ``set_store``.
    """
    global _STORE
    with _STORE_LOCK:
        if _STORE is None or path is not None:
            if path is None:
                from src.config import AppConfig

                path = AppConfig.from_file().exits_db_path()
            _STORE = ExitStore(path)
        return _STORE


def set_store(store: ExitStore | None) -> None:
    """Replace the process-wide store.  Provided for tests."""
    global _STORE
    with _STORE_LOCK:
        _STORE = store