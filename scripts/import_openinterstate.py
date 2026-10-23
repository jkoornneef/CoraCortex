"""Import an OpenInterstate release into the interstate exit store.

The bulk corpus loader (plan §2, rollout step 1) — the pit-stop crawl it
originally replaced has been deleted at cutover; its polite per-exit
enrichment lives in ``src/llm/exit_enrichment.py``.

What it does, in order:

1. Verifies the release against its own ``checksums.txt`` (refuse to import
   a tampered/partial download), unless ``--skip-checksums`` (fixtures).
2. Streams ``corridor_exits.csv`` for the requested interstates, deriving
   per row: canonical highway, **state** (point-in-polygon against bundled
   geoBoundaries, plan D2), and coordinates.
3. Computes the **synthetic milepost** per directional corridor — cumulative
   haversine distance from the corridor's first exit, in miles — so
   ``exits_between_mileposts()`` keeps working (monotonic per corridor;
   not an official state milepost).
4. Stages ``exit_place_links.csv`` + ``places.csv`` in side tables, then
   assembles the real ``places`` rows with the field-verified **dedup rule**
   (same normalised name within 150 m of a better-ranked row at the same
   exit — the "Chipotle x8" fix) and the ``max_places_per_exit`` cap.
5. Loads ``reachability.csv`` wholesale (plan D3) and stamps ``corpus`` per
   interstate with release ids.

Local files only — no network, no rate limit.  A full run is minutes, not
the crawl's hours.

Usage::

    .\\.venv\\Scripts\\python.exe scripts\\import_openinterstate.py \\
        [--core-dir DIR] [--reachability-dir DIR] \\
        [--highway i-95 i-80] [--db data/interstates.db] ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# Running as ``python scripts/import_openinterstate.py`` puts scripts/, not
# the project root, on sys.path — the same fix import_exits relies on when
# it is invoked directly.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.llm.exits import (  # noqa: E402
    InterstateStore,
    normalise_category,
    normalise_highway,
)

log = logging.getLogger("import_openinterstate")

# Geometry columns are huge quoted JSON; the csv module refuses fields
# larger than 128 KiB by default.  Same limit the pit-stop sitemap work hit.
csv.field_size_limit(2**30)

#: Files this importer consumes, and therefore verifies first.
_REQUIRED = (
    "manifest.json",
    "csv/corridors.csv",
    "csv/corridor_exits.csv",
    "csv/places.csv",
    "csv/exit_place_links.csv",
)

_MILES_PER_M = 1.0 / 1609.344

#: A place counts as "at the exit" within this many metres of the ramp
#: node — the OpenInterstate equivalent of pit-stop's NULL-distance flag.
_AT_EXIT_M = 100.0

#: Dedup radius: same normalised name within this distance at one exit is
#: one place, not N (plan §2 step 4; field-verified as the urban inflation
#: pattern).  A genuinely distinct second brand location survives.
_DEDUP_M = 150.0

_HIGHWAY_RE = re.compile(r"^I-", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(core_dir: Path, required: Sequence[str] = _REQUIRED) -> dict[str, str]:
    """Verify the release's checksums.txt covers and matches *required* files.

    Returns the parsed checksum map.  Raises on any mismatch or missing
    entry: a partially-downloaded or edited release must not become the
    corpus quietly.
    """
    checksums_path = core_dir / "checksums.txt"
    if not checksums_path.is_file():
        raise SystemExit(f"missing {checksums_path} — not a complete release")
    table: dict[str, str] = {}
    # sha256sum format:  <64-hex><whitespace>[*]<path> — single or double
    # space, optional binary marker.
    line_re = re.compile(r"^([0-9a-fA-F]{64})[ \t]+\*?(.+)$")
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = line_re.match(line)
        if not m:
            raise SystemExit(f"malformed checksums.txt line: {line!r}")
        table[m.group(2).strip()] = m.group(1).lower()
    for rel in required:
        if rel not in table:
            raise SystemExit(f"checksums.txt does not cover {rel} — refusing to import")
        path = core_dir / rel
        if not path.is_file():
            raise SystemExit(f"missing {path} — extract the full release first")
        actual = sha256_file(path)
        if actual != table[rel]:
            raise SystemExit(
                f"checksum mismatch for {rel}\n  expected {table[rel]}\n  actual  {actual}"
            )
    log.info("checksums verified (%d required files)", len(required))
    return table


def load_manifest(core_dir: Path) -> dict[str, Any]:
    path = core_dir / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"missing {path} — not an extracted OpenInterstate release")
    return json.loads(path.read_text(encoding="utf-8"))


def discover_release(home: Path) -> Path | None:
    """Find an extracted release directory under *home*.

    Detected by contents (``manifest.json`` present), not by name — the
    review machine holds one under a folder literally named ``*.tar`` (plan
    §8.1).
    """
    if not home.is_dir():
        return None
    if (home / "manifest.json").is_file():
        return home
    for child in sorted(home.iterdir()):
        if child.is_dir() and (child / "manifest.json").is_file():
            # Prefer the csv-bearing tree if several exist.
            if (child / "csv" / "corridor_exits.csv").is_file():
                return child
    # One level deeper (the '<name>.tar/<release-id>' shape on this machine).
    for child in sorted(home.iterdir()):
        if child.is_dir():
            for grandchild in sorted(child.iterdir()):
                if grandchild.is_dir() and (
                    grandchild / "csv" / "corridor_exits.csv"
                ).is_file():
                    return grandchild
    return None


# ---------------------------------------------------------------------------
# State assignment (plan §2 / D2): point-in-polygon, import time only
# ---------------------------------------------------------------------------

@dataclass
class StatePolygon:
    name: str
    bbox: tuple[float, float, float, float]          # min_lon, min_lat, max_lon, max_lat
    rings: list[list[list[list[float]]]]             # polygons -> [exterior, hole...]
    center: tuple[float, float]

    def contains(self, lon: float, lat: float) -> bool:
        min_lon, min_lat, max_lon, max_lat = self.bbox
        if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
            return False
        for polygon in self.rings:
            if not polygon:
                continue
            if not _point_in_ring(lon, lat, polygon[0]):
                continue
            # inside exterior: reject if inside a hole
            if any(_point_in_ring(lon, lat, hole) for hole in polygon[1:]):
                return False
            return True
        return False


def _point_in_ring(lon: float, lat: float, ring: Sequence[Sequence[float]]) -> bool:
    """Even-odd ray cast. Ring is [[lon, lat], ...], closed or not."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def load_states(geojson_path: Path) -> list[StatePolygon]:
    """Load geoBoundaries ADM1 features (USA or CAN) into polygons."""
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    states: list[StatePolygon] = []
    for feature in data.get("features", []):
        props = feature.get("properties") or {}
        name = str(props.get("shapeName") or "").strip()
        geometry = feature.get("geometry") or {}
        gtype = geometry.get("type")
        coords = geometry.get("coordinates") or []
        if not name or not coords:
            continue
        if gtype == "Polygon":
            polygons = [coords]
        elif gtype == "MultiPolygon":
            polygons = coords
        else:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for polygon in polygons:
            for ring in polygon:
                for pt in ring:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
        if not xs:
            continue
        bbox = (min(xs), min(ys), max(xs), max(ys))
        center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        states.append(StatePolygon(name, bbox, polygons, center))
    if not states:
        raise SystemExit(f"no usable features in {geojson_path}")
    log.info("loaded %d state/province polygons from %s", len(states), geojson_path.name)
    return states


def state_for(lat: float, lon: float, states: Sequence[StatePolygon]) -> str:
    """State name containing the point; nearest polygon center as fallback.

    The fallback covers coastal ramp nodes snapped just outside a simplified
    polygon — a state is better than an empty string for the pit-stop
    enrichment URL slug (plan §2), and the polygon error for our purposes
    (labelling, not legal boundaries) is harmless.
    """
    for state in states:
        if state.contains(lon, lat):
            return state.name
    best = min(
        states,
        key=lambda s: (s.center[0] - lon) ** 2 + (s.center[1] - lat) ** 2,
    )
    return best.name


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle metres between two WGS84 points."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _parse_point_geojson(raw: str) -> tuple[float | None, float | None]:
    """GeoJSON Point text -> (lat, lon). Returns (None, None) on any failure."""
    try:
        obj = json.loads(raw)
        coords = obj.get("coordinates") or []
        if len(coords) >= 2:
            return float(coords[1]), float(coords[0])
    except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
        pass
    return None, None


def _norm_name(name: str) -> str:
    """Dedup key: casefolded, whitespace-collapsed place name."""
    return " ".join(str(name or "").split()).casefold()


# ---------------------------------------------------------------------------
# Import phases
# ---------------------------------------------------------------------------

@dataclass
class ExitRow:
    exit_id: str
    highway: str
    direction_code: str
    corridor_id: int
    sequence_index: int
    exit_number: str
    exit_name: str
    lat: float
    lon: float
    state: str = ""
    milepost: float | None = None


@dataclass
class ImportStats:
    corridors: int = 0
    exits: int = 0
    links: int = 0
    places_written: int = 0
    links_dropped_dedup: int = 0
    links_dropped_cap: int = 0
    reachability: int = 0
    highways: list[str] = field(default_factory=list)


def load_corridor_index(core_dir: Path, wanted: set[str] | None) -> dict[int, tuple[str, str]]:
    """corridor_id -> (canonical highway, direction_code), interstates only.

    *wanted* is a set of canonical keys ('i-95'); ``None`` means all.
    Non-interstate names are excluded by the ``^I-`` test — US routes are out
    of scope for this corpus (user decision, plan §2).
    """
    index: dict[int, tuple[str, str]] = {}
    with (core_dir / "csv" / "corridors.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("interstate_name") or "").strip()
            if not _HIGHWAY_RE.match(name):
                continue
            highway = normalise_highway(name) or name.lower()
            if wanted is not None and highway not in wanted:
                continue
            index[int(row["corridor_id"])] = (highway, row.get("direction_code") or "")
    if not index:
        raise SystemExit("no matching interstate corridors in the release")
    return index


def read_exits(
    core_dir: Path,
    corridors: dict[int, tuple[str, str]],
    states: Sequence[StatePolygon],
) -> list[ExitRow]:
    """Stream corridor_exits.csv into ExitRows with state assigned."""
    rows: list[ExitRow] = []
    unknown_state = 0
    with (core_dir / "csv" / "corridor_exits.csv").open(newline="", encoding="utf-8") as fh:
        for i, rec in enumerate(csv.DictReader(fh), 1):
            corridor_id = int(rec["corridor_id"])
            if corridor_id not in corridors:
                continue
            highway, direction = corridors[corridor_id]
            # The exit row itself carries interstate_name/direction_code; the
            # corridor index is authoritative for the highway canonical form.
            lat = float(rec["lat"])
            lon = float(rec["lon"])
            state = state_for(lat, lon, states)
            if not state:
                unknown_state += 1
            rows.append(
                ExitRow(
                    exit_id=rec["exit_id"],
                    highway=highway,
                    direction_code=rec.get("direction_code") or direction,
                    corridor_id=corridor_id,
                    sequence_index=int(rec["sequence_index"]),
                    exit_number=(rec.get("exit_number") or "").strip(),
                    exit_name=(rec.get("exit_name") or "").strip(),
                    lat=lat,
                    lon=lon,
                    state=state,
                )
            )
            if i % 25_000 == 0:
                log.info("corridor_exits: %d rows scanned (%d kept)", i, len(rows))
    if unknown_state:
        log.warning("%d exits fell outside every polygon and took nearest-state", unknown_state)
    return rows


def assign_mileposts(exits: list[ExitRow]) -> None:
    """Synthetic milepost per directional corridor, in miles (plan §2).

    Sorted by ``sequence_index``; running great-circle distance between
    consecutive exits. Monotonic within a corridor — the property the range
    queries rely on — and close enough to road distance for stop placement.
    """
    by_corridor: dict[int, list[ExitRow]] = {}
    for row in exits:
        by_corridor.setdefault(row.corridor_id, []).append(row)
    for members in by_corridor.values():
        members.sort(key=lambda r: r.sequence_index)
        cumulative = 0.0
        prev: ExitRow | None = None
        for row in members:
            if prev is not None:
                cumulative += haversine_m(prev.lat, prev.lon, row.lat, row.lon)
            row.milepost = cumulative * _MILES_PER_M
            prev = row


def stage_links(core_dir: Path, store: InterstateStore, exit_ids: set[str]) -> int:
    """Copy exit_place_links.csv rows for imported exits into staging."""
    kept = 0
    conn = store._conn  # staging is importer-internal; same connection
    conn.execute(
        "CREATE TABLE IF NOT EXISTS staging_links ("
        " exit_id TEXT NOT NULL, place_id TEXT NOT NULL, "
        " category TEXT NOT NULL, distance_m REAL, rank INTEGER)"
    )
    batch: list[tuple[Any, ...]] = []
    with (core_dir / "csv" / "exit_place_links.csv").open(newline="", encoding="utf-8") as fh:
        for i, rec in enumerate(csv.DictReader(fh), 1):
            if rec["exit_id"] not in exit_ids:
                continue
            batch.append(
                (
                    rec["exit_id"],
                    rec["place_id"],
                    rec.get("category") or "",
                    float(rec["distance_m"]) if rec.get("distance_m") else None,
                    int(rec["rank"]) if rec.get("rank") else None,
                )
            )
            kept += 1
            if len(batch) >= 10_000:
                conn.executemany(
                    "INSERT INTO staging_links VALUES (?,?,?,?,?)", batch
                )
                batch.clear()
            if i % 100_000 == 0:
                log.info("exit_place_links: %d rows scanned", i)
    if batch:
        conn.executemany("INSERT INTO staging_links VALUES (?,?,?,?,?)", batch)
    conn.commit()
    log.info("staged %d exit-place links", kept)
    return kept


def stage_places(core_dir: Path, store: InterstateStore) -> int:
    """Copy places.csv (all rows — only ~133k) into staging."""
    conn = store._conn
    conn.execute(
        "CREATE TABLE IF NOT EXISTS staging_places ("
        " place_id TEXT PRIMARY KEY, name TEXT NOT NULL, "
        " display_name TEXT NOT NULL, brand TEXT NOT NULL, "
        " lat REAL, lon REAL, raw_category TEXT NOT NULL)"
    )
    batch: list[tuple[Any, ...]] = []
    with (core_dir / "csv" / "places.csv").open(newline="", encoding="utf-8") as fh:
        for i, rec in enumerate(csv.DictReader(fh), 1):
            lat, lon = _parse_point_geojson(rec.get("geometry_geojson") or "")
            batch.append(
                (
                    rec["place_id"],
                    rec.get("name") or "",
                    rec.get("display_name") or "",
                    rec.get("brand") or "",
                    lat,
                    lon,
                    rec.get("category") or "",
                )
            )
            if len(batch) >= 10_000:
                conn.executemany("INSERT OR REPLACE INTO staging_places VALUES (?,?,?,?,?,?,?)", batch)
                batch.clear()
            if i % 50_000 == 0:
                log.info("places: %d rows scanned", i)
    if batch:
        conn.executemany("INSERT OR REPLACE INTO staging_places VALUES (?,?,?,?,?,?,?)", batch)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM staging_places").fetchone()[0]
    log.info("staged %d places", count)
    return count


def assemble_places(
    store: InterstateStore,
    *,
    max_places_per_exit: int,
    stats: ImportStats,
) -> None:
    """Join staged links+places into the real ``places`` table, dedup + cap.

    Dedup (field-verified): within one exit, rows sharing a normalised name
    **and canonical category** within ``_DEDUP_M`` of the best-ranked
    survivor are one place. Sorted by rank first so the survivor is the
    closest-ranked instance — the JAX "Chipotle x8" row collapses to one,
    two genuinely distinct branches a kilometre apart both survive, and a
    park plus a restaurant that happen to share a name stay separate rows.
    """
    conn = store._conn
    cursor = conn.execute(
        """
        SELECT l.exit_id, l.place_id, l.category, l.distance_m, l.rank,
               p.name, p.display_name, p.brand, p.lat, p.lon, p.raw_category
        FROM staging_links l
        JOIN staging_places p ON p.place_id = l.place_id
        ORDER BY l.exit_id, (l.rank IS NULL), l.rank, l.distance_m
        """
    )
    insert = (
        "INSERT INTO places (exit_id, place_id, source, name, category, "
        "raw_category, subtype, brand, lat, lon, distance_m, rank, at_exit, "
        "editorial, has_phone, osm_id, url) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    )
    batch: list[tuple[Any, ...]] = []
    current_exit: str | None = None
    # key: (normalised name, canonical category) -> [(lat, lon), ...]
    kept_names: dict[tuple[str, str], list[tuple[float, float]]] = {}
    kept_for_exit = 0

    def flush_exit() -> None:
        nonlocal kept_for_exit
        if batch:
            conn.executemany(insert, batch)
            batch.clear()
        stats.places_written += kept_for_exit
        kept_for_exit = 0

    for rec in cursor:
        exit_id, place_id, raw_cat, dist_m, rank, name, display, brand, lat, lon, link_raw_cat = rec
        if exit_id != current_exit:
            flush_exit()
            current_exit = exit_id
            kept_names = {}
            kept_for_exit = 0
        if kept_for_exit >= max_places_per_exit:
            stats.links_dropped_cap += 1
            continue
        label = display or name
        raw_category = link_raw_cat or raw_cat or ""
        category = normalise_category(raw_category)
        norm = _norm_name(label)
        dedup_key = (norm, category)
        if norm and lat is not None and lon is not None:
            dup = False
            for kept_lat, kept_lon in kept_names.get(dedup_key, ()):
                if haversine_m(lat, lon, kept_lat, kept_lon) <= _DEDUP_M:
                    dup = True
                    break
            if dup:
                stats.links_dropped_dedup += 1
                continue
            kept_names.setdefault(dedup_key, []).append((lat, lon))
        elif norm:
            # No coordinates: name+category-only dedup (weaker, but better
            # than keeping identical rows we cannot spatially separate).
            if dedup_key in kept_names:
                stats.links_dropped_dedup += 1
                continue
            kept_names.setdefault(dedup_key, [])
        batch.append(
            (
                exit_id,
                place_id,
                "openinterstate",
                label or name or place_id,
                category,
                raw_category,
                "",
                brand or "",
                lat,
                lon,
                dist_m,
                rank,
                1 if (dist_m is not None and dist_m <= _AT_EXIT_M) else 0,
                0,       # editorial — pit-stop only
                0,       # has_phone — pit-stop only
                place_id,
                "",      # url — no per-exit page; ODbL attribution instead
            )
        )
        kept_for_exit += 1
        stats.links += 1
    flush_exit()
    conn.commit()
    log.info(
        "places written: %d (dedup dropped %d, cap dropped %d)",
        stats.places_written, stats.links_dropped_dedup, stats.links_dropped_cap,
    )


def load_reachability(store: InterstateStore, reachability_dir: Path) -> int:
    """Bulk-load reachability.csv; keep only rows for imported exits (D3)."""
    path = reachability_dir / "reachability.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    conn = store._conn
    batch: list[tuple[Any, ...]] = []
    kept = 0

    def _int(value: str) -> int | None:
        value = (value or "").strip()
        return int(value) if value else None

    def _num(value: str) -> float | None:
        value = (value or "").strip()
        return float(value) if value else None

    with path.open(newline="", encoding="utf-8") as fh:
        for i, rec in enumerate(csv.DictReader(fh), 1):
            batch.append(
                (
                    rec["exit_id"],
                    rec["place_id"],
                    _int(rec.get("route_distance_m", "")),
                    _int(rec.get("route_duration_s", "")),
                    1 if (rec.get("reachable") or "").strip() == "t" else 0,
                    _num(rec.get("reachability_score", "")),
                    _num(rec.get("reachability_confidence", "")),
                )
            )
            if len(batch) >= 10_000:
                conn.executemany(
                    "INSERT OR REPLACE INTO reachability VALUES (?,?,?,?,?,?,?)",
                    batch,
                )
                batch.clear()
            if i % 100_000 == 0:
                log.info("reachability: %d rows scanned", i)
    if batch:
        conn.executemany(
            "INSERT OR REPLACE INTO reachability VALUES (?,?,?,?,?,?,?)", batch
        )
    # Only imported exits keep their scores (reachability covers the whole
    # country; we may have imported a subset via --highway).
    orphan = conn.execute(
        "DELETE FROM reachability WHERE exit_id NOT IN (SELECT exit_id FROM exits)"
    ).rowcount
    conn.commit()
    kept = conn.execute("SELECT COUNT(*) FROM reachability").fetchone()[0]
    log.info("reachability rows: %d kept (%d removed as unimported)", kept, orphan)
    return kept


def drop_staging(store: InterstateStore) -> None:
    conn = store._conn
    conn.execute("DROP TABLE IF EXISTS staging_links")
    conn.execute("DROP TABLE IF EXISTS staging_places")
    conn.commit()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def import_release(
    *,
    core_dir: Path,
    db_path: Path,
    geo_path: Path,
    reachability_dir: Path | None = None,
    highways: set[str] | None = None,
    max_places_per_exit: int = 120,
    skip_checksums: bool = False,
) -> ImportStats:
    """Run the whole pipeline into *db_path*. Idempotent per highway."""
    core_dir = Path(core_dir)
    stats = ImportStats()
    manifest = load_manifest(core_dir)
    release_id = str(manifest.get("release_id") or core_dir.name)
    if not skip_checksums:
        verify_checksums(core_dir)
    else:
        log.warning("checksum verification skipped (--skip-checksums)")

    states = load_states(Path(geo_path))
    corridors = load_corridor_index(core_dir, highways)
    exits = read_exits(core_dir, corridors, states)
    assign_mileposts(exits)
    if not exits:
        raise SystemExit("no exits matched the requested highways")

    exit_ids = {row.exit_id for row in exits}
    highway_set = sorted({row.highway for row in exits})
    corridor_counts: dict[str, int] = {}
    for highway, _direction in corridors.values():
        corridor_counts[highway] = corridor_counts.get(highway, 0) + 1

    store = InterstateStore(db_path)
    try:
        conn = store._conn
        # Idempotent replace: re-importing a highway swaps it wholesale.
        for highway in highway_set:
            conn.execute(
                "DELETE FROM places WHERE exit_id IN "
                "(SELECT exit_id FROM exits WHERE highway = ?)",
                (highway,),
            )
            conn.execute("DELETE FROM exits WHERE highway = ?", (highway,))
            conn.execute("DELETE FROM corpus WHERE highway = ?", (highway,))
        conn.commit()

        now = _iso_now()
        conn.executemany(
            "INSERT INTO exits (exit_id, corridor_id, highway, direction_code, "
            "sequence_index, exit_number, exit_name, lat, lon, state, milepost, "
            "imported_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r.exit_id, r.corridor_id, r.highway, r.direction_code,
                    r.sequence_index, r.exit_number, r.exit_name, r.lat, r.lon,
                    r.state, r.milepost, now,
                )
                for r in exits
            ],
        )
        conn.commit()
        stats.exits = len(exits)
        log.info("inserted %d exits across %d interstates", stats.exits, len(highway_set))

        # Staged count is logged inside stage_links; stats.links is filled by
        # assemble_places (rows that survived dedup + cap).
        stage_links(core_dir, store, exit_ids)
        stage_places(core_dir, store)
        assemble_places(store, max_places_per_exit=max_places_per_exit, stats=stats)

        score_id = ""
        if reachability_dir is not None:
            reachability_dir = Path(reachability_dir)
            score_id = _score_id(reachability_dir)
            stats.reachability = load_reachability(store, reachability_dir)

        for highway in highway_set:
            exit_count = conn.execute(
                "SELECT COUNT(*) FROM exits WHERE highway = ?", (highway,)
            ).fetchone()[0]
            place_count = conn.execute(
                "SELECT COUNT(*) FROM places p JOIN exits e ON e.exit_id = p.exit_id "
                "WHERE e.highway = ?",
                (highway,),
            ).fetchone()[0]
            store.record_status(
                highway,
                status="complete",
                corridors=corridor_counts.get(highway, 0),
                exits=exit_count,
                places=place_count,
                release_id=release_id,
                score_id=score_id,
            )
        stats.corridors = len(corridors)
        stats.highways = highway_set
        drop_staging(store)
    finally:
        store.close()

    log.info(
        "import complete: %d interstates, %d exits, %d places, %d reachability rows",
        len(highway_set), stats.exits, stats.places_written, stats.reachability,
    )
    return stats


def _iso_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _score_id(reachability_dir: Path) -> str:
    """Score release id from the directory name, datapackage as fallback.

    The folder is authoritative: the shipped datapackage.json on this
    release still carried a stale ``version`` (score-20260326-…) while the
    release itself is score-20260715-1351876. Pattern-matches the
    ``score-<digits>-<hash>`` tag anywhere in the folder name so both
    ``score-20260715-1351876`` and
    ``openinterstate-reachability-score-20260715-1351876`` work.
    """
    m = re.search(r"(score-\d{8}-\w+)", reachability_dir.name)
    if m:
        return m.group(1)
    pkg = reachability_dir / "datapackage.json"
    if pkg.is_file():
        try:
            return str(json.loads(pkg.read_text(encoding="utf-8")).get("version") or "")
        except (ValueError, OSError):
            pass
    return ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.config import AppConfig

    exits_cfg = AppConfig.from_file().exits
    home = Path(exits_cfg.openinterstate_home)

    parser = argparse.ArgumentParser(
        description="Import an OpenInterstate release into the interstate exit store."
    )
    parser.add_argument(
        "--core-dir",
        type=Path,
        default=None,
        help="Extracted core release (dir containing manifest.json). "
             "Default: discover under exits.openinterstate_home.",
    )
    parser.add_argument(
        "--reachability-dir",
        type=Path,
        default=None,
        help="Directory holding reachability.csv (score release). "
             "Default: discover under exits.openinterstate_home; omit to skip.",
    )
    parser.add_argument(
        "--highway", nargs="+", default=None,
        help="Canonical or human spellings to import (i-95 I-95 'interstate 95'). "
             "Default: every interstate in the release.",
    )
    parser.add_argument(
        "--db", type=Path, default=Path(exits_cfg.data_file),
        help=f"Target SQLite file (default: {exits_cfg.data_file})",
    )
    parser.add_argument(
        "--geo",
        type=Path,
        default=_ROOT / "data" / "geo" / "geoBoundaries-USA-ADM1_simplified.geojson",
        help="State boundary GeoJSON for state assignment (plan D2).",
    )
    parser.add_argument(
        "--max-places-per-exit", type=int,
        default=exits_cfg.max_places_per_exit,
        help="Cap per exit after dedup (default: exits.max_places_per_exit).",
    )
    parser.add_argument(
        "--skip-checksums", action="store_true",
        help="Skip checksum verification (fixture directories only).",
    )
    args = parser.parse_args(argv)

    core_dir = args.core_dir
    if core_dir is None:
        found = discover_release(home)
        if found is None:
            raise SystemExit(
                f"no extracted release under {home}/ — download "
                "openinterstate-release-<id>.tar.gz from openinterstate.org "
                "(or openinterstate.org/releases/) and drop it there"
            )
        core_dir = found
    core_dir = Path(core_dir)
    log.info("core release: %s", core_dir)

    reach_dir = args.reachability_dir
    if reach_dir is None and args.core_dir is None:
        reach_dir = _discover_reachability(home)
    if reach_dir is not None:
        log.info("reachability: %s", reach_dir)

    wanted: set[str] | None = None
    if args.highway:
        wanted = set()
        for raw in args.highway:
            canonical = normalise_highway(raw)
            if canonical:
                wanted.add(canonical)
            else:
                log.warning("unrecognised highway %r — skipped", raw)
        if not wanted:
            raise SystemExit("no recognisable --highway values")

    import_release(
        core_dir=core_dir,
        db_path=Path(args.db),
        geo_path=Path(args.geo),
        reachability_dir=Path(reach_dir) if reach_dir else None,
        highways=wanted,
        max_places_per_exit=args.max_places_per_exit,
        skip_checksums=args.skip_checksums,
    )
    return 0


def _discover_reachability(home: Path) -> Path | None:
    if not home.is_dir():
        return None
    for child in sorted(home.rglob("reachability.csv")):
        return child.parent
    return None


if __name__ == "__main__":
    raise SystemExit(main())
