"""Shared fixture: a tiny OpenInterstate-shaped release on disk.

Used by ``test_import_openinterstate`` and ``test_interstate_store``. The
fixture mirrors the real release's layout and column sets exactly — if the
real CSVs gain a column, add it here too.

Layout (under ``root``)::

    release-test-1/
        manifest.json
        checksums.txt          (real sha256 of the five required files)
        csv/corridors.csv
        csv/corridor_exits.csv
        csv/places.csv
        csv/exit_place_links.csv
    score-20260715-test/
        reachability.csv
    states.geojson             (two rectangles: TestNorth, TestSouth)

Geometry: TestNorth = lon -85..-79, lat 35..36; TestSouth = lat 34..35
(same lon span). Every fixture exit falls inside one of them — except a
deliberately off-polygon point used to exercise nearest-state fallback.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST = {"release_id": "release-test-1", "release_date": "2026-07-13"}

CORRIDORS_HEADER = (
    "corridor_id,interstate_name,direction_code,direction_label,"
    "geometry_geojson,edge_count\n"
)
CORRIDORS_ROWS = [
    "1,I-95,north,Northbound,{},0\n",
    "2,I-95,south,Southbound,{},0\n",
    "3,US-1,north,Northbound,{},0\n",       # excluded: not an interstate
    "4,I-75,south,Southbound,{},0\n",       # excluded by --highway i-95
    "5,I-35E,south,Southbound,{},0\n",      # suffixed: kept as 'i-35e' when wanted
    "6,I-65,south,Southbound,{},0\n",       # shares node sh1 with I-75
]

EXITS_HEADER = (
    "exit_id,corridor_id,interstate_name,direction_code,sequence_index,"
    "exit_number,exit_name,lat,lon,geometry_geojson\n"
)
EXITS_ROWS = [
    # I-95 north (TestNorth): mileposts ~0, ~27.6, ~55.2 mi
    "n1,1,I-95,north,0,1,Ramp A,35.90,-79.50,{}\n",
    "n2,1,I-95,north,1,2,Ramp B,35.50,-79.50,{}\n",
    "n3,1,I-95,north,2,3,Ramp C,35.10,-79.50,{}\n",
    # I-95 south (TestSouth)
    "s1,2,I-95,south,0,1,Off 1,34.90,-79.50,{}\n",
    "s2,2,I-95,south,1,2,Off 2,34.50,-79.50,{}\n",
    # US-1 row: corridor 3 is filtered out before exits are read, so this
    # row never lands regardless.
    "u1,3,US-1,north,0,1,US Stop,35.60,-79.50,{}\n",
    # I-75 south: present in the release, absent after --highway i-95
    "g1,4,I-75,south,0,10,Ga Exit,35.40,-84.50,{}\n",
    # Shared node: the SAME ramp id belongs to two corridors (the release
    # does this everywhere — 95k rows over 42.8k nodes). Identity must be
    # (exit_id, corridor_id).
    "sh1,4,I-75,south,1,11,Shared 75,35.41,-84.51,{}\n",
    "sh1,6,I-65,south,0,1,Shared 65,35.41,-84.51,{}\n",
]

PLACES_HEADER = "place_id,category,name,display_name,brand,geometry_geojson\n"
PLACES_ROWS = [
    # Same name ~70 m apart -> dedup keeps the better-ranked one.
    'p1,food,Chain Diner,Chain Diner,,"{""type"":""Point"",""coordinates"":[-79.51,35.890]}"\n',
    'p2,food,Chain Diner,Chain Diner,,"{""type"":""Point"",""coordinates"":[-79.5105,35.8905]}"\n',
    # Same name ~4 km apart -> distinct branch, both survive.
    'p3,food,Chain Diner,Chain Diner,,"{""type"":""Point"",""coordinates"":[-79.50,35.850]}"\n',
    'p4,restArea,Welcome Rest,Welcome Rest,,"{""type"":""Point"",""coordinates"":[-79.50,35.880]}"\n',
    'p5,gas,Fuel Stop,Fuel Stop,Shell,"{""type"":""Point"",""coordinates"":[-79.505,35.885]}"\n',
    'p6,park,Loop Park,Loop Park,,"{""type"":""Point"",""coordinates"":[-79.50,35.870]}"\n',
    # Same NAME as p6, ~55 m away, DIFFERENT category: must survive dedup.
    'p7,food,Loop Park,Loop Park,,"{""type"":""Point"",""coordinates"":[-79.5005,35.8705]}"\n',
]

LINKS_HEADER = "exit_id,place_id,category,distance_m,rank\n"
LINKS_ROWS = [
    "n1,p1,food,120,2\n",
    "n1,p2,food,130,3\n",   # dup of p1 -> dropped
    "n1,p3,food,900,5\n",
    "n1,p4,restArea,50,1\n",
    "n1,p5,gas,60,4\n",
    "n1,p6,park,300,6\n",
    "n1,p7,food,310,7\n",
    "n2,p1,food,200,1\n",
    "s1,p1,food,150,1\n",
    "g1,p1,food,100,1\n",   # I-75 exit: gone after --highway filter
]

REACH_HEADER = (
    "exit_id,place_id,route_distance_m,route_duration_s,reachable,"
    "reachability_score,reachability_confidence,provider,"
    "provider_dataset_version,updated_at\n"
)
REACH_ROWS = [
    # scored pair
    "n1,p1,150,120,t,55.0,0.9,osrm,,2026-07-15 18:31:59+00\n",
    # measured unreachable pair: reachable=f, duration empty (schema rule)
    "n1,p4,60,,f,,,osrm,,2026-07-15 18:31:59+00\n",
    # orphan exit: must be removed at import
    "zz999,p1,10,10,t,50.0,0.9,osrm,,2026-07-15 18:31:59+00\n",
]

STATES = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"shapeName": "TestNorth", "shapeISO": "XX-TN"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[-85, 35], [-79, 35], [-79, 36], [-85, 36], [-85, 35]]
                ],
            },
        },
        {
            "type": "Feature",
            "properties": {"shapeName": "TestSouth", "shapeISO": "XX-TS"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[-85, 34], [-79, 34], [-79, 35], [-85, 35], [-85, 34]]
                ],
            },
        },
    ],
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_release(root: Path, *, extra_links: int = 0) -> dict[str, Path]:
    """Materialise the fixture under *root*; returns the paths tests need."""
    core = root / "release-test-1"
    reach = root / "score-20260715-test"
    _write(core / "manifest.json", json.dumps(MANIFEST, indent=2))
    _write(core / "csv" / "corridors.csv", CORRIDORS_HEADER + "".join(CORRIDORS_ROWS))
    _write(core / "csv" / "corridor_exits.csv", EXITS_HEADER + "".join(EXITS_ROWS))
    _write(core / "csv" / "places.csv", PLACES_HEADER + "".join(PLACES_ROWS))

    links = list(LINKS_ROWS)
    places = list(PLACES_ROWS)
    if extra_links:
        # Generated bulk for the per-exit cap test, all attached to n1.
        for i in range(extra_links):
            pid = f"x{i}"
            places.append(
                f'{pid},food,Extra {i},Extra {i},,'
                '"{""type"":""Point"",""coordinates"":[-79.52,35.88]}"\n'
            )
            links.append(f"n1,{pid},food,{400 + i},100\n")
    _write(core / "csv" / "places.csv", PLACES_HEADER + "".join(places))
    _write(core / "csv" / "exit_place_links.csv", LINKS_HEADER + "".join(links))

    # Real checksums over the five files the importer verifies.
    lines = []
    for rel in (
        "manifest.json",
        "csv/corridors.csv",
        "csv/corridor_exits.csv",
        "csv/places.csv",
        "csv/exit_place_links.csv",
    ):
        digest = hashlib.sha256((core / rel).read_bytes()).hexdigest()
        lines.append(f"{digest} {rel}\n")
    _write(core / "checksums.txt", "".join(lines))

    _write(reach / "reachability.csv", REACH_HEADER + "".join(REACH_ROWS))
    states_path = root / "states.geojson"
    states_path.write_text(json.dumps(STATES), encoding="utf-8")

    return {"core": core, "reach": reach, "geo": states_path, "root": root}


def corrupt(core: Path, rel: str = "csv/places.csv") -> None:
    """Flip one byte so checksum verification must fail."""
    path = core / rel
    data = bytearray(path.read_bytes())
    data[-2] = ord("X") if data[-2] != ord("X") else ord("Y")
    path.write_bytes(bytes(data))


def rechecksum(core: Path) -> None:
    """Regenerate checksums.txt over the five required files.

    Used after editing a fixture file in place (e.g. ageing the manifest) —
    a real newer release ships manifest + checksums that agree, so a test
    that mutates one must keep them consistent.
    """
    lines = []
    for rel in (
        "manifest.json",
        "csv/corridors.csv",
        "csv/corridor_exits.csv",
        "csv/places.csv",
        "csv/exit_place_links.csv",
    ):
        digest = hashlib.sha256((core / rel).read_bytes()).hexdigest()
        lines.append(f"{digest} {rel}\n")
    _write(core / "checksums.txt", "".join(lines))
