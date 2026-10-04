"""Capture real provider payloads as offline test fixtures.

Why this exists
---------------
The routing and geocoding unit tests run against :class:`StubProvider`, which
means they prove *our parsing and arithmetic* but say nothing about whether the
provider still returns the shape we expect.  That gap is exactly where a
schema surprise would land — silently, in CI, only once a human wires it up.

So this script talks to the **live** providers once and writes the raw JSON to
``tests/fixtures/providers/``.  Those files then become the input to a replay
test that runs offline forever after: real provider output in, our parser, real
assertions.  The best of both — real fidelity, deterministic tests.

It is deliberately NOT part of the test suite.  Running it hits the network,
which the suite must never do, and Nominatim's public instance asks for at
most one request per second (see its usage policy).

Usage
-----
    .\\.venv\\Scripts\\python.exe scripts\\capture_provider_payloads.py
    .\\.venv\\Scripts\\python.exe scripts\\capture_provider_payloads.py --only osrm
    .\\.venv\\Scripts\\python.exe scripts\\capture_provider_payloads.py --list

Fixtures are committed.  Re-run this only when you want to check whether a
provider has drifted; then ``git diff tests/fixtures/providers`` tells you
exactly what changed upstream.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Repo root, so the script works regardless of the caller's cwd.
ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "providers"
MANIFEST = FIXTURE_DIR / "manifest.json"

# Identifies us to Nominatim, as their usage policy requires.
USER_AGENT = "CoraCortex/1.0 (road-trip planner; +https://github.com/coracortex)"

OSRM_BASE = "https://router.project-osrm.org"
NOMINATIM_BASE = "https://nominatim.openstreetmap.org"

# Nominatim allows one request per second on the public instance.  This is a
# usage-policy requirement, not tuning.
NOMINATIM_MIN_INTERVAL_S = 1.0


def _slug(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in text]
    return "".join(keep).strip("-").replace("--", "-")


def _write(name: str, request: dict[str, Any], payload: Any) -> Path:
    """Persist one payload, returning its path."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURE_DIR / f"{name}.json"
    record = {
        "_request": request,
        "_captured_at": datetime.now(timezone.utc).isoformat(),
        "_payload": payload,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _trim_route(payload: dict) -> dict:
    """Strip a route down to what we actually parse, and no more.

    Measured on a real I-95 response: 1.4 MB total, of which the ``steps`` we
    *do* read are only 172 KB.  The rest is ``intersections`` (a large
    per-junction array we never look at) and dense per-step polyline points.
    Committing that verbatim would make the fixtures slow to load and slow to
    diff, for no added coverage.

    Two things learned by measuring rather than assuming:

    * **There is no leg-level geometry when ``overview=false``.**  The polyline
      lives on each *step* instead.  An earlier version of this function
      looked for ``leg["geometry"]``, found nothing, and produced ``pts=0`` --
      which reads like a provider fault rather than a bug in the trimmer.
    * **Geometry is thinned, not dropped.**  The route cursor interpolates
      along these points, so removing them entirely would stop the fixture
      from exercising ``point_at()`` at all.  Keeping every Nth point preserves
      the shape while cutting the size by orders of magnitude.

    Fields are *removed* rather than blanked, so a parser that starts reading
    one by mistake fails loudly on a missing key instead of quietly seeing
    ``None``.
    """
    routes = payload.get("routes")
    if not isinstance(routes, list):
        return payload

    # Exactly the keys OsrmProvider._parse_one reads.
    keep_step = {
        "distance", "duration", "name", "ref", "exits", "geometry", "maneuver",
    }

    def _thin(coords: list, keep: int = 8) -> list:
        """Keep roughly *keep* points, always including the first and last."""
        if len(coords) <= keep:
            return coords
        stride = max(1, len(coords) // keep)
        thinned = coords[::stride]
        if thinned[-1] != coords[-1]:
            thinned.append(coords[-1])
        return thinned

    trimmed = dict(payload)
    new_routes = []
    for route in routes:
        if not isinstance(route, dict):
            new_routes.append(route)
            continue
        route = dict(route)
        legs = route.get("legs")
        if isinstance(legs, list):
            new_legs = []
            for leg in legs:
                if not isinstance(leg, dict):
                    new_legs.append(leg)
                    continue
                leg = dict(leg)
                steps = leg.get("steps")
                if isinstance(steps, list):
                    new_steps = []
                    for step in steps:
                        if not isinstance(step, dict):
                            new_steps.append(step)
                            continue
                        step = {k: v for k, v in step.items() if k in keep_step}
                        geom = step.get("geometry")
                        if isinstance(geom, dict) and isinstance(
                            geom.get("coordinates"), list
                        ):
                            step["geometry"] = {
                                "type": geom.get("type", "LineString"),
                                "coordinates": _thin(geom["coordinates"]),
                            }
                        new_steps.append(step)
                    leg["steps"] = new_steps
                new_legs.append(leg)
            route["legs"] = new_legs
        new_routes.append(route)
    trimmed["routes"] = new_routes
    return trimmed


# --------------------------------------------------------------------------
# Cases — real trips, chosen to cover the shapes we care about
# --------------------------------------------------------------------------

# name, query, coordinates (lat, lon) — each an interstate or notable corridor.
OSRM_CASES: list[tuple[str, str, tuple, tuple]] = [
    ("i95_md_to_ga", "I-95 Maryland to Georgia",
     (39.2904, -76.6122), (32.0800, -81.0910)),
    ("i80_pa", "I-80 across Pennsylvania",
     (41.0544, -76.4500), (40.4406, -79.9959)),
    ("i10_az_to_nm", "I-10 Arizona to New Mexico",
     (33.4484, -112.0740), (32.3199, -106.7687)),
]

# name, query — addresses and businesses, which is what a road trip is written in.
#
# Two of these are chosen because they exercise something real, not because
# they are convenient:
#
# * ``rest_stop_generic`` returns **zero** results.  That is the honest answer
#   Nominatim gives for "rest area" (it has no US freeway rest-area dataset),
#   and it is exactly the shape that must raise a clean ``GeoError`` instead of
#   an empty plan.  A fixture that only ever contained hits would never prove
#   that path works.
# * ``city_generic`` is a trap that actually bites: "Savannah GA" resolves to
#   *Savannah Gate, Ontario, Canada* — a residential street, top result, no
#   error.  Any caller that trusts rank-1 blindly is wrong.  This fixture is
#   kept precisely because it is wrong in a realistic way.
NOMINATIM_CASES: list[tuple[str, str]] = [
    ("chilis_orlando", "Chili's Orlando FL"),
    ("rest_stop_generic", "rest area I-95 Georgia"),
    ("address_generic", "12167 Apopka Vineland Road, Orlando, FL"),
    ("city_wrong_country", "Savannah GA"),
    ("city_real", "Savannah Georgia"),
]


def capture_osrm(only: str | None) -> None:
    import httpx

    for name, desc, origin, dest in OSRM_CASES:
        if only and name != only and only not in desc:
            continue
        coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in (origin, dest))
        url = f"{OSRM_BASE}/route/v1/driving/{coords}"
        params = {
            "steps": "true",
            "overview": "false",
            "geometries": "geojson",
            "alternatives": "false",
        }
        print(f"  OSRM  {name}: {desc}")
        try:
            response = httpx.get(
                url, params=params, timeout=45,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 — report and keep going
            print(f"    FAILED: {exc}")
            continue

        if payload.get("code") != "Ok":
            print(f"    unexpected code: {payload.get('code')!r}")
            continue

        path = _write(
            f"osrm_route_{name}",
            {"url": url, "params": params, "origin": origin, "destination": dest},
            _trim_route(payload),
        )
        route = payload["routes"][0]
        print(f"    saved {path.name}  "
              f"(code={route.get('code')}, "
              f"legs={len(route.get('legs', []))})")


def capture_nominatim(only: str | None) -> None:
    import httpx

    last = 0.0
    for name, query in NOMINATIM_CASES:
        if only and name != only and only != query:
            continue
        # Honour the public-instance policy.
        wait = NOMINATIM_MIN_INTERVAL_S - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()

        url = f"{NOMINATIM_BASE}/search"
        params = {"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1}
        print(f"  NOMIN {name}: {query!r}")
        try:
            response = httpx.get(
                url, params=params, timeout=45,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED: {exc}")
            continue

        path = _write(
            f"nominatim_search_{name}",
            {"url": url, "params": params, "query": query},
            payload,
        )
        print(f"    saved {path.name}  ({len(payload)} results)")


def write_manifest() -> None:
    """Index the fixtures so a test can discover them without a glob."""
    entries = []
    for path in sorted(FIXTURE_DIR.glob("*.json")):
        if path.name == "manifest.json":
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a bad file shouldn't break indexing
            continue
        entries.append({
            "name": path.stem,
            "request": record.get("_request", {}),
            "captured_at": record.get("_captured_at", ""),
        })
    MANIFEST.write_text(
        json.dumps({"fixtures": entries}, indent=2), encoding="utf-8"
    )
    print(f"\nmanifest: {MANIFEST.name} ({len(entries)} fixtures)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="capture a single case by name or query")
    parser.add_argument("--list", action="store_true", help="list cases and exit")
    parser.add_argument("--no-nominatim", action="store_true",
                        help="skip Nominatim (skips the 1s-per-request wait)")
    args = parser.parse_args()

    if args.list:
        for name, desc, *_ in OSRM_CASES:
            print(f"  osrm      {name:20} {desc}")
        for name, query in NOMINATIM_CASES:
            print(f"  nominatim {name:20} {query!r}")
        return 0

    print(f"Capturing to {FIXTURE_DIR}\n")
    capture_osrm(args.only)
    if not args.no_nominatim:
        capture_nominatim(args.only)
    write_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())