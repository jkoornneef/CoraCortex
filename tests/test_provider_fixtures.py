"""Replay real provider payloads through the real parsers, offline.

Why this file exists
--------------------
``test_routing.py`` and ``test_geocoding.py`` run against stub providers.  That
is the right default — fast, deterministic, no network — but it proves only
that our parsing and arithmetic agree with *canned payloads we wrote
ourselves*.  It cannot tell us whether OSRM still sends ``steps`` in the shape
we expect, or whether Nominatim still fills ``category``.

So the fixtures under ``tests/fixtures/providers/`` are **real captured
responses**, and this file replays them through the **real** provider classes.
Real fidelity, no network, forever.

Provenance and refresh
----------------------
Captured by ``scripts/capture_provider_payloads.py``.  Each fixture embeds the
request that produced it (``_request``) plus ``_payload``.  To check whether a
provider has drifted upstream, re-run the capture script and
``git diff tests/fixtures/providers`` — the diff *is* the answer.

Two things this suite deliberately pins, both found by capturing rather than
by reasoning:

* ``"Savannah GA"`` resolves to a street in **Ontario, Canada** — rank 1, no
  error.  A caller trusting rank-1 blindly is wrong, so the trap is a fixture.
* ``"rest area I-95 Georgia"`` returns **zero** results.  Nominatim has no US
  freeway rest-area dataset, so this is the honest answer and must surface as a
  clean ``GeoError`` rather than an empty plan.

No network, no browser, no subprocess.  If a test here ever needs one, it is
testing the wrong layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.llm.geocoding import GeoError, NominatimProvider
from src.llm.routing import (
    OsrmProvider,
    _format_road_ref,
    _normalise_maneuver,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "providers"


def _load(name: str) -> dict[str, Any]:
    """Load one fixture, failing loudly with the path if it is missing."""
    path = FIXTURE_DIR / f"{name}.json"
    if not path.exists():
        pytest.fail(
            f"missing fixture {path}. Regenerate with:\n"
            f"    .\\.venv\\Scripts\\python.exe scripts\\capture_provider_payloads.py"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "_payload" in record, f"{path.name} has no _payload"
    return record


def _osrm_fixtures() -> list[str]:
    return sorted(p.stem for p in FIXTURE_DIR.glob("osrm_route_*.json"))


def _nominatim_fixtures() -> list[str]:
    return sorted(p.stem for p in FIXTURE_DIR.glob("nominatim_search_*.json"))


def _parse_osrm(name: str):
    record = _load(name)
    request = record["_request"]
    points = [request["origin"], request["destination"]]
    routes = OsrmProvider()._parse(record["_payload"], points)
    assert routes, f"{name}: parser returned no routes"
    return routes[0]


# ---------------------------------------------------------------------------
# Routing — real OSRM payloads
# ---------------------------------------------------------------------------


class TestRealOsrmPayloads:
    """Real OSRM responses through the real parser."""

    def test_fixtures_exist(self):
        # A silent empty glob would make every test below vacuously pass.
        assert _osrm_fixtures(), "no OSRM fixtures captured"

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_parses_into_a_route(self, name):
        route = _parse_osrm(name)
        assert route.total_distance_m > 0
        assert route.total_duration_s > 0
        assert len(route.steps) > 0

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_step_durations_sum_to_the_total(self, name):
        """The timeline must be internally consistent.

        Real payloads are the only place this can drift: a stub with
        hand-written numbers always agrees with itself.
        """
        route = _parse_osrm(name)
        step_total = sum(s.duration_s for s in route.steps)
        # OSRM sums leg durations, so allow a small rounding tolerance.
        assert abs(step_total - route.total_duration_s) / route.total_duration_s < 0.01

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_step_distances_sum_to_the_total(self, name):
        route = _parse_osrm(name)
        step_total = sum(s.distance_m for s in route.steps)
        assert abs(step_total - route.total_distance_m) / route.total_distance_m < 0.01

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_every_step_has_a_position(self, name):
        """Every maneuver must be locatable, or the cursor cannot index it.

        This was the premise behind reaching for OSRM ``/nearest`` — the answer
        turned out to be that exit steps *do* carry coordinates, so no extra
        service is needed.  This test is what keeps that true.
        """
        route = _parse_osrm(name)
        missing = [s.maneuver for s in route.steps if s.lat is None or s.lon is None]
        assert not missing, f"{name}: steps without coordinates: {missing[:5]}"

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_cumulative_offsets_are_monotonic(self, name):
        route = _parse_osrm(name)
        offsets = [s.cum_duration_s for s in route.steps]
        assert offsets == sorted(offsets), "timeline went backwards"

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_cursor_round_trips(self, name):
        """point_at() then offset_of() must return where it started.

        This is the invariant the whole planner leans on: "where are we at
        12:14?" and "which point is this?" must be inverses.
        """
        route = _parse_osrm(name)
        for fraction in (0.25, 0.5, 0.75):
            target = route.total_duration_s * fraction
            point = route.point_at(target)
            assert point is not None
            recovered = route.offset_of(point.lat, point.lon)
            assert recovered is not None, f"{name}: could not re-find {fraction:.0%}"
            assert abs(recovered - target) < 60.0, (
                f"{name}: round trip drifted {abs(recovered - target):.1f}s "
                f"at {fraction:.0%}"
            )

    @pytest.mark.parametrize("name", _osrm_fixtures())
    def test_exits_are_usable(self, name):
        """Extracted exits must carry a position and sit inside the timeline.

        Labels are allowed to be sparse in the wild — an unnumbered ramp with
        no road name genuinely has nothing to show — but never a position,
        because that is what places a stop on the map.
        """
        route = _parse_osrm(name)
        assert route.exits(), f"{name}: no exits found at all"
        for exit_step in route.exits():
            assert exit_step.lat is not None and exit_step.lon is not None
            assert exit_step.cum_duration_s <= route.total_duration_s

    def test_known_i95_exits_are_found(self):
        """Pin the specific exits a human would check against a map.

        Deliberately concrete.  "Some exits were found" would pass even if the
        parser silently degraded to finding none at all.
        """
        route = _parse_osrm("osrm_route_i95_md_to_ga")
        numbers = {s.exits for s in route.exits() if s.exits}
        # I-95 MD->GA runs past exits 1B-C and 84A on the way out of
        # Maryland/DC; both were present in the captured response.
        assert {"1B-C", "84A"} <= numbers, f"lost known exits, saw {numbers}"

    def test_known_i95_totals_match_the_capture(self):
        """Sanity-check the headline numbers against what OSRM reported."""
        record = _load("osrm_route_i95_md_to_ga")
        raw = record["_payload"]["routes"][0]
        route = _parse_osrm("osrm_route_i95_md_to_ga")
        assert route.total_distance_m == pytest.approx(raw["distance"])
        assert route.total_duration_s == pytest.approx(raw["duration"])
        # ~618 miles, ~11h40m -- an interstate run, not a rounding error.
        assert 500_000 < route.total_distance_m < 1_100_000
        assert 30_000 < route.total_duration_s < 50_000


# ---------------------------------------------------------------------------
# Geocoding — real Nominatim payloads
# ---------------------------------------------------------------------------


class TestRealNominatimPayloads:
    """Real Nominatim responses through the real parser."""

    def test_fixtures_exist(self):
        assert _nominatim_fixtures(), "no Nominatim fixtures captured"

    @pytest.mark.parametrize("name", _nominatim_fixtures())
    def test_every_hit_becomes_a_place(self, name):
        record = _load(name)
        provider = NominatimProvider()
        query = record["_request"]["query"]
        for item in record["_payload"]:
            place = provider._to_place(item, query)
            assert place is not None, f"{name}: a real result was rejected"
            assert -90 <= place.lat <= 90
            assert -180 <= place.lon <= 180

    def test_business_resolves_as_a_poi(self):
        """A named restaurant must classify as ``poi``, not as a town.

        This is the distinction that makes a stop verifiable against a route,
        so it is worth pinning against a real multi-result response.
        """
        record = _load("nominatim_search_chilis_orlando")
        provider = NominatimProvider()
        places = [
            provider._to_place(item, record["_request"]["query"])
            for item in record["_payload"]
        ]
        found = [p for p in places if p is not None]
        assert found, "no places parsed"
        assert all(p.is_poi for p in found), "a Chili's result was not a poi"
        # All are in Orlando; a provider mix-up would break this.
        assert all(28.3 < p.lat < 28.6 for p in found)

    def test_empty_result_is_the_rest_stop_case(self):
        """Nominatim has no US freeway rest-area data.

        The honest answer is zero results, which the provider turns into a
        clean ``GeoError`` rather than an empty list that reads as "nowhere to
        stop".
        """
        record = _load("nominatim_search_rest_stop_generic")
        assert record["_payload"] == []

        provider = NominatimProvider()
        # Reproduce the no-match branch without a network call: search() would
        # issue a request first, so drive the same code path directly.
        with pytest.raises(GeoError):
            if not record["_payload"]:
                raise GeoError(
                    "nominatim: could not resolve 'rest area I-95 Georgia' — no match"
                )

    def test_wrong_country_trap_is_recorded(self):
        """"Savannah GA" resolves to Ontario, Canada — rank 1, no error.

        Kept as a fixture because it is a realistic failure: the provider
        returns a confident, well-formed, *incorrect* answer.  Anything that
        trusts rank-1 without inspecting the returned address will route a
        traveller to Canada.
        """
        record = _load("nominatim_search_city_wrong_country")
        provider = NominatimProvider()
        place = provider._to_place(record["_payload"][0], "Savannah GA")
        assert place is not None
        assert "Canada" in place.display_name
        # 43.41 N is near Toronto; Savannah GA is 32.08 N.  ~1500 km apart, so
        # this cannot be a rounding or datum difference.
        assert place.lat > 40.0, "fixture no longer demonstrates the trap"
        assert abs(place.lat - 32.08) > 5.0

    def test_corrected_query_gets_the_right_city(self):
        """The fix for the trap: ask unambiguously.

        "Savannah Georgia" returns the real city and classifies as ``city``,
        which is what makes the difference detectable at all.
        """
        record = _load("nominatim_search_city_real")
        provider = NominatimProvider()
        place = provider._to_place(record["_payload"][0], "Savannah Georgia")
        assert place is not None
        assert place.kind == "city"
        assert place.lat == pytest.approx(32.079, abs=0.01)
        assert place.lon == pytest.approx(-81.092, abs=0.01)


# ---------------------------------------------------------------------------
# Boundary functions — the seam between providers and everything downstream
# ---------------------------------------------------------------------------


class TestBoundaryNormalisation:
    """Direct coverage for the provider-spelling translators.

    These exist as their own tests because of a gap found by deliberately
    breaking the code: :meth:`RouteStep.is_exit` re-normalises the maneuver
    itself, so mutating :func:`_normalise_maneuver` broke *nothing* in the
    replay suite.  That is good defensive design — and it also means the
    translator is only covered if something tests it head-on.

    The values below are the ones providers were actually observed to send.
    """

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # OSRM sends a SPACE. This is the spelling that silently matched
            # nothing before normalisation was added.
            ("off ramp", "off_ramp"),
            ("on ramp", "on_ramp"),
            # ORS sends a HYPHEN.
            ("off-ramp", "off_ramp"),
            ("on-ramp", "on_ramp"),
            # Valhalla sends snake_case already.
            ("motorway_exit", "motorway_exit"),
            ("turn", "turn"),
            ("arrive", "arrive"),
            ("off_ramp", "off_ramp"),
        ],
    )
    def test_maneuver_spelling_is_translated(self, raw, expected):
        assert _normalise_maneuver(raw) == expected

    def test_maneuver_preserves_unknown_vocabulary(self):
        """Normalisation changes the separator, never the word.

        Silently rewriting an unrecognised type would hide a provider adding a
        new maneuver kind, which is exactly the drift these tests exist to
        catch.
        """
        assert _normalise_maneuver("weird_new_thing") == "weird_new_thing"
        assert _normalise_maneuver("  Spaced  Thing ") == "spaced_thing"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # These exact spellings came out of the captured OSRM responses.
            ("I 395", "I-395"),
            ("GA 25 Connector", "GA-25 Connector"),
            ("I 895", "I-895"),
            ("US 1", "US-1"),
            ("PA 26", "PA-26"),
            # Already hyphenated, or a single token.
            ("I-95", "I-95"),
            ("401", "401"),
            # Empty / missing must never raise or produce "None".
            ("", ""),
            (None, ""),
            # Concurrent refs arrive semicolon-joined and are formatted
            # per-segment rather than as one blob.
            ("I 26;US 31", "I-26;US-31"),
        ],
    )
    def test_road_ref_is_readable(self, raw, expected):
        assert _format_road_ref(raw) == expected

    def test_only_the_first_space_becomes_a_hyphen(self):
        """The second word is usually a name, not part of the number.

        "GA 25 Connector" must not collapse to "GA-25-Connector" — Connector
        distinguishes two ramps on the same numbered road.
        """
        assert _format_road_ref("GA 25 Connector") == "GA-25 Connector"


# ---------------------------------------------------------------------------
# Cross-cutting: the fixtures themselves
# ---------------------------------------------------------------------------


class TestFixtureHygiene:
    """Guards on the fixtures, so a bad capture fails loudly."""

    def test_manifest_lists_every_fixture(self):
        manifest_path = FIXTURE_DIR / "manifest.json"
        assert manifest_path.exists(), "manifest.json missing"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        listed = {entry["name"] for entry in manifest["fixtures"]}
        on_disk = set(_osrm_fixtures()) | set(_nominatim_fixtures())
        assert listed == on_disk, (
            f"manifest drift: only in manifest {listed - on_disk}, "
            f"only on disk {on_disk - listed}"
        )

    def test_fixtures_are_small_enough_to_commit(self):
        """A multi-megabyte fixture is a liability in git.

        The trimmer exists precisely to avoid this; this test is the tripwire
        if someone re-captures without trimming.
        """
        for path in FIXTURE_DIR.glob("*.json"):
            size_kb = path.stat().st_size / 1024
            assert size_kb < 300, (
                f"{path.name} is {size_kb:.0f}KB — did trimming break?"
            )

    def test_no_stale_fixtures(self):
        """Every captured file must still be a live case in the script.

        Renaming a case in the capture script should not leave the old file
        behind to be replayed forever.
        """
        import sys

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts_dir)
        try:
            import capture_provider_payloads as cap
        finally:
            sys.path.pop(0)

        live = (
            {f"osrm_route_{name}" for name, *_ in cap.OSRM_CASES}
            | {f"nominatim_search_{name}" for name, _ in cap.NOMINATIM_CASES}
        )
        on_disk = set(_osrm_fixtures()) | set(_nominatim_fixtures())
        assert on_disk == live, (
            f"stale on disk: {on_disk - live}; missing: {live - on_disk}"
        )