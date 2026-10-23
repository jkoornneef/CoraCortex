"""Tests for ``InterstateStore`` — the OpenInterstate read path (plan §3).

The store is exercised against a real import of the shared fixture release
(``tests/openinterstate_fixture.py``), so queries run on exactly the rows
the importer produces: both carriageways, synthetic mileposts, deduped
places, reachability attached.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterstate_fixture import build_release  # noqa: E402
from scripts.import_openinterstate import import_release  # noqa: E402
from src.llm.exits import (  # noqa: E402
    Exit,
    ExitDataError,
    ExitPlace,
    InterstateStore,
    normalise_highway,
)


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> InterstateStore:
    """One store for the module: a full fixture import, closed at teardown."""
    root = tmp_path_factory.mktemp("openinterstate-store")
    paths = build_release(root)
    import_release(
        core_dir=paths["core"],
        db_path=root / "interstates.db",
        geo_path=paths["geo"],
        reachability_dir=paths["reach"],
        highways={"i-95"},
        max_places_per_exit=120,
    )
    s = InterstateStore(root / "interstates.db")
    yield s
    s.close()


# -- schema guard ----------------------------------------------------------

def test_refuses_a_pit_stop_crawl_database(tmp_path):
    """Opening data/exits.db-shaped files must fail loudly, not with
    'no such column' at query time (plan §1)."""
    path = tmp_path / "crawl.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE exits (highway TEXT, exit_number TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(ExitDataError, match="pit-stop crawl schema"):
        InterstateStore(path)


def test_refuses_a_stale_single_column_pk_build(tmp_path):
    """A file from an earlier build (PK on exit_id alone) must not be
    silently reused under CREATE TABLE IF NOT EXISTS — it fails much later
    with a surprise UNIQUE violation (observed on the first real import)."""
    path = tmp_path / "stale.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE exits (exit_id TEXT PRIMARY KEY, highway TEXT, "
        "corridor_id INTEGER)"
    )
    conn.commit()
    conn.close()
    with pytest.raises(ExitDataError, match="stale interstate schema"):
        InterstateStore(path)


def test_fresh_file_is_accepted(tmp_path):
    store = InterstateStore(tmp_path / "fresh.db")
    assert store.corpus_status() == {}
    store.close()


# -- corpus ----------------------------------------------------------------

def test_have_and_missing_corridors(store):
    assert store.have_corridor("i-95")
    assert store.have_corridor("I-95")           # any spelling canonicalises
    assert not store.have_corridor("i-80")
    assert store.missing_corridors(["I-95", "i-80"]) == ["i-80"]


def test_corpus_status_shape(store):
    row = store.corpus_status()["i-95"]
    for key in ("status", "corridors", "exits", "places", "release_id",
                "score_id", "updated_at"):
        assert key in row


# -- exits -----------------------------------------------------------------

def test_find_corridor_returns_both_directions_by_default(store):
    exits = store.find_corridor("i-95")
    # Both carriageways, ordered by synthetic milepost — the two directions
    # interleave (n1,s1 at 0.0, then n2,s2, then n3) because each corridor
    # restarts at zero.
    assert {e.exit_id for e in exits} == {"n1", "n2", "n3", "s1", "s2"}
    mps = [e.milepost for e in exits]
    assert mps == sorted(mps)


def test_find_corridor_filters_by_direction(store):
    north = store.find_corridor("i-95", direction_code="north")
    assert [e.exit_id for e in north] == ["n1", "n2", "n3"]
    south = store.find_corridor("i-95", direction_code="south")
    assert [e.exit_id for e in south] == ["s1", "s2"]


def test_exits_by_number_needs_direction_to_disambiguate(store):
    both = store.exits_by_number("i-95", ["1"])
    assert {e.exit_id for e in both} == {"n1", "s1"}
    only_north = store.exits_by_number("i-95", ["1"], direction_code="north")
    assert [e.exit_id for e in only_north] == ["n1"]
    by_state = store.exits_by_number("i-95", ["1"], state="TestSouth")
    assert [e.exit_id for e in by_state] == ["s1"]


def test_exits_between_mileposts_windows_on_synthetic_mileposts(store):
    window = store.exits_between_mileposts("i-95", 0.0, 30.0,
                                           direction_code="north")
    assert [e.exit_id for e in window] == ["n1", "n2"]
    # Range filters direction independently: south corridor starts at 0 again.
    both = store.exits_between_mileposts("i-95", 0.0, 1.0)
    assert {e.exit_id for e in both} == {"n1", "s1"}


def test_exit_rows_carry_coordinates_and_identity(store):
    n1 = store.exits_by_number("i-95", ["1"], direction_code="north")[0]
    assert n1.exit_id == "n1"
    assert n1.direction_code == "north"
    assert n1.state == "TestNorth"
    assert n1.lat == pytest.approx(35.90)
    assert n1.lon == pytest.approx(-79.50)
    assert n1.key == "n1"                        # OSM id, not composite


# -- places ----------------------------------------------------------------

def test_places_for_exit_defaults_to_openinterstate_source(store):
    places = store.places_for_exit("n1")
    names = [p.name for p in places]
    assert "Welcome Rest" in names
    assert "Fuel Stop" in names
    # Rank order: rank 1 (Welcome Rest) first despite name sort ties
    assert places[0].rank is not None
    assert all(p.source == "openinterstate" for p in places)
    # Dedup left exactly two 'Chain Diner' rows at n1
    assert names.count("Chain Diner") == 2


def test_places_for_exit_category_filter(store):
    rest = store.places_for_exit("n1", category="restArea")
    assert [p.name for p in rest] == ["Welcome Rest"]
    assert store.places_for_exit("n1", category="attraction") == []


def test_places_for_exit_attaches_reachability(store):
    places = store.places_for_exit("n1")
    # Exactly one row carries a scored duration: the rank-2 'Chain Diner'
    # (two rows share the name — pick by attachment, not by dict key).
    scored = [p for p in places if p.reachability_s is not None]
    assert len(scored) == 1
    assert scored[0].name == "Chain Diner"
    assert scored[0].reachability_s == 120
    # The measured-unreachable pair has an empty duration column, so it
    # reads as NULL here too — the unscored/unreachable distinction is
    # only in detour_s_for() (tested below), by design (plan §5).
    rest = [p for p in places if p.name == "Welcome Rest"]
    assert len(rest) == 1 and rest[0].reachability_s is None


def test_places_for_exit_accepts_exit_object_and_limit(store):
    n1 = store.exits_by_number("i-95", ["1"], direction_code="north")[0]
    limited = store.places_for_exit(n1, limit=2)
    assert len(limited) == 2
    assert store.places_for_exit("no-such-exit") == []


def test_place_distance_and_geometry_roundtrip(store):
    rest = store.places_for_exit("n1", category="restArea")[0]
    assert rest.distance_m == pytest.approx(50.0)
    assert rest.distance_mi == pytest.approx(50.0 / 1609.344)
    assert rest.at_exit is True                   # 50 m <= 100 m threshold
    assert rest.lat == pytest.approx(35.880)


def test_detour_s_for_distinguishes_unscored_from_unreachable(store):
    scored = store.detour_s_for("n1", "p1")
    assert scored["route_duration_s"] == 120
    assert scored["reachable"] is True
    unreachable = store.detour_s_for("n1", "p4")
    assert unreachable["reachable"] is False
    assert unreachable["route_duration_s"] is None
    assert store.detour_s_for("n1", "p-missing") is None
    assert store.detour_s_for("", "p1") is None


def test_search_places_labels_include_direction(store):
    hits = store.search_places("Chain")
    assert hits
    labels = {label for label, _ in hits}
    assert any("I-95 exit 1 (north)" == lbl for lbl in labels)
    assert any("I-95 exit 1 (south)" == lbl for lbl in labels)


# -- dataclasses -----------------------------------------------------------

def test_exit_and_exitplace_defaults_keep_legacy_constructors_valid():
    legacy = Exit(highway="i-95", state="new york", exit_number="2")
    assert legacy.key == "i-95|new york|2"        # composite, as before
    assert legacy.exit_id == ""
    data = legacy.to_dict()
    assert data["exit_id"] == "" and data["lat"] is None

    place = ExitPlace(name="Wawa")
    assert place.source == "" and place.reachability_s is None
    assert place.to_dict()["reachability_s"] is None


def test_normalise_highway_unchanged_by_the_migration():
    assert normalise_highway("Interstate 95") == "i-95"
    assert normalise_highway("i95") == "i-95"
    assert normalise_highway("MD-295") is None
