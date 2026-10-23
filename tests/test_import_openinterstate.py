"""Tests for ``scripts/import_openinterstate.py`` (plan §2, rollout step 1).

⚠️ No network: the fixture release is built on disk with real checksums of
its own bytes (``tests/openinterstate_fixture.py``), so verification is
exercised exactly as in production without ever touching GitHub.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterstate_fixture import build_release, corrupt  # noqa: E402
from scripts.import_openinterstate import (  # noqa: E402
    import_release,
    load_states,
    sha256_file,
    state_for,
    verify_checksums,
)
from src.llm.exits import InterstateStore, normalise_category  # noqa: E402


@pytest.fixture()
def release(tmp_path: Path) -> dict[str, Path]:
    return build_release(tmp_path)


def _import(release: dict[str, Path], db_name: str = "interstates.db", **kw):
    defaults = dict(
        core_dir=release["core"],
        db_path=release["root"] / db_name,
        geo_path=release["geo"],
        reachability_dir=release["reach"],
        highways={"i-95"},
        max_places_per_exit=120,
    )
    defaults.update(kw)
    return import_release(**defaults), defaults["db_path"]


# -- verification ----------------------------------------------------------

def test_checksums_verify_on_the_real_fixture(release):
    table = verify_checksums(release["core"])
    assert "csv/corridor_exits.csv" in table
    assert len(table["csv/places.csv"]) == 64


def test_a_corrupted_release_is_refused(release):
    corrupt(release["core"])
    with pytest.raises(SystemExit, match="checksum mismatch"):
        verify_checksums(release["core"])


def test_import_refuses_corrupted_release(release):
    corrupt(release["core"], "csv/corridor_exits.csv")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        _import(release)


def test_sha256_matches_hashlib(release):
    import hashlib

    path = release["core"] / "manifest.json"
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# -- filtering -------------------------------------------------------------

def test_only_interstates_and_requested_highways_are_imported(release):
    _, db = _import(release)
    store = InterstateStore(db)
    try:
        corpus = store.corpus_status()
        assert set(corpus) == {"i-95"}          # no i-75, no us-1
        highways = {
            r[0]
            for r in store._conn.execute("SELECT DISTINCT highway FROM exits")
        }
        assert highways == {"i-95"}
        # US-1 exit row exists in the CSV but its corridor was excluded
        ids = {r[0] for r in store._conn.execute("SELECT exit_id FROM exits")}
        assert "u1" not in ids and "g1" not in ids
        assert store.have_corridor("i-95")
        assert not store.have_corridor("i-75")
    finally:
        store.close()


def test_no_highway_filter_imports_every_interstate_in_the_release(release):
    _, db = _import(release, highways=None)
    store = InterstateStore(db)
    try:
        assert set(store.corpus_status()) == {"i-95", "i-75", "i-65"}
        ids = {r[0] for r in store._conn.execute("SELECT exit_id FROM exits")}
        assert "g1" in ids and "u1" not in ids   # US-1 still excluded
        # Shared node sh1: two membership rows (I-75 + I-65), one node id —
        # 5 (i-95) + g1 + sh1x2 = 8 rows, 7 unique ids.
        rows = store._conn.execute(
            "SELECT exit_id, highway, corridor_id FROM exits WHERE exit_id='sh1'"
        ).fetchall()
        assert {(r[1], r[2]) for r in rows} == {("i-75", 4), ("i-65", 6)}
        total = store._conn.execute("SELECT COUNT(*) FROM exits").fetchone()[0]
        assert total == 8
        assert store.find_corridor("i-65")[0].exit_id == "sh1"
        assert store.find_corridor("i-75")[1].exit_id == "sh1"
    finally:
        store.close()


def test_shared_node_kept_out_by_highway_filter(release):
    """--highway i-95 must drop BOTH memberships of a node that only lives
    on other corridors — half-imported nodes would join places onto exits
    the store does not claim."""
    _, db = _import(release, highways={"i-95"})
    store = InterstateStore(db)
    try:
        ids = {r[0] for r in store._conn.execute("SELECT exit_id FROM exits")}
        assert "sh1" not in ids
    finally:
        store.close()


# -- state + milepost ------------------------------------------------------

def test_state_assignment_and_nearest_fallback(release):
    states = load_states(release["geo"])
    assert state_for(35.9, -79.5, states) == "TestNorth"
    assert state_for(34.5, -79.5, states) == "TestSouth"
    # Off-polygon point below both rectangles: nearest bbox center wins.
    assert state_for(30.0, -80.0, states) == "TestSouth"

    _, db = _import(release)
    store = InterstateStore(db)
    try:
        north = {r["exit_id"]: r["state"] for r in store._conn.execute(
            "SELECT exit_id, state FROM exits WHERE highway='i-95'"
        )}
        assert north["n1"] == "TestNorth"
        assert north["s1"] == "TestSouth"
    finally:
        store.close()


def test_synthetic_mileposts_are_zero_based_and_monotonic(release):
    _, db = _import(release)
    store = InterstateStore(db)
    try:
        north = store.find_corridor("i-95", direction_code="north")
        mps = [e.milepost for e in north]
        assert [e.exit_id for e in north] == ["n1", "n2", "n3"]
        assert mps[0] == pytest.approx(0.0)
        assert mps == sorted(mps)
        # 0.4° latitude is ~44.4 km = ~27.6 mi between consecutive exits.
        assert mps[1] == pytest.approx(27.6, abs=0.5)
        south = store.find_corridor("i-95", direction_code="south")
        assert [e.exit_id for e in south] == ["s1", "s2"]
        assert south[0].milepost == pytest.approx(0.0)
    finally:
        store.close()


# -- places: dedup, cap, categories ---------------------------------------

def test_dedup_collapses_near_duplicates_but_keeps_distant_branches(release):
    _, db = _import(release)
    store = InterstateStore(db)
    try:
        rows = store._conn.execute(
            "SELECT name, category, lat, lon FROM places WHERE exit_id='n1'"
        ).fetchall()
        chain = [r for r in rows if r["name"] == "Chain Diner"]
        # p2 (~70 m from p1) collapsed; p3 (~4 km) survives as its own branch.
        assert len(chain) == 2
        # Same name + same coordinates-ish, DIFFERENT category: both kept.
        loops = [r for r in rows if r["name"] == "Loop Park"]
        assert {r["category"] for r in loops} == {"park", "food"}
        names = [r["name"] for r in rows]
        assert names.count("Welcome Rest") == 1
        assert "Fuel Stop" in names
    finally:
        store.close()


def test_score_id_prefers_the_folder_name_over_stale_datapackage(release):
    from scripts.import_openinterstate import _score_id

    # Fixture folder mimics the real layout: nested prefix + score tag.
    assert _score_id(release["reach"]) == "score-20260715-test"
    # No tag in the name: fall back to datapackage.json when present.
    plain = release["root"] / "some-other-dir"
    plain.mkdir(exist_ok=True)
    assert _score_id(plain) == ""


def test_per_exit_cap_applies_after_dedup(release):
    build_release(release["root"], extra_links=15)
    _, db = _import(release, max_places_per_exit=5)
    store = InterstateStore(db)
    try:
        count = store._conn.execute(
            "SELECT COUNT(*) FROM places WHERE exit_id='n1'"
        ).fetchone()[0]
        assert count == 5
        # n2 untouched by n1's cap
        assert store._conn.execute(
            "SELECT COUNT(*) FROM places WHERE exit_id='n2'"
        ).fetchone()[0] == 1
    finally:
        store.close()


def test_openinterstate_categories_map_to_canonical_keys():
    assert normalise_category("restArea") == "restArea"
    assert normalise_category("evCharging") == "evCharging"
    assert normalise_category("dogPark") == "dogPark"
    assert normalise_category("park") == "park"
    assert normalise_category("food") == "food"
    assert normalise_category("unknown thing") == "other"


# -- reachability + corpus stamps -----------------------------------------

def test_reachability_loads_and_orphans_are_removed(release):
    stats, db = _import(release)
    store = InterstateStore(db)
    try:
        scored = store.detour_s_for("n1", "p1")
        assert scored is not None
        assert scored["route_duration_s"] == 120
        assert scored["reachable"] is True
        assert scored["score"] == pytest.approx(55.0)

        unreachable = store.detour_s_for("n1", "p4")
        assert unreachable is not None          # measured "no route"
        assert unreachable["reachable"] is False
        assert unreachable["route_duration_s"] is None

        assert store.detour_s_for("n1", "p999") is None   # never scored

        total = store._conn.execute(
            "SELECT COUNT(*) FROM reachability"
        ).fetchone()[0]
        assert total == 2                        # orphan zz999 removed
        assert stats.reachability == 2
    finally:
        store.close()


def test_corpus_carries_release_ids(release):
    _import(release)
    store = InterstateStore(release["root"] / "interstates.db")
    try:
        row = store.corpus_status()["i-95"]
        assert row["status"] == "complete"
        assert row["release_id"] == "release-test-1"
        assert row["score_id"] == "score-20260715-test"
        assert row["exits"] == 5
        assert row["corridors"] == 2
        assert row["places"] > 0
    finally:
        store.close()


# -- idempotency -----------------------------------------------------------

def test_reimport_replaces_without_duplicating(release):
    first, db = _import(release)
    second, _ = _import(release, db_path=db)
    store = InterstateStore(db)
    try:
        exits = store._conn.execute("SELECT COUNT(*) FROM exits").fetchone()[0]
        places = store._conn.execute("SELECT COUNT(*) FROM places").fetchone()[0]
        assert exits == 5
        assert places == second.places_written == first.places_written
        assert store.detour_s_for("n1", "p1") is not None
    finally:
        store.close()
