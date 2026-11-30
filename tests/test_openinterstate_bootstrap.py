"""Tests for ``src/llm/openinterstate_bootstrap`` (plan §8.1, decision D6).

⚠️ No network. Extraction runs on locally built tarballs; the import runs
against the fixture release (real checksums of fixture bytes). The suite
defaults to ``CORA_SKIP_OPENINTERSTATE_BOOTSTRAP=1`` (conftest) — tests here
opt back in with ``monkeypatch.setenv`` and a seeded ``_config_cache`` so no
test ever reads live AppConfig paths.
"""

from __future__ import annotations

import io
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterstate_fixture import build_release, rechecksum  # noqa: E402
from scripts.import_openinterstate import import_release  # noqa: E402
from src.llm import openinterstate_bootstrap as boot  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_state():
    boot._reset_for_tests()
    yield
    boot.wait_for_import(60)
    boot._reset_for_tests()


@pytest.fixture()
def enabled(monkeypatch):
    """Opt in to the bootstrap (conftest sets the skip env for the suite)."""
    monkeypatch.setenv(boot.SKIP_ENV, "0")
    return monkeypatch


def _seed_config(monkeypatch, home: Path, db: Path, days: int = 365,
                 enabled_flag: bool = True) -> None:
    boot._config_cache = (Path(home), Path(db), days, enabled_flag)


def _make_tarball(home: Path, release_dir: Path) -> Path:
    """Pack the fixture release as the user would receive it, plus a GPX
    member that must be skipped on extraction."""
    home.mkdir(parents=True, exist_ok=True)
    gpx_stub = home / "_gpx_stub.zip"
    gpx_stub.write_bytes(b"PK\x03\x04fake")
    archive = home / "openinterstate-release-test.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(release_dir, arcname=release_dir.name)
        tf.add(gpx_stub, arcname=f"{release_dir.name}/gpx/reference_routes.gpx.zip")
    gpx_stub.unlink()
    return archive


# -- missing ---------------------------------------------------------------

def test_missing_state_carries_setup_message(tmp_path):
    home = tmp_path / "home"          # does not exist — still fine
    status = boot.check_status(
        home=home, db_path=tmp_path / "no.db", kick_import=False
    )
    assert status.state == boot.MISSING
    assert boot.CORE_URL in status.message
    assert boot.SCORE_URL in status.message
    assert str(tmp_path) in status.message          # drop location present
    assert "openinterstate.org/releases" in status.message


def test_gate_blocks_plan_but_not_estimate_eta_when_missing(enabled, tmp_path):
    _seed_config(enabled, tmp_path / "home", tmp_path / "no.db")
    blocker, advisory = boot.execute_gate("plan")
    assert blocker is not None and boot.CORE_URL in blocker
    # estimate_eta never needed the corpus (vacation orchestrator path)
    blocker, advisory = boot.execute_gate("estimate_eta")
    assert blocker is None
    # persisted-plan actions neither
    blocker, _ = boot.execute_gate("get_table")
    assert blocker is None


def test_gate_is_noop_when_exits_disabled(enabled, tmp_path):
    _seed_config(enabled, tmp_path / "home", tmp_path / "no.db",
                 enabled_flag=False)
    blocker, advisory = boot.execute_gate("plan")
    assert blocker is None and advisory is None


def test_gate_is_noop_under_skip_env(tmp_path):
    # conftest's default: SKIP env is '1'
    blocker, advisory = boot.execute_gate("plan")
    assert blocker is None and advisory is None
    assert boot.boot_check() is None


# -- state-boundary (geojson) notification ---------------------------------

def test_setup_message_includes_geojson_links_when_states_missing(
        enabled, tmp_path, monkeypatch):
    # Point the geo probe at a path that cannot exist so the block renders
    # even though this machine has the bundled files; seed an EMPTY corpus
    # so the gate reports missing rather than reading the real database.
    monkeypatch.setattr(
        boot, "_geo_path",
        lambda: tmp_path / "no-geo" / "geoBoundaries-USA-ADM1_simplified.geojson",
    )
    _seed_config(enabled, tmp_path / "home", tmp_path / "no.db")
    blocker, _ = boot.execute_gate("plan")
    assert blocker is not None
    assert boot.GEO_USA_URL in blocker
    assert boot.GEO_CAN_URL in blocker
    assert "geoBoundaries-USA-ADM1_simplified.geojson" in blocker
    assert "ATTRIBUTION" in blocker


def test_import_not_started_without_states_and_plan_blocked_with_links(
        enabled, tmp_path, monkeypatch):
    root = tmp_path / "home"
    paths = build_release(root)             # release present, no db
    monkeypatch.setattr(
        boot, "_geo_path",
        lambda: tmp_path / "no-geo" / "geoBoundaries-USA-ADM1_simplified.geojson",
    )
    _seed_config(enabled, root, root / "interstates.db")
    blocker, _ = boot.execute_gate("plan")
    assert blocker is not None and boot.GEO_USA_URL in blocker
    assert boot.import_in_progress() is False   # no doomed import thread
    status = boot.check_status(
        home=root, db_path=root / "interstates.db"
    )
    assert status.state == boot.IMPORTING
    assert status.detail == "state boundary files missing"


# -- extraction ------------------------------------------------------------

def test_tarball_is_extracted_and_gpx_skipped(tmp_path):
    root = tmp_path / "rel"
    paths = build_release(root)
    home = tmp_path / "home"
    home.mkdir()
    _make_tarball(home, paths["core"])
    shutil.rmtree(paths["core"])                     # only the tarball remains

    found = boot.ensure_extracted(home)
    assert found is not None and (found / "manifest.json").is_file()
    assert (found / "csv" / "corridor_exits.csv").is_file()
    assert not (found / "gpx" / "reference_routes.gpx.zip").exists()
    # second call: already extracted, no re-work
    assert boot.ensure_extracted(home) == found


def test_path_traversal_member_is_refused(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    archive = home / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        payload = b"evil"
        bad = tarfile.TarInfo("../evil_escape.txt")
        bad.size = len(payload)
        tf.addfile(bad, io.BytesIO(payload))         # bad member FIRST
        manifest = tarfile.TarInfo("release-x/manifest.json")
        manifest.size = 2
        tf.addfile(manifest, io.BytesIO(b"{}"))

    found = boot.ensure_extracted(home)              # must not raise
    assert not (tmp_path / "evil_escape.txt").exists()
    assert not (home.parent / "evil_escape.txt").exists()
    assert found is None                             # archive skipped as bad


def test_release_without_gpx_member_still_extract(tmp_path):
    root = tmp_path / "rel"
    paths = build_release(root)
    home = tmp_path / "home"
    home.mkdir()
    with tarfile.open(home / "plain.tar.gz", "w:gz") as tf:
        tf.add(paths["core"], arcname=paths["core"].name)
    shutil.rmtree(paths["core"])
    found = boot.ensure_extracted(home)
    assert found is not None


# -- ready / stale ---------------------------------------------------------

def test_ready_after_import(tmp_path):
    root = tmp_path / "home"
    paths = build_release(root)
    import_release(
        core_dir=paths["core"], db_path=root / "interstates.db",
        geo_path=paths["geo"], reachability_dir=paths["reach"],
        highways={"i-95"},
    )
    # fixture release_date 2026-07-13 vs frozen clock 2026-09-13 → 62 days
    status = boot.check_status(
        home=root, db_path=root / "interstates.db", kick_import=False
    )
    assert status.state == boot.READY
    assert status.age_days == pytest.approx(62)
    assert status.message == ""


def test_stale_advisory_shown_once(enabled, tmp_path):
    root = tmp_path / "home"
    paths = build_release(root)
    import_release(
        core_dir=paths["core"], db_path=root / "interstates.db",
        geo_path=paths["geo"], reachability_dir=paths["reach"],
        highways={"i-95"},
    )
    # Age the manifest AFTER import (import verifies checksums; the
    # freshness read does not — mirroring a real old release on disk).
    manifest = paths["core"] / "manifest.json"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            '"release_date": "2026-07-13"', '"release_date": "2020-01-01"'
        ),
        encoding="utf-8",
    )

    status = boot.check_status(
        home=root, db_path=root / "interstates.db", kick_import=False
    )
    assert status.state == boot.STALE
    assert status.age_days and status.age_days > 365
    assert "2020-01-01" in status.message

    # Gate: advisory attaches to the first non-blocked action, once.
    _seed_config(enabled, root, root / "interstates.db")
    blocker, advisory = boot.execute_gate("get_table")
    assert blocker is None
    assert advisory is not None and "2020-01-01" in advisory
    blocker, advisory = boot.execute_gate("get_table")
    assert advisory is None                          # once per process


# -- importing -------------------------------------------------------------

def test_importing_blocker_then_ready(enabled, tmp_path, monkeypatch):
    root = tmp_path / "home"
    paths = build_release(root)                      # release present, no db
    monkeypatch.setattr(boot, "_geo_path", lambda: paths["geo"])
    _seed_config(enabled, root, root / "interstates.db")

    blocker, advisory = boot.execute_gate("plan")
    assert blocker is not None and "import" in blocker.lower()
    assert boot.wait_for_import(120)                 # background import done

    blocker, advisory = boot.execute_gate("plan")
    assert blocker is None                           # corpus now usable
    status = boot.check_status(
        home=root, db_path=root / "interstates.db", kick_import=False
    )
    assert status.state == boot.READY


def test_newer_release_triggers_reimport(enabled, tmp_path, monkeypatch):
    root = tmp_path / "home"
    paths = build_release(root)
    monkeypatch.setattr(boot, "_geo_path", lambda: paths["geo"])
    import_release(
        core_dir=paths["core"], db_path=root / "interstates.db",
        geo_path=paths["geo"], reachability_dir=paths["reach"],
        highways={"i-95"},
    )
    _seed_config(enabled, root, root / "interstates.db")
    # Same folder, different release id → must re-import, not sit on READY.
    manifest = paths["core"] / "manifest.json"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            "release-test-1", "release-test-2"
        ),
        encoding="utf-8",
    )
    rechecksum(paths["core"])   # a real new release ships consistent files
    status = boot.check_status(
        home=root, db_path=root / "interstates.db"
    )
    assert status.state == boot.IMPORTING
    assert boot.wait_for_import(120)
    status = boot.check_status(
        home=root, db_path=root / "interstates.db", kick_import=False
    )
    assert status.state == boot.READY
    # corpus now carries the new release id
    import sqlite3

    con = sqlite3.connect(root / "interstates.db")
    stored = con.execute("SELECT release_id FROM corpus LIMIT 1").fetchone()[0]
    con.close()
    assert stored == "release-test-2"


# -- boot_check ------------------------------------------------------------

def test_boot_check_runs_when_enabled_and_logs_missing(enabled, tmp_path):
    _seed_config(enabled, tmp_path / "home", tmp_path / "no.db")
    status = boot.boot_check()
    assert status is not None and status.state == boot.MISSING


def test_boot_check_disabled_when_exits_disabled(enabled, tmp_path):
    _seed_config(enabled, tmp_path / "home", tmp_path / "no.db",
                 enabled_flag=False)
    assert boot.boot_check() is None


# -- skill integration ------------------------------------------------------

def test_skill_execute_blocker_bypass_and_advisory(monkeypatch, tmp_path):
    """RoadTripPlannerSkill.execute honours the gate: ``plan`` blocked,
    ``estimate_eta`` never gated, advisory prepended to a successful output.
    Handlers are stubbed/parked so nothing here touches the network."""
    from src.config import RoadTripPlannerConfig
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    skill = RoadTripPlannerSkill(
        llm_call=lambda *a, **k: "",
        config=RoadTripPlannerConfig(),
        calendar_store=None,
    )

    # Blocker: plan returns it verbatim; estimate_eta still reaches its
    # handler (which rejects empty kwargs — proof the handler ran).
    monkeypatch.setattr(
        boot, "execute_gate",
        lambda action: (("SETUP TEXT", None) if action == "plan" else (None, None)),
    )
    res = skill.execute("plan", origin="A", destination="B")
    assert res["success"] is False and res["output"] == "SETUP TEXT"
    res = skill.execute("estimate_eta")
    assert "origin" in str(res.get("output", "")).lower()

    # Advisory: prepended only to successful output, once the gate returns it.
    skill._action_handlers = lambda: {
        "plan": lambda **kw: {"success": True, "output": "PLANNED", "data": {}},
    }
    monkeypatch.setattr(boot, "execute_gate", lambda action: (None, "STALE-NOTE"))
    res = skill.execute("plan")
    assert res["success"] is True and res["output"].startswith("STALE-NOTE")

    # Gate clear → handler output untouched.
    monkeypatch.setattr(boot, "execute_gate", lambda action: (None, None))
    res = skill.execute("plan")
    assert res["output"] == "PLANNED"
