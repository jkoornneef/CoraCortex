import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Test config — every run loads config/test.yaml, never the live app.yaml
# ---------------------------------------------------------------------------
# The suite used to load ``config/app.yaml`` — the *live* config — which
# made tests fail whenever the operator's local model/profile choices
# drifted from what the tests assumed (vision model lockstep,
# ``reasoning_strong`` distinctness, plugin enablement: three separate
# failures observed 2026-10-15).
#
# ``AppConfig.from_file`` already resolves the ``CORA_CONFIG`` env var
# before falling back to ``./config/app.yaml`` (src/config.py
# ``_resolve_config_path``), so pointing tests at another file needs no
# file swapping at all — no backup to restore, nothing to corrupt when a
# run is killed, and no risk of the test config being committed as live.
#
# Set at conftest IMPORT time, not in a fixture: several test modules
# compute module-level constants like ``APP_YAML = Path(...)`` during
# collection, which happens before any fixture runs.  Those constants
# read ``CORA_CONFIG`` (see the ``APP_YAML`` lines in
# test_profile_vocabulary / test_tool_policy_config /
# test_capabilities_config) — together with this env var, the suite and
# the production loads agree on one file.
#
# ``setdefault`` keeps an explicit ``CORA_CONFIG=... pytest`` winning.
# ``config/test.yaml`` starts as a copy of ``config/app.yaml.sample``;
# the sample-vs-active lockstep tests keep it honest.
_TEST_CONFIG = ROOT / "config" / "test.yaml"
if _TEST_CONFIG.exists():
    os.environ.setdefault("CORA_CONFIG", str(_TEST_CONFIG))

# OpenInterstate bootstrap (src/llm/openinterstate_bootstrap.py) must never
# block a ``plan`` action or extract/import anything during the suite —
# on a machine without data/interstates.db every road-trip plan test would
# otherwise return setup instructions instead of running. Set at import time
# for the same reason as CORA_CONFIG: module-level code during collection
# can reach the gate. ``setdefault`` keeps an explicit override winning.
os.environ.setdefault("CORA_SKIP_OPENINTERSTATE_BOOTSTRAP", "1")

# Hermetic exit corpus: without this every planning test would read the real
# machine's data/interstates.db (219 interstates after step 3) and schedule
# meal venues the test never wrote — the failure mode that proved this switch
# necessary (test_road_trip_calendar_offer replan touching the calendar).
# An empty file means "no corpus", which is exactly what the suite assumed
# when the only corpus was the I-95 crawl. Explicit exit_store= injections
# and the import/store/bootstrap tests bypass this via direct paths.
os.environ.setdefault("CORA_INTERSTATE_DB", str(ROOT / "data" / "test_interstates.db"))


# ---------------------------------------------------------------------------
# Order-dependent test pollution — RESOLVED 2026-10-02
# ---------------------------------------------------------------------------
# HISTORY.  Until 2026-10-02 this file skipped two test files in any run
# wider than themselves:
#
#     test_microsoft_tasks_sync.py   (21 tests)
#     test_scope_and_routing.py      (41 tests)
#
# The original note claimed they leaked module-level state into each other,
# so the same two files gave "62 passed" in one order and "1 failed, 61
# passed" in the other (observed 2026-09-29).  Every full run therefore
# reported those 62 as SKIPPED — which meant the headline "2609 passed" was
# really 2609 of 2671, with all store-scope / pending-push / system-event
# coverage silently absent.  Two whole files had not executed in a full run.
#
# THE BUG IS FIXED.  Both files now build their stores from `tmp_path`
# fixtures, so there is no shared state to leak, and no ordering constraint.
# Verified before removing the skip, four ways:
#
#     pytest tests/test_microsoft_tasks_sync.py                  -> 21 passed
#     pytest tests/test_scope_and_routing.py                     -> 41 passed
#     pytest <both files>                                        -> 62 passed
#     CORA_RUN_POLLUTED=1 pytest tests/                          -> 2671 passed
#
# So the skip now only hid passing tests behind a warning about a bug that
# no longer exists.  It is gone, and `CORA_RUN_POLLUTED` with it.
#
# `TestNoPollutedSkipsRemains` in test_scope_and_routing.py guards this: if
# a skip marker for these files reappears, that test fails.  If order
# dependence ever comes back, fix it with a reset fixture rather than
# re-adding an exclusion — a silently unrun file is worse than a red suite.


# ---------------------------------------------------------------------------
# Clock fixture — freezes time for the entire test session
# ---------------------------------------------------------------------------

# Default mock time: 2026-09-13T12:00:00 UTC
# This is the "now" for all calendar/time-sensitive tests.
MOCK_TIME = datetime(2026, 9, 13, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _freeze_clock():
    """Freeze the clock at MOCK_TIME for every test.

    The clock is restored to real time after each test so that any
    non-test code (logging, timestamps, etc.) isn't affected.
    """
    from src.clock import freeze_time, use_real_time
    freeze_time(MOCK_TIME)
    yield
    use_real_time()


@pytest.fixture
def mock_now():
    """Return the current mock time (useful for building expected values)."""
    return MOCK_TIME


# ---------------------------------------------------------------------------
# Plan store fixture — the suite must never write to data/
# ---------------------------------------------------------------------------
# Added 2026-10-03 with trip-plan persistence.
#
# The road-trip planner now saves every computed plan through the module-global
# ``TripPlanStore``, which resolves its path from ``AppConfig`` to
# ``data/trip_plans.db``.  Without this fixture the suite wrote there: one full
# run left **40 plans** in the real database, and then two tests that assert
# "no plan yet" started failing, because an earlier test's plan was still on
# disk.
#
# That second half is the part worth remembering.  The tests were not wrong —
# a plan *was* on disk, one this suite had put there.  A store that persists
# across processes turns cross-test pollution from a hypothetical into a
# certainty, so the store is redirected here for the whole session rather than
# trusted to each test to remember.
#
# A test that wants the store should inject ``plan_store=`` explicitly; this
# fixture is the safety net, not the mechanism.


@pytest.fixture(autouse=True)
def _isolate_trip_plan_store(tmp_path_factory):
    """Point the process-wide trip-plan store at a throwaway database.

    Autouse and session-scoped so it applies to every test including ones that
    never mention the planner.  The store is a module global with an open
    connection, so swapping it wholesale is both the cheapest and the only
    reliable way to be sure nothing reaches ``data/``.
    """
    from src.llm import trip_plan

    path = tmp_path_factory.mktemp("trip_plans") / "plans.db"
    original = trip_plan._STORE
    trip_plan.set_store(trip_plan.TripPlanStore(path))
    try:
        yield
    finally:
        # Close the throwaway connection before restoring, so Windows does not
        # hold the temp file open past the session.
        try:
            if trip_plan._STORE is not None:
                trip_plan._STORE.close()
        except Exception:  # noqa: BLE001 — teardown must not mask a failure
            pass
        trip_plan.set_store(original)


# ---------------------------------------------------------------------------
# Wiki fixture — the suite must never write to wiki/
# ---------------------------------------------------------------------------
# Added 2026-10-04, after the plan-store fixture above turned out to have a
# sibling nobody had noticed.
#
# ``RoadTripPlannerSkill._wiki()`` builds a **real** ``WikiStore`` on the
# configured ``AppConfig.wiki_root`` whenever no store is injected, and
# ``_record_trip_page`` runs on every planned trip. The skill has a
# ``wiki_store`` injection seam and the wiring helper now uses it — but the
# seam is opt-in, and ~30 call sites across six test files construct
# ``RoadTripPlannerSkill(...)`` directly. One session left **190 fake trip
# pages** in ``wiki/travel/``, containing fixtures such as
# ``origin: "Baltimore"`` / ``destination: "Savannah"``.
#
# The damage is not a dirty directory. The shared wiki is searched as
# synthesis context, so those synthetic trips were being offered to the model
# as journeys the user had actually taken — manufactured history, written by
# the test suite, indistinguishable from a real trip. That is the exact
# contamination the per-plan trip page exists to prevent, arriving through the
# other door.
#
# So ``wiki_root`` is redirected for the whole session, on the same reasoning
# as the plan store: a safety net behind the injection seams, not a
# replacement for them. A test that genuinely wants to assert on wiki
# behaviour should inject ``wiki_store=`` with its own ``tmp_path``.


@pytest.fixture(autouse=True)
def _isolate_wiki_root(tmp_path_factory):
    """Point every implicitly-constructed ``WikiStore`` at a temp directory.

    Session-scoped, so it covers all ~30 direct ``RoadTripPlannerSkill(...)``
    constructions as well as anything built through the app. A test that
    injects its own ``wiki_store=`` is unaffected, and the user's real
    ``wiki/`` is never opened by product code during a test run.

    ``wiki_root`` is a plain dataclass field, so overwriting the class
    attribute would be ignored — ``__init__`` copies the field default onto
    every instance. Wrapping ``__init__`` is the one seam that actually
    reaches a freshly built ``AppConfig``, which is how ``_wiki()`` reads it.
    """
    from src.config import AppConfig
    from src.wiki.store import WikiStore

    wiki_root = tmp_path_factory.mktemp("wiki") / "root"
    store = WikiStore(wiki_root)
    store.initialize()

    original_init = AppConfig.__init__

    def _patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.wiki_root = wiki_root

    AppConfig.__init__ = _patched_init
    try:
        yield
    finally:
        AppConfig.__init__ = original_init