import sys
from pathlib import Path
from datetime import datetime, timezone

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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