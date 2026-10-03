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