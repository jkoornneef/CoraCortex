import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Order-dependent test pollution
# ---------------------------------------------------------------------------
# test_microsoft_tasks_sync.py and test_scope_and_routing.py leak module-level
# state into each other, so which assertions fail depends purely on collection
# order (proven 2026-09-29: the same two files yield "62 passed" in one order
# and "1 failed, 61 passed" in the other).  Running them alongside the rest of
# the suite therefore produces failures that say nothing about the code.
#
# They are skipped during a broad/full run so that run is trustworthy, but
# they still run when you name the file explicitly:
#     pytest tests/test_scope_and_routing.py
# Order between the two still matters — this one first:
#     pytest tests/test_microsoft_tasks_sync.py tests/test_scope_and_routing.py
# To force them into a full run, set CORA_RUN_POLLUTED=1.
#
# The proper fix is a reset fixture for the shared store; until that exists
# these two files cannot be trusted in a combined run.
_POLLUTED_FILES = {
    "test_microsoft_tasks_sync.py",
    "test_scope_and_routing.py",
}


def _targets_only_polluted_files(config) -> bool:
    """True when every explicit CLI target is one of the polluted files.

    `pytest tests/test_scope_and_routing.py` must still run the file, but
    `pytest tests/test_scope_and_routing.py tests/test_skills_library.py`
    must NOT — mixing it back into a wider run is exactly the pollution we
    are avoiding, and it does fail there (proven: 1 failed, 64 passed).

    A directory argument is never a polluted file, so `pytest tests` (or a
    bare `pytest`) always skips.
    """
    explicit = [Path(str(a)) for a in config.args]
    files = [p for p in explicit if p.is_file()]
    if not files:
        return False
    # Any non-polluted file, or any directory, disqualifies the exemption.
    return all(p.name in _POLLUTED_FILES for p in explicit)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CORA_RUN_POLLUTED") == "1":
        return
    if _targets_only_polluted_files(config):
        return
    skip = pytest.mark.skip(
        reason="order-dependent shared state; run this file in isolation "
               "(or set CORA_RUN_POLLUTED=1)"
    )
    for item in items:
        if Path(str(item.fspath)).name in _POLLUTED_FILES:
            item.add_marker(skip)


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