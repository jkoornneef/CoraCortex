import sys
from pathlib import Path
from datetime import datetime, timezone

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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