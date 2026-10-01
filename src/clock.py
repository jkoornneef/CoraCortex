"""Centralised clock for CoraCortex.

All modules that need the current time should call :func:`now` instead of
``datetime.now(timezone.utc)``.  In production the clock returns real time.
In tests the clock can be **offset** or **frozen** so that assertions are
time-independent.

Three modes
-----------
* **real** (default) — ``now()`` returns ``datetime.now(timezone.utc)``.
* **offset** — ``now()`` returns *mock_time + elapsed*.  Time still
  advances, but from a known starting point.  Set via
  :func:`set_mock_time`.
* **frozen** — ``now()`` always returns the same instant.  Set via
  :func:`freeze_time`.

Usage in application code::

    from src.clock import now

    ts = now().isoformat()

Usage in tests::

    from src.clock import freeze_time, use_real_time
    from datetime import datetime, timezone

    def test_something():
        freeze_time(datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc))
        try:
            assert now().hour == 12
        finally:
            use_real_time()

Or use the ``clock`` pytest fixture (defined in ``conftest.py``) which
automatically restores real time after each test.
"""

from __future__ import annotations

import time as _time
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------

_mode: str = "real"           # "real" | "offset" | "freeze"
_mock_ts: float = 0.0         # timestamp of the mock origin
_real_at_set: float = 0.0     # ``time.time()`` when mock was set
_real_at_mono_set: float = 0.0  # ``time.monotonic()`` when mock was set


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def now() -> datetime:
    """Return the current time (UTC).

    Respects the active clock mode:

    * **real** — returns ``datetime.now(timezone.utc)``.
    * **offset** — returns *mock + elapsed* (time advances from mock origin).
    * **freeze** — always returns the frozen instant.
    """
    if _mode == "offset":
        elapsed = _time.time() - _real_at_set
        return datetime.fromtimestamp(_mock_ts + elapsed, tz=timezone.utc)
    if _mode == "freeze":
        return datetime.fromtimestamp(_mock_ts, tz=timezone.utc)
    return datetime.now(timezone.utc)


def now_iso() -> str:
    """Convenience: ``now().isoformat()``."""
    return now().isoformat()


def today_str() -> str:
    """Convenience: ``now().strftime('%Y-%m-%d')``."""
    return now().strftime("%Y-%m-%d")


def set_mock_time(dt: datetime) -> None:
    """Set mock time in **offset** mode.

    Subsequent calls to :func:`now` return *dt + elapsed* where *elapsed*
    is the wall-clock time since this call.  This lets tests reason about
    relative time (e.g. "1 hour from now") while starting from a known
    point.

    Parameters
    ----------
    dt:
        The mock "now" — must be timezone-aware (typically UTC).
    """
    global _mode, _mock_ts, _real_at_set, _real_at_mono_set
    if dt.tzinfo is None:
        raise ValueError("dt must be timezone-aware")
    _mode = "offset"
    _mock_ts = dt.timestamp()
    _real_at_set = _time.time()
    _real_at_mono_set = _time.monotonic()


def freeze_time(dt: datetime) -> None:
    """Freeze the clock so :func:`now` always returns *dt*.

    Parameters
    ----------
    dt:
        The frozen instant — must be timezone-aware.
    """
    global _mode, _mock_ts
    if dt.tzinfo is None:
        raise ValueError("dt must be timezone-aware")
    _mode = "freeze"
    _mock_ts = dt.timestamp()


def use_real_time() -> None:
    """Restore the clock to real time."""
    global _mode, _mock_ts, _real_at_set, _real_at_mono_set
    _mode = "real"
    _mock_ts = 0.0
    _real_at_set = 0.0
    _real_at_mono_set = 0.0


def monotonic() -> float:
    """Monotonic seconds for measuring elapsed durations.

    Distinct from wall time on purpose: wall time (:func:`now`) can jump
    when NTP adjusts the system clock or daylight saving shifts, so it is
    only safe for *display*.  Durations must be measured against this.

    Honours the active mode so a frozen clock reports **no** elapsed time
    rather than leaking real elapsed seconds into a test:

    * **real** — ``time.monotonic()`` (never goes backwards).
    * **offset** — seconds since the mock origin (so a test can assert a
      non-zero gap after doing work).
    * **freeze** — ``0.0``, constant.  Time genuinely does not pass.
    """
    if _mode == "freeze":
        return 0.0
    if _mode == "offset":
        return _time.monotonic() - _real_at_mono_set
    return _time.monotonic()


def sleep(seconds: float) -> None:
    """Pause for *seconds*, advancing the clock in non-real modes.

    Under **freeze** this is a no-op that does **not** sleep the process:
    a frozen clock cannot advance, so honouring the sleep would hang a
    caller for real wall time that the clock never sees.  Under **offset**
    the elapsed time is *simulated* (the mock jumps forward) without a
    real sleep either.  Only **real** mode actually blocks.

    That makes ``wait``-style tools instant under test, which is exactly
    the behaviour the offset/freeze modes exist to provide.
    """
    global _mock_ts, _real_at_mono_set
    if _mode == "freeze":
        return
    if _mode == "offset":
        # Advance the simulated origin so now() jumps forward, but do not
        # block.  The monotonic base moves too so elapsed time agrees.
        delta = max(0.0, seconds)
        _mock_ts += delta
        _real_at_mono_set -= delta
        return
    _time.sleep(max(0.0, seconds))


def is_frozen() -> bool:
    """Return ``True`` if the clock is in frozen or offset mode."""
    return _mode != "real"


def current_mode() -> str:
    """Return the current clock mode (``"real"``, ``"offset"``, ``"freeze"``)."""
    return _mode
