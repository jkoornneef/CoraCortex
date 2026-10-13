"""Timezone resolution for the ``[now: ...]`` header — the Windows UTC bug.

On Windows ``datetime.now().astimezone().tzinfo`` is a fixed-offset
``datetime.timezone`` with no ``key`` attribute (that is a ``zoneinfo``
attribute).  The old code took the fallback branch but read ``tzname`` as
an *attribute* — a bound method — and stringified it, so the IANA map
never matched and every startup resolved to UTC.  Observed as
``cora.log``'s repeated "[time] Header timezone resolved to UTC" and as
Cora answering "it's 22:52" at 18:52 EDT (cora.log 2026-10-13 18:48:40).

These tests pin:

* ``tzname`` is *called*, not stringified (the regression itself);
* POSIX abbreviations ("EDT") map as well as full display names;
* ``memory.json["timezone"]`` wins over machine detection when set;
* a detected zone is written back to ``memory.json`` when the key is
  empty, and the UTC fallback is never written (so a transient detection
  failure cannot pin UTC forever).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone as dt_timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from src.llm import time_awareness
from src.llm.time_awareness import (
    _persist_timezone_if_unset,
    configure_timezone,
    resolve_local_tz,
)
from src.stores.memory_store import MemoryStore


@pytest.fixture(autouse=True)
def _reset_cached_zone():
    """``configure_timezone`` caches module-global state; isolate each test."""
    time_awareness._resolved_tz = None
    yield
    time_awareness._resolved_tz = None


@pytest.fixture
def memory(tmp_path):
    return MemoryStore(tmp_path / "memory.json", tmp_path / "memory.md")


def _machine_local(monkeypatch, local_tz) -> None:
    """Make ``resolve_local_tz`` see *local_tz* as the machine's local zone.

    Mirrors CPython on Windows: ``datetime.now().astimezone()`` returns an
    aware datetime carrying a fixed-offset ``datetime.timezone`` whose
    display name is the full Windows name ("Eastern Daylight Time").

    The ``now`` parameter is named ``tz`` to match ``datetime.now``'s real
    signature — the production code calls it with no arguments, so the
    fixture zone must come from the closure, not from that parameter.
    """

    class _StubDateTime:
        @classmethod
        def now(cls, tz=None):
            moment = datetime(2026, 10, 13, 18, 52, 47, tzinfo=local_tz)
            return SimpleNamespace(astimezone=lambda *a, **k: moment)

    monkeypatch.setattr(time_awareness, "datetime", _StubDateTime)


# The exact object this machine returns (Python 3.13, verified 2026-10-13):
# datetime.timezone(datetime.timedelta(days=-1, seconds=72000),
#                   'Eastern Daylight Time')
EDT_DISPLAY = dt_timezone(timedelta(hours=-4), "Eastern Daylight Time")


# ---------------------------------------------------------------------------
# Machine detection
# ---------------------------------------------------------------------------

def test_windows_display_name_resolves(monkeypatch):
    """The bug: reading ``tzname`` as an attribute used to yield UTC here."""
    _machine_local(monkeypatch, EDT_DISPLAY)
    assert resolve_local_tz() == "America/New_York"


def test_windows_abbreviation_resolves(monkeypatch):
    """Some Python/Windows builds return the POSIX abbreviation instead."""
    _machine_local(monkeypatch, dt_timezone(timedelta(hours=-4), "EDT"))
    assert resolve_local_tz() == "America/New_York"


def test_unmapped_display_name_falls_through_to_utc(monkeypatch):
    """An unknown name must not be guessed — UTC is the documented fallback."""
    _machine_local(monkeypatch, dt_timezone(timedelta(hours=-4), "XRT-Unknown"))
    assert resolve_local_tz() == "UTC"


def test_zoneinfo_key_preferred_over_display(monkeypatch):
    """zoneinfo tzinfo carries the IANA name in ``key``; no map needed."""
    _machine_local(monkeypatch, ZoneInfo("America/Chicago"))
    assert resolve_local_tz() == "America/Chicago"


# ---------------------------------------------------------------------------
# memory.json precedence
# ---------------------------------------------------------------------------

def test_memory_json_timezone_wins_over_machine(monkeypatch, memory):
    memory.set("timezone", "America/Los_Angeles")
    _machine_local(monkeypatch, EDT_DISPLAY)
    assert resolve_local_tz(memory_store=memory) == "America/Los_Angeles"


def test_blank_memory_json_falls_through_to_machine(monkeypatch, memory):
    memory.set("timezone", "")
    _machine_local(monkeypatch, EDT_DISPLAY)
    assert resolve_local_tz(memory_store=memory) == "America/New_York"


# ---------------------------------------------------------------------------
# Write-back into memory.json
# ---------------------------------------------------------------------------

def test_configure_persists_detected_zone(monkeypatch, memory):
    """A detected zone lands in memory.json so the user can find and fix it."""
    _machine_local(monkeypatch, EDT_DISPLAY)
    resolved = configure_timezone("", memory_store=memory)
    assert resolved == "America/New_York"
    assert memory.get("timezone") == "America/New_York"


def test_configure_does_not_overwrite_explicit_zone(monkeypatch, memory):
    memory.set("timezone", "Europe/Paris")
    _machine_local(monkeypatch, EDT_DISPLAY)
    resolved = configure_timezone("", memory_store=memory)
    assert resolved == "Europe/Paris"
    assert memory.get("timezone") == "Europe/Paris"


def test_utc_fallback_is_never_persisted(memory):
    """A transient detection failure must not pin UTC into memory.json."""
    _persist_timezone_if_unset("UTC", memory)
    assert memory.get("timezone") in (None, "")


def test_persist_is_a_noop_without_a_store():
    """The lazy path (``get_timezone``) has no store; must not raise."""
    _persist_timezone_if_unset("America/New_York", None)


def test_configure_with_explicit_config_zone_persists_it(monkeypatch, memory):
    """An app.yaml zone is also surfaced in memory.json for visibility."""
    _machine_local(monkeypatch, EDT_DISPLAY)
    resolved = configure_timezone("Europe/London", memory_store=memory)
    assert resolved == "Europe/London"
    assert memory.get("timezone") == "Europe/London"
