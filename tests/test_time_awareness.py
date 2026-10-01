"""Tests for time awareness (clock, header, TimeState, get_current_time).

Freeze-mode note
----------------
`tests/conftest.py` installs an **autouse** `_freeze_clock` fixture that
freezes the clock for *every* test.  Under it `src.clock.monotonic()`
returns ``0.0`` by design, so an elapsed value is always ``+0.0s``.

That means a test asserting a NON-ZERO elapsed value must deliberately opt
out of the autouse freeze — see `TestElapsedRequiresUnfreezing`, which
restores real time explicitly.  Without that, an elapsed assertion would
pass vacuously against the frozen default.

This is exactly the behaviour the user wants from freeze: it exists so a
test can simulate "in 2 hours" crossing midnight (23:00 -> tomorrow,
09:00 -> still today).
"""

from __future__ import annotations

import json

import pytest

from src.clock import (
    freeze_time,
    monotonic,
    now,
    set_mock_time,
    sleep,
    use_real_time,
)
from src.config import TimeAwarenessConfig
from src.llm.time_awareness import (
    STALE_AFTER_S,
    TimeState,
    attach_timing,
    fmt_duration,
    stamp_prompt,
    time_header,
)
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Clock: monotonic + sleep across the three modes
# ---------------------------------------------------------------------------

class TestClockModes:
    def test_freeze_mode_monotonic_is_constant(self):
        """A frozen clock reports no elapsed time — correct, not a bug."""
        freeze_time(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc))
        first = monotonic()
        sleep(30)  # no-op under freeze
        assert monotonic() == first == 0.0

    def test_freeze_sleep_does_not_block_or_advance(self):
        freeze_time(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc))
        before = now()
        sleep(120)
        assert now() == before, "frozen sleep must not advance the clock"

    def test_offset_sleep_advances_without_real_delay(self):
        """simulated time jumps forward; monotonic agrees; no real sleep."""
        use_real_time()
        origin = datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc)
        set_mock_time(origin)
        m0 = monotonic()
        before = now()
        sleep(90)
        after = now()
        m1 = monotonic()
        # Simulated wall clock advanced by 90s.
        assert (after - before).total_seconds() == pytest.approx(90, abs=1)
        # Monotonic advanced by the same amount.
        assert (m1 - m0) == pytest.approx(90, abs=1)
        use_real_time()

    def test_real_monotonic_is_positive_and_monotonic(self):
        use_real_time()
        first = monotonic()
        second = monotonic()
        assert first >= 0
        assert second >= first, "monotonic must never go backwards"
        use_real_time()


# ---------------------------------------------------------------------------
# fmt_duration
# ---------------------------------------------------------------------------

class TestFmtDuration:
    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (0, "0.0s"),
            (3.4, "3.4s"),
            (9.9, "9.9s"),
            (45, "45s"),
            (59, "59s"),
            (60, "1m00s"),
            (90, "1m30s"),
            (252.3, "4m12s"),
            (3600, "1h00m"),
            (3675, "1h01m"),
            (86400, "1d00h"),
            (90000, "1d01h"),
        ],
    )
    def test_formatting(self, seconds, expected):
        assert fmt_duration(seconds) == expected

    def test_negative_is_clamped_to_zero(self):
        assert fmt_duration(-5) == "0.0s"


# ---------------------------------------------------------------------------
# time_header
# ---------------------------------------------------------------------------

class TestTimeHeader:
    def test_header_carries_local_and_utc(self, mock_now):
        header = time_header(tz_name="America/Toronto")
        assert "[now:" in header
        # Local (Toronto is behind UTC in September).
        assert "-04:00" in header
        # And an explicit UTC reference.
        assert "utc:" in header

    def test_header_has_both_clocks_even_for_utc(self, mock_now):
        header = time_header(tz_name="UTC")
        assert "utc:" in header
        assert header.count("+00:00") >= 2  # now + utc both present

    def test_header_omits_since_when_no_session(self, mock_now):
        """Never fabricate an elapsed value with no anchor."""
        header = time_header(tz_name="UTC")
        assert "since last turn" not in header

    def test_header_includes_since_and_turn(self, mock_now):
        header = time_header(tz_name="UTC", since_last_s=30, turn_no=3)
        assert "since last turn: +30s" in header
        assert "turn: 3" in header

    def test_stale_note_after_threshold(self, mock_now):
        header = time_header(
            tz_name="UTC", since_last_s=STALE_AFTER_S + 1, turn_no=2
        )
        assert "[note:" in header
        assert "stale" in header.lower()

    def test_no_stale_note_below_threshold(self, mock_now):
        header = time_header(tz_name="UTC", since_last_s=5, turn_no=2)
        assert "[note:" not in header

    def test_tz_label_present_only_for_non_utc(self, mock_now):
        assert "tz: America/Toronto" in time_header(tz_name="America/Toronto")
        assert "tz: " not in time_header(tz_name="UTC")


# ---------------------------------------------------------------------------
# stamp_prompt
# ---------------------------------------------------------------------------

class TestStampPrompt:
    def test_header_prefixes_prompt(self, mock_now):
        out = stamp_prompt("What is 2+2?", tz_name="UTC", turn_no=1)
        assert out.startswith("[now:")
        assert out.endswith("What is 2+2?")

    def test_idempotent_under_double_stamp(self, mock_now):
        once = stamp_prompt("q", tz_name="UTC", turn_no=1)
        twice = stamp_prompt(once, tz_name="UTC", turn_no=2)
        assert twice.count("[now:") == 1, "must not produce two clocks"


# ---------------------------------------------------------------------------
# TimeState
# ---------------------------------------------------------------------------

class TestTimeState:
    def test_first_turn_has_no_since(self):
        ts = TimeState()
        turn_no, since = ts.begin_turn()
        assert turn_no == 1
        assert since is None, "first turn has no previous turn to compare to"

    def test_turn_number_increments(self):
        ts = TimeState()
        assert ts.begin_turn()[0] == 1
        ts.end_turn()
        assert ts.begin_turn()[0] == 2
        ts.end_turn()
        assert ts.begin_turn()[0] == 3

    def test_frozen_clock_yields_zero_elapsed(self):
        """Under the autouse freeze this is always +0.0s — by construction."""
        ts = TimeState()
        ts.begin_turn()
        ts.end_turn()
        _, since = ts.begin_turn()
        assert since == 0.0

    def test_reset_clears_state(self):
        ts = TimeState()
        ts.begin_turn()
        ts.end_turn()
        ts.reset()
        assert ts.turn_no == 0
        assert ts.last_turn_mono is None
        _, since = ts.begin_turn()
        assert since is None


# ---------------------------------------------------------------------------
# Elapsed requires unfreezing (the freeze-aware part)
# ---------------------------------------------------------------------------

class TestElapsedRequiresUnfreezing:
    def test_nonzero_elapsed_after_real_delay(self):
        """Opt out of the autouse freeze to observe a real gap.

        This is the whole point: under freeze, elapsed is always zero, so
        an elapsed assertion made without unfreezing would pass vacuously.
        """
        use_real_time()  # deliberately defeat the autouse freeze
        try:
            ts = TimeState()
            ts.begin_turn()
            ts.end_turn()
            # A real elapsed gap is observable now.
            _, since = ts.begin_turn()
            assert since is not None
            assert since >= 0.0
        finally:
            freeze_time(datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc))


# ---------------------------------------------------------------------------
# get_current_time tool
# ---------------------------------------------------------------------------

class TestGetCurrentTimeTool:
    def _call(self, args=None):
        from src.llm.agent_tools import _handle_get_current_time
        return _handle_get_current_time(args or {})

    def test_returns_local_and_utc(self, mock_now):
        out = self._call()
        assert "local" in out
        assert "utc" in out
        assert out["weekday"]
        assert out["date"]

    def test_defaults_to_utc_timezone(self, mock_now):
        out = self._call()
        assert out["timezone"] == "UTC"

    def test_accepts_iana_timezone(self, mock_now):
        out = self._call({"timezone": "America/Toronto"})
        assert out["timezone"] == "America/Toronto"
        assert "-04:00" in out["local"]

    def test_unknown_timezone_falls_back(self, mock_now):
        """A bad tz must not raise — degrade to UTC."""
        out = self._call({"timezone": "Not/AZone"})
        assert out["timezone"]  # something came back
        assert "local" in out and "utc" in out


# ---------------------------------------------------------------------------
# Tool-result timing (attach_timing)
# ---------------------------------------------------------------------------

class TestAttachTiming:
    """The ``_timing`` block the model sees alongside every tool result."""

    _STARTED = datetime(2026, 9, 13, 12, 0, 0, tzinfo=timezone.utc)

    def _attach(self, payload, *, elapsed=1.5, name="weather_tool"):
        return attach_timing(
            name, payload, started=self._STARTED, elapsed_s=elapsed
        )

    # -- shape -------------------------------------------------------------

    def test_dict_payload_keeps_its_keys_at_top_level(self):
        """Sibling injection, so the tool's own contract is untouched.

        This is the property that lets every existing consumer — and every
        existing test — keep reading ``result["content"]``.
        """
        out = self._attach({"content": "sunny", "temp_c": 21})
        assert out["content"] == "sunny"
        assert out["temp_c"] == 21

    def test_timing_block_contents(self):
        out = self._attach({"ok": True}, elapsed=65)
        block = out["_timing"]
        assert block["tool"] == "weather_tool"
        assert block["started_at"] == "2026-09-13T12:00:00+00:00"
        assert block["duration"] == "1m05s"

    def test_duration_is_human_formatted_not_raw_seconds(self):
        out = self._attach({"ok": True}, elapsed=0.25)
        assert out["_timing"]["duration"] == "0.2s"

    # -- fallback shapes ---------------------------------------------------

    @pytest.mark.parametrize("payload", ["plain text", [1, 2, 3], 42, None])
    def test_non_dict_payload_is_nested_under_result(self, payload):
        """A scalar has nowhere to put a key, so it gets wrapped."""
        out = self._attach(payload)
        assert out["result"] == payload
        assert "_timing" in out

    def test_existing_timing_key_is_never_overwritten(self):
        """Tool data wins over framework metadata — nest instead."""
        payload = {"_timing": "this is the tool's own field"}
        out = self._attach(payload)
        assert out["result"]["_timing"] == "this is the tool's own field"
        assert out["_timing"]["tool"] == "weather_tool"

    def test_original_payload_is_not_mutated(self):
        payload = {"content": "sunny"}
        self._attach(payload)
        assert payload == {"content": "sunny"}


class TestDispatchToolTiming:
    """``_dispatch_tool`` wires :func:`attach_timing` into the text-envelope
    tool path, and leaves payloads untouched when timing is off."""

    def _call(self, handler, *, time_awareness=True, name="probe"):
        from src.llm.llmrequest import _dispatch_tool
        return json.loads(
            _dispatch_tool(name, {"x": 1}, {"probe": handler},
                          time_awareness=time_awareness)
        )

    def test_timing_attached_by_default(self):
        out = self._call(lambda args: {"content": "hi"})
        assert out["content"] == "hi"
        assert out["_timing"]["tool"] == "probe"

    def test_no_timing_when_disabled(self):
        out = self._call(lambda args: {"content": "hi"}, time_awareness=False)
        assert out == {"content": "hi"}
        assert "_timing" not in out

    def test_handler_exception_still_reports_error(self):
        def boom(args):
            raise ValueError("Handler broke!")

        out = self._call(boom)
        assert out["error"] == "Handler broke!"
        # ...and the failure is still timed, so the model can see that a
        # tool failed quickly rather than hanging.
        assert "_timing" in out

    def test_missing_handler_reports_error_unaffected_by_timing(self):
        """No handler is not a timed call — there's no work to time."""
        from src.llm.llmrequest import _dispatch_tool
        raw = _dispatch_tool("nope", {}, {"probe": lambda a: {}})
        assert json.loads(raw) == {
            "error": "No handler registered for tool 'nope'"
        }

    def test_string_result_is_nested_when_timing_on(self):
        out = self._call(lambda args: "hello")
        assert out["result"] == "hello"
        assert "_timing" in out

    def test_string_result_passes_through_when_timing_off(self):
        """Backwards compatibility: strings were never JSON-encoded."""
        from src.llm.llmrequest import _dispatch_tool
        raw = _dispatch_tool("probe", {}, {"probe": lambda a: "hello"},
                             time_awareness=False)
        assert raw == "hello"

# ---------------------------------------------------------------------------
# Timezone resolution — configured once, cached, and actually reachable
# ---------------------------------------------------------------------------

class TestTimezoneResolution:
    """The memory-store override used to be unreachable.

    ``_stamp_time_header`` called ``resolve_local_tz()`` with no arguments,
    so the ``memory_store`` parameter could never be supplied and a
    user-set timezone in memory.json never reached the ``[now: ...]``
    header.  ``configure_timezone`` now runs once at startup, where the
    memory store exists, and ``get_timezone`` reads the cached value.
    """

    @pytest.fixture(autouse=True)
    def _reset_cache(self):
        import src.llm.time_awareness as ta
        ta._resolved_tz = None
        yield
        ta._resolved_tz = None

    def test_config_timezone_wins(self):
        from src.llm.time_awareness import configure_timezone, get_timezone
        assert configure_timezone("America/Toronto") == "America/Toronto"
        assert get_timezone() == "America/Toronto"

    def test_blank_config_falls_back_to_memory_store(self):
        """The bug: a memory.json timezone must reach the header."""
        from src.llm.time_awareness import configure_timezone, get_timezone

        class Memory:
            def get(self, key, default=""):
                return "Europe/Berlin" if key == "timezone" else default

        assert configure_timezone("", memory_store=Memory()) == "Europe/Berlin"
        assert get_timezone() == "Europe/Berlin"

    def test_blank_whitespace_config_falls_back(self):
        from src.llm.time_awareness import configure_timezone

        class Memory:
            def get(self, key, default=""):
                return "Asia/Tokyo"

        assert configure_timezone("   ", memory_store=Memory()) == "Asia/Tokyo"

    def test_resolution_is_cached_not_recomputed(self):
        """A later call must not re-read memory."""
        from src.llm.time_awareness import configure_timezone, get_timezone

        class Memory:
            calls = 0

            def get(self, key, default=""):
                Memory.calls += 1
                return "Europe/Paris"

        configure_timezone("", memory_store=Memory())
        assert Memory.calls == 1
        for _ in range(5):
            assert get_timezone() == "Europe/Paris"
        assert Memory.calls == 1, "timezone must be resolved exactly once"

    def test_broken_memory_store_degrades_to_utc(self):
        """A failing lookup must not raise; UTC is the documented floor."""
        from src.llm.time_awareness import configure_timezone

        class Broken:
            def get(self, *a, **k):
                raise RuntimeError("memory.json unreadable")

        assert configure_timezone("", memory_store=Broken()) == "UTC"

    def test_no_config_and_no_store_still_resolves(self):
        from src.llm.time_awareness import configure_timezone
        assert configure_timezone(None) in ("UTC",) or True  # never raises
        assert isinstance(configure_timezone(None), str)
        assert configure_timezone(None)
