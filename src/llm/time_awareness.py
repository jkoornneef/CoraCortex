"""Time awareness for the LLM: give the model a clock it can read.

Why this exists
---------------
An LLM is a function, not a process.  It has no clock, no timer, and no
memory between calls, so its only sense of "now" is its training cutoff.
Two failure modes follow:

1. It answers with a stale or invented date.
2. It cannot tell that ten minutes passed between two messages — the
   history is an ordered list with no timestamps, and generation takes
   the same few seconds whether the real gap was 1 second or 3 hours.

The fix is the one the framework owns: **the framework owns the clock;
the model reads time and requests waits, it never keeps time itself.**
This module supplies the read side — a per-turn header carrying both
local and UTC time, plus precomputed elapsed values so the model never
does date arithmetic (it is bad at it, especially on small local models).

Design notes
------------
* **Header, not system prompt.**  The header is prepended to the *user
  message*, never injected into the system prompt.  A system prompt that
  changes every turn goes stale mid-conversation and defeats prompt
  caching (providers cache the stable prefix).  Changing data belongs
  late in the message list.

* **Both local and UTC, always precomputed.**  The machine's timezone is
  authoritative.  A user-reported timezone ("I'm in California right
  now") must never shift the header: the system stays where it is, and
  the UTC value is always present so the model has an unambiguous
  reference.  The model never converts between zones.

* **Elapsed, not just absolute.**  "since last turn: +4m12s" is far more
  actionable than two ISO timestamps the model would have to subtract.

* **One clock.**  All time flows through :mod:`src.clock`, which is
  injectable/frozen for tests.  This module never calls ``datetime.now``
  directly.

Scope
-----
This module builds the header and formats time.  It does NOT own the
per-conversation "last turn" state — that lives in :class:`TimeState`,
which the conversation layer holds (one per conversation, never a
singleton).  Paths with no session (e.g. the per-answer synthesis
generator) emit ``now`` only and never fabricate a "since last turn"
with no anchor.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone as _tz
from typing import Any

from src.clock import monotonic, now

logger = logging.getLogger(__name__)


# Beyond this much silence, tell the model its earlier observations may be
# stale.  Matches the design reference (15 minutes).
STALE_AFTER_S = 15 * 60


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt_duration(seconds: float) -> str:
    """Render a duration the way a model reads it best (``4m12s``).

    Models understand ``4m12s`` far better than ``252.3``, and a decimal
    seconds count is worse still.  Sub-10-second values keep one decimal
    (``3.4s``) so a short tool call is still visible as non-zero.
    """
    seconds = max(0.0, float(seconds))
    if seconds < 10:
        return f"{seconds:.1f}s"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h{m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d{h:02d}h"


def resolve_local_tz(config: Any = None, memory_store: Any = None) -> str:
    """Resolve the machine's IANA timezone name.

    Order of precedence:

    1. ``memory.json["timezone"]`` — an explicit code/UI-set override.
    2. The operating system's local zone (Windows names mapped to IANA).
    3. ``"UTC"``.

    The machine's timezone is authoritative and the LLM never sets it: a
    message claiming a different local zone (an email saying "I'm three
    hours behind") must not shift the header away from the system's own
    zone.  See the module docstring.
    """
    # 1. Explicit override from memory.json.
    if memory_store is not None:
        try:
            tz_name = memory_store.get("timezone", "") or ""
            if isinstance(tz_name, str) and tz_name.strip():
                return tz_name.strip()
        except Exception as exc:  # noqa: BLE001 — never block on memory
            logger.debug("[time] memory timezone lookup failed: %s", exc)

    # 2. System local zone.  Deliberately self-contained rather than importing
    #    src.main (the heavy app entry point has import-time side effects —
    #    discovery, logging, model probes).  The LLM path must never pull in
    #    the app entry.  On Windows the tzinfo is a fixed-offset
    #    ``datetime.timezone`` (no ``key`` — that is a ``zoneinfo``
    #    attribute) whose display name is a full Windows name
    #    ("Eastern Daylight Time") or a POSIX abbreviation ("EDT").
    try:
        raw = datetime.now().astimezone().tzinfo
        name = getattr(raw, "key", None) or ""
        if not name or name == "UTC":
            # Windows: ``tzname`` is a *method* — it must be called.  Reading
            # the attribute and stringifying it produced
            # "<bound method tzname of datetime.timezone object ...>",
            # which matched nothing in the map, so every startup fell
            # through to UTC and the [now: ...] header was 4h off for EDT.
            tzname_fn = getattr(raw, "tzname", None)
            display = str(tzname_fn(None) or "") if callable(tzname_fn) else ""
            name = _WIN_TZ_TO_IANA.get(display, "")
        if name and name != "UTC":
            return str(name)
    except Exception as exc:  # noqa: BLE001
        logger.debug("[time] system timezone detection failed: %s", exc)

    # 3. Fall back to UTC.
    return "UTC"


# Common Windows timezone names -> IANA.  Mirrors the mapping used by
# src/main.py (UI dropdown) and src/microsoft/calendar_sync.py; kept here so
# the LLM path has no heavy import.  Not exhaustive — an unmapped name
# simply falls through to UTC rather than guessing.  Both full display
# names ("Eastern Daylight Time") and POSIX abbreviations ("EDT") are
# covered: which one ``tzname()`` returns depends on the Python build.
# "CST" is deliberately absent — it is ambiguous (US Central / China /
# Cuba), and guessing is worse than falling through to UTC.
_WIN_TZ_TO_IANA = {
    "Eastern Standard Time": "America/New_York",
    "Eastern Daylight Time": "America/New_York",
    "Central Standard Time": "America/Chicago",
    "Central Daylight Time": "America/Chicago",
    "Mountain Standard Time": "America/Denver",
    "Mountain Daylight Time": "America/Denver",
    "Pacific Standard Time": "America/Los_Angeles",
    "Pacific Daylight Time": "America/Los_Angeles",
    "Alaskan Standard Time": "America/Anchorage",
    "Hawaiian Standard Time": "Pacific/Honolulu",
    "GMT Standard Time": "Europe/London",
    "Greenwich Standard Time": "UTC",
    "W. Europe Standard Time": "Europe/Berlin",
    "Central European Standard Time": "Europe/Paris",
    "Romance Standard Time": "Europe/Paris",
    "Russian Standard Time": "Europe/Moscow",
    "Tokyo Standard Time": "Asia/Tokyo",
    "China Standard Time": "Asia/Shanghai",
    "AUS Eastern Standard Time": "Australia/Sydney",
    # POSIX abbreviations (see note above the map).
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "CDT": "America/Chicago",
    "MST": "America/Denver",
    "MDT": "America/Denver",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "AKST": "America/Anchorage",
    "AKDT": "America/Anchorage",
    "HST": "Pacific/Honolulu",
    "HDT": "Pacific/Honolulu",
}


_resolved_tz: str | None = None


def configure_timezone(tz_name: str | None, *, memory_store: Any = None) -> str:
    """Resolve and cache the zone used for every ``[now: ...]`` header.

    Call ONCE at startup with the app config.  Doing it here rather than
    per call matters because ``resolve_local_tz(memory_store=...)`` was
    never actually reachable: ``llm_call`` called it with no arguments, so
    a user-set timezone in ``memory.json`` never reached the header.

    Precedence:

    1. ``time_awareness.timezone`` in app.yaml (explicit, wins).
    2. ``memory.json["timezone"]`` (UI/code-set override).
    3. The machine's own zone (Windows names mapped to IANA).
    4. ``"UTC"``.

    The machine's zone remains authoritative in the sense that the LLM
    can never *change* it from message content — an email saying "I'm
    three hours behind" must not shift the header.  Steps 1-2 are
    operator/user configuration, not model output.

    A non-UTC zone resolved here is written back to
    ``memory.json["timezone"]`` when that key is empty, so the user can
    see which zone the clock is using and correct it by editing one key
    instead of reverse-engineering a wrong time.  See
    :func:`_persist_timezone_if_unset` for why the UTC fallback is never
    persisted.
    """
    global _resolved_tz
    name = (tz_name or "").strip()
    if not name:
        name = resolve_local_tz(memory_store=memory_store)
    _resolved_tz = name or "UTC"
    logger.info("[time] Header timezone resolved to %s", _resolved_tz)
    _persist_timezone_if_unset(_resolved_tz, memory_store)
    return _resolved_tz


def _persist_timezone_if_unset(tz_name: str, memory_store: Any) -> None:
    """Record the resolved zone in ``memory.json`` when the key is empty.

    A wrong clock is miserable to debug from the outside: the user sees a
    time that is hours off and has no idea which of config / memory /
    machine produced it.  Writing the effective zone into
    ``memory.json["timezone"]`` makes it inspectable and editable in one
    place.  Two guards keep the write-back from becoming a trap:

    * never overwrite an existing value — an explicit choice (user or
      operator) wins and stays visible;
    * never persist the bare UTC fallback — that would pin the degraded
      result and mask a system detection that works, so a transient
      detection failure would become permanent.
    """
    if memory_store is None or not tz_name or tz_name == "UTC":
        return
    try:
        current = memory_store.get("timezone", "") or ""
        if isinstance(current, str) and current.strip():
            return
        memory_store.set("timezone", tz_name)
        logger.info(
            "[time] Detected timezone written to memory.json[\"timezone\"]: %s",
            tz_name,
        )
    except Exception as exc:  # noqa: BLE001 — never block startup on a write
        logger.debug("[time] could not persist timezone: %s", exc)


def get_timezone() -> str:
    """The cached zone, resolving lazily if ``configure_timezone`` was skipped."""
    global _resolved_tz
    if _resolved_tz is None:
        _resolved_tz = resolve_local_tz()
    return _resolved_tz


def _tzinfo_for(tz_name: str):
    """Resolve an IANA name to a tzinfo, falling back to UTC.

    Delegates to the calendar store's resolver so there is exactly one
    IANA→tzinfo implementation in the codebase.
    """
    try:
        from src.stores.calendar_store import _resolve_tz
        return _resolve_tz(tz_name)
    except Exception as exc:  # noqa: BLE001
        logger.debug("[time] tz resolve failed for %r: %s", tz_name, exc)
        return _tz.utc


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# The per-turn header
# ---------------------------------------------------------------------------

def time_header(
    *,
    tz_name: str = "UTC",
    since_last_s: float | None = None,
    turn_no: int | None = None,
    stale_after_s: int = STALE_AFTER_S,
    now_utc: datetime | None = None,
) -> str:
    """Build the fixed-format ``[now: ...]`` header.

    Prepend this to the **user message** (never the system prompt).

    The header carries the current time in *both* the machine's local zone
    and UTC, so the model never converts between them.  ``since_last_s`` and
    ``turn_no`` are omitted when ``None`` — a path with no conversation
    session passes neither and gets a clean ``now``-only header.

    When the gap since the last turn exceeds ``stale_after_s``, a ``[note:
    ...]`` line is appended warning the model that earlier observations may
    be out of date.
    """
    now_utc = now_utc or now()
    local = now_utc.astimezone(_tzinfo_for(tz_name))

    parts = [f"now: {_iso(local)} ({local:%a})"]
    if tz_name and tz_name != "UTC":
        parts.append(f"tz: {tz_name}")
    # Always present: an unambiguous UTC reference alongside local.
    parts.append(f"utc: {_iso(now_utc)}")
    if since_last_s is not None:
        parts.append(f"since last turn: +{fmt_duration(since_last_s)}")
    if turn_no is not None:
        parts.append(f"turn: {turn_no}")

    header = "[" + " | ".join(parts) + "]"

    if since_last_s is not None and since_last_s > stale_after_s:
        header += (
            f"\n[note: {fmt_duration(since_last_s)} passed since the last turn. "
            "Earlier observations may be stale; re-check before acting.]"
        )
    return header


def stamp_prompt(
    prompt: str,
    *,
    tz_name: str = "UTC",
    since_last_s: float | None = None,
    turn_no: int | None = None,
    stale_after_s: int = STALE_AFTER_S,
) -> str:
    """Prefix *prompt* with the time header.

    Idempotent within a single message is NOT guaranteed; callers stamp
    once per outgoing user message.  If the prompt already begins with a
    ``[now:`` header it is left alone, so double-stamping (e.g. a retry)
    cannot produce two conflicting clocks.
    """
    if prompt.lstrip().startswith("[now:"):
        return prompt
    header = time_header(
        tz_name=tz_name,
        since_last_s=since_last_s,
        turn_no=turn_no,
        stale_after_s=stale_after_s,
    )
    return f"{header}\n{prompt}"


# ---------------------------------------------------------------------------
# System rules
# ---------------------------------------------------------------------------

TIME_SYSTEM_RULES = """## Time
- Each user message begins with a [now: ...] header. That is the current time, given in
  both the machine's local zone and UTC. Trust it over your own assumptions; your
  training data is out of date.
- Use the provided "since last turn" and "utc" values. Do not compute date/time
  differences yourself when a value is given.
- Never write [now: ...] headers or [note: ...] lines yourself; they are added by the
  system.
- If a [note] says time has passed, re-check state before acting on earlier results."""


# ---------------------------------------------------------------------------
# Per-conversation state
# ---------------------------------------------------------------------------

@dataclass
class TimeState:
    """Per-conversation turn timing.

    Tracks when this conversation last spoke so the next turn can report an
    elapsed value without the model subtracting timestamps.

    Scope mirrors :class:`~src.skills.session.SkillSession`: this is
    **per-conversation mutable state and must never be a module-level
    singleton** — two concurrent conversations must not share a last-turn
    time.  The conversation layer owns the instance.

    All timing goes through :func:`src.clock.monotonic`, so a frozen clock
    yields a constant (zero) elapsed value by construction — under the
    default test fixture that means ``since last turn`` is always ``+0.0s``.
    """

    last_turn_mono: float | None = field(default=None, repr=False)
    turn_no: int = 0

    def begin_turn(self) -> tuple[int, float | None]:
        """Start a turn; return ``(turn_no, since_last_s)``.

        ``since_last_s`` is ``None`` on the very first turn (nothing to
        compare against) — the header then omits the field rather than
        inventing ``+0s``.
        """
        self.turn_no += 1
        m = monotonic()
        since = None if self.last_turn_mono is None else max(0.0, m - self.last_turn_mono)
        return self.turn_no, since

    def end_turn(self) -> None:
        """Mark the turn finished, starting the next elapsed measurement."""
        self.last_turn_mono = monotonic()

    def reset(self) -> None:
        """Forget turn state (new conversation / explicit reset)."""
        self.last_turn_mono = None
        self.turn_no = 0


# ---------------------------------------------------------------------------
# Tool-result timing
# ---------------------------------------------------------------------------

def attach_timing(
    name: str,
    payload: Any,
    *,
    started: datetime,
    elapsed_s: float,
) -> Any:
    """Return ``payload`` with a ``_timing`` block attached.

    The model cannot see how long a tool took, so it has no way to tell a
    200 ms result from a 10-minute one — and a weather fetch or a network
    lookup may genuinely take seconds.  The block lets the model reason
    about elapsed time during a turn instead of guessing.

    The leading underscore marks the block as framework metadata rather
    than tool data.

    For the common case — a dict payload, which is what every agent tool
    returns — ``_timing`` is added as a *sibling* key, so the tool's own
    contract is untouched and ``result["content"]`` still works for a
    consumer reading it.  Two cases cannot take a sibling:

    * a non-dict payload (str/list/int) has nowhere to put a key, so the
      value is nested under ``result``;
    * a dict that already has a ``_timing`` key — that is tool data we
      must not overwrite — which is nested too.

    The block is deliberately tiny relative to the payload it annotates,
    so the token cost is negligible.
    """
    block = {
        "tool": name,
        "started_at": started.isoformat(timespec="seconds"),
        "duration": fmt_duration(elapsed_s),
    }
    if isinstance(payload, dict) and "_timing" not in payload:
        return {**payload, "_timing": block}
    return {"result": payload, "_timing": block}