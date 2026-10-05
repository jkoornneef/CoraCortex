"""In-flight request progress: stages, a thread-safe store, and a badge renderer.

The app performs many invisible units of work per user turn — a classifier
LLM call, a RAG/wiki lookup, a web search, possibly a skill with a dozen
network fetches, then the synthesis LLM.  None of that is streamed to the
UI, so from the user's chair a single question looks like a hang.  This
module gives those stages a name, a colour, and a place to report to, so
the Gradio chat tab can render a self-updating badge while the turn runs.

Three pieces:

* :class:`ProgressStage` — the canonical vocabulary of stages.  Each stage
  carries a short label, an emoji, and a colour (see :data:`STAGE_SPECS`).
* :class:`ProgressTracker` — a process-wide, thread-safe store keyed by
  ``conversation_id``.  One store is shared by the Gradio worker, the
  threaded JSON API, and the email channel, exactly like
  :mod:`src.core.shutdown`.
* :class:`ProgressScope` — a per-turn handle used to set stages.  Deep
  code (skills, orchestrators) reaches the current scope through the
  :func:`current_scope` contextvar rather than a parameter, so instrumenting
  a nested stage does not change any public signature.

Typical wiring — the request pipeline opens a scope and sets stages as it
goes::

    scope = progress_tracker.begin(conversation_id)
    scope.set(ProgressStage.UNDERSTANDING)     # before classifier
    ...
    scope.set(ProgressStage.WRITING)           # before synthesis
    scope.done()                               # badge clears

A skill that wants to report its own stages only needs the ambient helper,
which is a no-op when no turn is active (so unit tests and CLI use are
unaffected)::

    current().set(ProgressStage.FETCHING, detail="loading exit places")

The badge itself is rendered by :func:`render_badge` to a small HTML pill.
It is a pure function of the current :class:`ProgressUpdate`, so it is
directly testable and reused by both the Gradio badge and the JSON
``GET /status`` endpoint.

⚠️ The store is keyed by ``conversation_id`` but the Gradio UI uses a
single fixed id (``"gradio-main"``), so for the local chat UI this is a
single shared badge.  That matches how Gradio routes today; per-user badges
would need a real per-session id threaded through the chat handler.
"""

from __future__ import annotations

import contextvars
import html
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProgressStage(str, Enum):
    """Canonical stages a request moves through.

    ``IDLE`` is the resting state (badge hidden).  ``DONE`` is a terminal
    success state that renders briefly before the scope is closed.  Every
    other value is a working state with a label/colour/icon.
    """

    IDLE = "idle"
    UNDERSTANDING = "understanding"      # classifier / intent LLM
    RECALLING = "recalling"              # RAG + wiki + memory
    SEARCHING = "searching"              # web search
    WORKING = "working"                  # a skill is doing real work
    ROUTING = "routing"                  # choosing a route / exits / stops
    FETCHING = "fetching"                # pulling remote details (POI, etc.)
    ASKING = "asking"                    # waiting on a user reply
    ADJUSTING = "adjusting"              # reacting to that reply
    WRITING = "writing"                  # synthesis LLM
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class StageSpec:
    """Presentation metadata for a single stage."""

    label: str
    icon: str
    colour: str          # accent colour for the pill
    badge_colour: str    # solid background for the badge


# Canonical stage presentation.  Colours are chosen to stay legible on the
# default light/dark Gradio themes.
STAGE_SPECS: dict[ProgressStage, StageSpec] = {
    ProgressStage.IDLE: StageSpec("Idle", "·", "#9aa0a6", "transparent"),
    ProgressStage.UNDERSTANDING: StageSpec(
        "Understanding your message", "🧭", "#4a6fa5", "#dbe7f5"
    ),
    ProgressStage.RECALLING: StageSpec(
        "Trying to remember", "🧠", "#6a5acd", "#e8e4f7"
    ),
    ProgressStage.SEARCHING: StageSpec(
        "Searching the web", "🌐", "#1f7a5c", "#d9f0e6"
    ),
    ProgressStage.WORKING: StageSpec(
        "Working on it", "⚙️", "#8a6d1f", "#f5ecd6"
    ),
    ProgressStage.ROUTING: StageSpec(
        "Planning the route", "🛣️", "#a35a1f", "#f7e6d6"
    ),
    ProgressStage.FETCHING: StageSpec(
        "Fetching details", "📡", "#1f6f8a", "#d9ecf3"
    ),
    ProgressStage.ASKING: StageSpec(
        "Waiting for your answer", "❓", "#8a3f6a", "#f5e0ea"
    ),
    ProgressStage.ADJUSTING: StageSpec(
        "Adjusting your plan", "🔁", "#5c7a1f", "#e8f0d6"
    ),
    ProgressStage.WRITING: StageSpec(
        "Writing a response", "✍️", "#3f6a8a", "#dde8f0"
    ),
    ProgressStage.DONE: StageSpec("Done", "✅", "#1f7a3f", "#d9f0e0"),
    ProgressStage.FAILED: StageSpec("Something went wrong", "⚠️", "#a33", "#f5dcdc"),
}

#: How long a terminal stage stays visible before the badge hides itself.
TERMINAL_LINGER_S = 2.0


@dataclass
class ProgressUpdate:
    """An immutable-ish snapshot of one conversation's current progress."""

    stage: ProgressStage = ProgressStage.IDLE
    detail: str = ""
    conversation_id: str = ""
    started_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    #: Monotonic write counter.  ``updated_at`` alone is **not** a reliable
    #: ordering key: on Windows ``time.monotonic()`` has ~15 ms granularity,
    #: so two writes in quick succession routinely share a timestamp and
    #: "which conversation is most recent?" becomes a coin flip.  The badge
    #: reads exactly that, so ordering uses this counter instead.
    seq: int = 0

    @property
    def spec(self) -> StageSpec:
        return STAGE_SPECS.get(self.stage, STAGE_SPECS[ProgressStage.IDLE])

    @property
    def elapsed(self) -> float:
        """Seconds since this turn started.

        Measured against **now**, not against ``updated_at``.  Using
        ``updated_at`` here froze the number the instant a stage went
        quiet — a live request sitting in one long LLM call reported the
        same ``elapsed_s`` forever, which is exactly the stall a progress
        indicator exists to reveal.
        """
        return max(0.0, time.monotonic() - self.started_at)

    def is_terminal(self) -> bool:
        return self.stage in (ProgressStage.DONE, ProgressStage.FAILED)

    def is_busy(self) -> bool:
        """True while the app is actually doing work.

        Excludes :attr:`ProgressStage.ASKING`, which is visible but *not*
        busy — the app is blocked on the user, so a pulse would wrongly
        imply it is still computing.
        """
        return (
            not self.is_terminal()
            and self.stage not in (ProgressStage.IDLE, ProgressStage.ASKING)
        )

    def visible(self, now: float | None = None) -> bool:
        """Whether the badge should be drawn for this update right now.

        Working stages are always visible.  Terminal stages linger for
        :data:`TERMINAL_LINGER_S` and then hide, so the user sees "Done"
        land just before the answer and it does not stick around forever.
        """
        if self.stage is ProgressStage.IDLE:
            return False
        if self.is_terminal():
            now = now if now is not None else time.monotonic()
            return (now - self.updated_at) <= TERMINAL_LINGER_S
        return True

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form used by ``GET /status`` and tests."""
        spec = self.spec
        return {
            "stage": self.stage.value,
            "label": spec.label,
            "icon": spec.icon,
            "colour": spec.colour,
            "detail": self.detail,
            "conversation_id": self.conversation_id,
            "elapsed_s": round(self.elapsed, 2),
            "seq": self.seq,
            "terminal": self.is_terminal(),
            "busy": self.is_busy(),
            "visible": self.visible(),
        }


class ProgressScope:
    """Per-turn handle used to set the current stage.

    Obtained from :meth:`ProgressTracker.begin`.  ``set`` is the workhorse;
    the rest are conveniences.  All methods are safe to call from any
    thread and never raise — progress reporting must never break a turn.
    """

    def __init__(self, tracker: "ProgressTracker", conversation_id: str,
                 started_at: float | None = None) -> None:
        self._tracker = tracker
        self.conversation_id = conversation_id
        self._token: contextvars.Token | None = None
        self._closed = False
        self._started_at = started_at if started_at is not None else time.monotonic()

    # -- contextvar plumbing ------------------------------------------------

    def __enter__(self) -> "ProgressScope":
        self._token = _CURRENT_SCOPE.set(self)
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Leave the ambient context and clear the badge."""
        if self._closed:
            return
        self._closed = True
        if self._token is not None:
            try:
                _CURRENT_SCOPE.reset(self._token)
            except ValueError:  # pragma: no cover - different context
                _CURRENT_SCOPE.set(None)
            self._token = None
        # End the turn.  If the turn deliberately parked on a terminal
        # stage (DONE/FAILED) or on ASKING — an orchestrator waiting for a
        # user reply — leave that in place rather than stamping DONE over
        # it.  The next turn's begin() will clear a stale ASKING.
        existing = self._tracker.current(self.conversation_id)
        parked = existing is not None and (
            existing.is_terminal() or existing.stage is ProgressStage.ASKING
        )
        if not parked:
            # Park at DONE so it lingers briefly, then hides.
            self._tracker._write(self.conversation_id, ProgressStage.DONE, "")

    # -- reporting ----------------------------------------------------------

    def set(self, stage: ProgressStage, detail: str = "") -> None:
        if self._closed:
            return
        self._tracker._write(self.conversation_id, stage, detail)

    def working(self, detail: str = "") -> None:
        self.set(ProgressStage.WORKING, detail)

    def done(self, detail: str = "") -> None:
        self.set(ProgressStage.DONE, detail)

    def fail(self, detail: str = "") -> None:
        self.set(ProgressStage.FAILED, detail)

    def clear(self) -> None:
        self._tracker._write(self.conversation_id, ProgressStage.IDLE, "")


class ProgressTracker:
    """Thread-safe, process-wide store of per-conversation progress."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_conversation: dict[str, ProgressUpdate] = {}
        self._seq = 0

    def begin(self, conversation_id: str) -> ProgressScope:
        """Open a new turn's scope for ``conversation_id``.

        The returned scope is also registered as the ambient current scope
        (via ``with scope:``) so nested code can report without plumbing.
        """
        scope = ProgressScope(self, conversation_id)
        # Seed the store so a badge appears immediately (UNDERSTANDING is
        # the first real stage and set almost right away by the pipeline).
        self._write(conversation_id, ProgressStage.UNDERSTANDING, "")
        return scope

    def _write(self, conversation_id: str, stage: ProgressStage,
               detail: str) -> None:
        with self._lock:
            self._seq += 1
            prior = self._by_conversation.get(conversation_id)
            started = prior.started_at if prior else time.monotonic()
            if prior is not None and prior.stage in (
                ProgressStage.DONE, ProgressStage.FAILED, ProgressStage.IDLE
            ):
                # A new turn starts fresh timing.
                started = time.monotonic()
            self._by_conversation[conversation_id] = ProgressUpdate(
                stage=stage,
                detail=detail,
                conversation_id=conversation_id,
                started_at=started,
                updated_at=time.monotonic(),
                seq=self._seq,
            )

    def current(self, conversation_id: str | None = None) -> ProgressUpdate | None:
        """Latest update for ``conversation_id``.

        With no id, returns the most recently updated conversation (the one
        the local UI cares about), ordered by the write counter rather than
        by wall clock.  Returns ``None`` if nothing is tracked.
        """
        with self._lock:
            if conversation_id is not None:
                return self._by_conversation.get(conversation_id)
            if not self._by_conversation:
                return None
            return max(
                self._by_conversation.values(), key=lambda u: u.seq
            )

    def reset(self) -> None:
        """Clear all tracked progress.  For tests."""
        with self._lock:
            self._by_conversation.clear()


#: Process-wide tracker, mirroring :mod:`src.core.shutdown`'s singleton.
progress_tracker = ProgressTracker()

#: Ambient current scope, so nested code can reach it without a parameter.
_CURRENT_SCOPE: contextvars.ContextVar[ProgressScope | None] = (
    contextvars.ContextVar("cora_progress_scope", default=None)
)


def current() -> "ProgressScope | None":
    """The active :class:`ProgressScope`, or ``None`` outside a turn.

    Safe to call from anywhere.  Instrumented code should guard with
    ``if scope := current():`` so behaviour is unchanged when no turn is
    active (unit tests, CLI, background jobs).
    """
    return _CURRENT_SCOPE.get()


def current_set(stage: ProgressStage, detail: str = "") -> None:
    """Set the current stage if a turn is active; otherwise a no-op."""
    scope = _CURRENT_SCOPE.get()
    if scope is not None:
        scope.set(stage, detail)


def awaiting_user() -> bool:
    """True when the turn just ended on a question to the user.

    Lets the *next* turn label itself as a reply rather than a fresh
    request, so a multi-turn flow reads "Adjusting your plan" instead of
    restarting at "Understanding your message".  False outside a turn.

    Reads through the **ambient scope's own tracker** (not the module
    singleton) so the helper is correct for any tracker, which is what
    makes it testable in isolation.
    """
    scope = _CURRENT_SCOPE.get()
    if scope is None:
        return False
    update = scope._tracker.current(scope.conversation_id)
    return update is not None and update.stage is ProgressStage.ASKING


def render_badge(update: ProgressUpdate | None, *, now: float | None = None) -> str:
    """Render a stage to a small self-contained HTML pill.

    Pure function of ``update`` — used by the Gradio badge (via a timer)
    and reused in tests.  Returns a hidden/empty string when there is
    nothing to show, so callers can render it unconditionally.
    """
    if update is None or not update.visible(now):
        return ""

    spec = update.spec
    label = html.escape(spec.label)
    icon = html.escape(spec.icon)
    # Detail is free text from stage code; escape it before embedding.
    detail_html = ""
    if update.detail:
        detail_html = (
            f'<span style="opacity:.75;margin-left:.4em">'
            f"— {html.escape(update.detail)}</span>"
        )
    # A subtle pulse signals "still working" while the stage is live.  A
    # waiting-on-user badge deliberately does not pulse — nothing is being
    # computed until the user replies.
    anim = (
        "animation:cora-pulse 1.2s ease-in-out infinite;"
        if update.is_busy()
        else ""
    )
    return (
        f'<div style="display:inline-flex;align-items:center;gap:.35em;'
        f'padding:.3em .7em;border-radius:999px;'
        f'background:{spec.badge_colour};color:{spec.colour};'
        f'font-size:.9em;font-weight:600;border:1px solid {spec.colour}33;'
        f'{anim}">'
        f"<span>{icon}</span><span>{label}</span>{detail_html}"
        f"</div>"
        f"<style>@keyframes cora-pulse{{0%,100%{{opacity:1}}"
        f"50%{{opacity:.55}}}}</style>"
    )

# Accent for the plugin-mode pill.  Deliberately not a ``ProgressStage``: this
# is not a stage of the current turn — it is a fact about the conversation that
# outlives the turn, and giving it a stage would put it inside ``ProgressScope``
# where it would be torn down at end of turn.
_MODE_COLOUR = "#4a7a5a"
_MODE_BADGE_COLOUR = "#dff0e4"
# Orchestrators get their own accent.  They are a different kind of thing
# from a skill plugin: a skill mode is declined by ``owns_message``, whereas an
# orchestrator takes the message *before* the classifier runs.  Colour-coding
# them apart means the badge itself tells the user which kind of stickiness
# they are in, and an orchestrator badge is not mistaken for a skill that
# might decline their next message.
_ORCH_MODE_COLOUR = "#7a5a2a"
_ORCH_MODE_BADGE_COLOUR = "#f5ead9"


def render_mode_badge(mode: Any) -> str:
    """Render the active plugin mode as a small HTML pill.

    A **pure** function of *mode*, like :func:`render_badge`.  Returns ``""``
    when there is no mode, so the caller can render it unconditionally.

    ⚠️ **Must not embed anything that changes over time.**  The caller
    repaints on a timer and skips the DOM write only when the rendered string
    is byte-identical to last time (see ``_tick_progress`` in ``main.py``).  A
    badge containing a live elapsed counter would therefore repaint every tick
    forever.  ``render_badge`` omits elapsed time for the same reason.

    ⚠️ **Must not pulse.**  The progress badge pulses because work is
    happening; a mode is a state, and a pulsing "road trip mode" would imply
    the app is still computing when it is actually waiting on the user.

    Reads the process-level mirror (:func:`~src.conversation.state.current_mode`)
    rather than a ``Conversation``, because the repainting timer has no handle
    on the conversation.  Display only — routing never reads this.
    """
    name = getattr(mode, "name", "") or ""
    if not name:
        return ""
    # Phase names are persisted identifiers ("initial_planning"), so they
    # arrive with machine separators.  Humanise for display only — the
    # identifier itself is never shown and never round-tripped.
    reason = (getattr(mode, "reason", "") or "").replace("_", " ")
    kind = getattr(mode, "kind", "") or "skill"
    is_orch = kind == "orchestrator"

    pretty = name.replace("_", " ")
    label = f"{pretty} mode" if not is_orch else f"{pretty} workflow"
    # ⚠️ The hint is kind-specific on purpose.  For a skill mode "never mind"
    # is accurate — the plugin declines and re-dispatches.  For an
    # orchestrator it is not: it intercepts ahead of the classifier, and only
    # the abandon patterns ("never mind", "stop shopping") release it.  Telling
    # an orchestrator user to type that is fine, but promising a skill-style
    # decline would be a lie about the routing.
    hint = (
        "say <em>never mind</em> to switch"
        if not is_orch else
        "in progress — say <em>never mind</em> to end"
    )
    icon = "🛒" if is_orch else "🧭"
    colour = _ORCH_MODE_COLOUR if is_orch else _MODE_COLOUR
    badge_colour = _ORCH_MODE_BADGE_COLOUR if is_orch else _MODE_BADGE_COLOUR

    parts = [f"<span>{icon}</span><span>{html.escape(label)}</span>"]
    if reason:
        parts.append(
            f'<span style="opacity:.7;margin-left:.4em">'
            f"— {html.escape(reason)}</span>"
        )
    parts.append(
        f'<span style="opacity:.6;margin-left:.5em;font-weight:400">'
        f"({hint})</span>"
    )
    return (
        f'<div style="display:inline-flex;align-items:center;gap:.35em;'
        f'padding:.25em .6em;border-radius:999px;'
        f'background:{badge_colour};color:{colour};'
        f'font-size:.85em;font-weight:600;border:1px solid {colour}33;'
        f'margin-top:.35em">'
        + "".join(parts)
        + "</div>"
    )