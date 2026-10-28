"""Console trace of every LLM prompt and reply -- opt-in debugging aid.

Turn on with::

    $env:CORA_TRACE_LLM=1

Then every call made through :func:`src.llm.llm_call.llm_call` prints the
prompt on the way in and the reply head plus elapsed time on the way out::

    === LLM #7 14:02:11 [synthesis] ollama/qwen3.5:latest
      -- prompt:
         ...
      ... waiting
    === LLM #7 DONE 14:02:58 47.12s
         > {"response": "..."}

Independently of that console switch, every hop is also pushed into a small
in-memory activity ring buffer (:func:`activity_snapshot`) that the Gradio
activity pane polls — that feed answers "is it hung or iterating?" while a
turn runs, so it is always on and never written to disk.

Why this exists
---------------
When a turn routes the wrong way -- a request that should have activated an
orchestrator instead landing on a skill -- the log tells you *that* it
misrouted but not *why*.  The cause is nearly always visible in the prompt
the model actually received: a rule that contradicts itself, an example that
drifted, or a system prompt that out-shouts the instruction you meant.
Reading the prompt is the only way to see it.

Design constraints
------------------
**Never raise.**  This runs *inside* ``llm_call``.  A tracer that throws
replaces the real failure with an I/O one, hiding the bug you turned it on to
investigate.  Every write is guarded.

**Never die on encoding.**  The Windows console defaults to cp1252, which
cannot encode ``->``, ``--`` or an em dash, and these prompts are full of
them.  A naive ``print()`` raises ``UnicodeEncodeError``; the obvious
``except Exception: pass`` then *silently swallows the whole trace*, which
looks exactly like tracing not working.  So the fallback is not "give up" --
it re-emits the same text with ``backslashreplace`` so the trace always
appears, with unencodable glyphs shown as ``\\u2192``.

**Bounded.**  Some prompts (RAG-grounded synthesis) run to tens of thousands
of characters.  Dumping them whole buries the console.  Prompts are
truncated head+tail rather than head-only: the rules live at the top and the
actual user query at the bottom, so the two halves that explain a misroute
are the two halves that survive.  The elision carries a character count so it
cannot be mistaken for the real text.

Environment variables
---------------------
``CORA_TRACE_LLM``
    Master switch.  Truthy traces; ``0``/``false``/``no``/``off``/empty off.
``CORA_TRACE_PROMPT_CHARS``
    Max characters of each prompt/system block (default 4000).
``CORA_TRACE_REPLY_CHARS``
    Max characters of each reply (default 1200).
``CORA_TRACE_LABEL``
    Optional substring filter -- trace only calls whose ``label`` (the model
    route, e.g. ``synthesis``) contains this.  Useful when you care about one
    stage of a busy app.
``CORA_TRACE_FILE``
    Optional JSONL telemetry sink (e.g. ``data/llm_traces.jsonl``).  One
    JSON line per completed call: timestamp, label, model, char counts,
    elapsed seconds, tools.  Written for EVERY call regardless of ``ON``
    or ``CORA_TRACE_LABEL`` -- the file is data for the routing optimizer
    (context floors, quality gates, ``simulate --log``), not console
    decoration.  Never raises; a broken path degrades to no data.
``CORA_TRACE_PROMPTS``
    Opt-IN full-body capture on the JSONL sink (default off): adds the
    actual ``prompt`` and ``system`` text to each record.  The quality
    gates (plan TASK-042) replay these to compare candidates against the
    home model; char counts alone cannot.  Off by default because prompts
    contain personal context -- the file stays small and private unless
    the operator asks for more.
``CORA_TRACE_ANALYSIS_PROMPTS``
    Opt-in capture of analysis prompt/system bodies only. If no
    ``CORA_TRACE_FILE`` is set, writes to ``data/llm_traces.jsonl``.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import threading
import time
from contextlib import contextmanager

ON = os.getenv("CORA_TRACE_LLM", "").strip().lower() not in {
    "", "0", "false", "no", "off",
}


def _int_env(name: str, default: int) -> int:
    """Read *name* as a positive int, falling back to *default*."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


PROMPT_CHARS = _int_env("CORA_TRACE_PROMPT_CHARS", 4000)
REPLY_CHARS = _int_env("CORA_TRACE_REPLY_CHARS", 1200)

LABEL_FILTER = os.getenv("CORA_TRACE_LABEL", "").strip()

ANALYSIS_PROMPTS = os.getenv("CORA_TRACE_ANALYSIS_PROMPTS", "").strip().lower() in {
    "1", "true", "yes", "on",
}

#: Optional JSONL telemetry sink.  Independent of ``ON``: the file can be
#: written with the console trace off.  Read at import like the other
#: switches; tests monkeypatch this module attribute directly.
TRACE_FILE = os.getenv("CORA_TRACE_FILE", "").strip()
if ANALYSIS_PROMPTS and not TRACE_FILE:
    TRACE_FILE = "data/llm_traces.jsonl"

#: Opt-in full-body capture for the JSONL sink (quality gates replay
#: these).  Read at import like the other switches; default OFF because
#: prompts carry personal context.
PROMPTS_IN_TRACE = os.getenv("CORA_TRACE_PROMPTS", "").strip().lower() in {
    "1", "true", "yes", "on",
}

_ids = itertools.count(1)
_lock = threading.Lock()


def _say(line: str = "") -> None:
    """Write one line to the console, never raising.

    The cp1252 trap above is why this is not a bare ``print``: on failure it
    retries through the raw buffer with ``backslashreplace`` so the trace
    still appears rather than vanishing.
    """
    try:
        with _lock:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                buf = getattr(sys.stdout, "buffer", None)
                if buf is None:
                    return
                buf.write(
                    (line + "\n").encode(
                        sys.stdout.encoding or "utf-8", "backslashreplace"
                    )
                )
                buf.flush()
    except Exception:
        # Last resort.  A broken tracer must never break a real call.
        pass


def _write_record(record: dict) -> None:
    """Append one JSON line to ``TRACE_FILE``.  Never raises.

    Append-mode writes of single short lines are atomic enough on NTFS and
    POSIX for a diagnostic log; the sink is best-effort by contract.
    """
    if not TRACE_FILE:
        return
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with open(TRACE_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _clip(body: str, limit: int, *, head: bool = True) -> list[str]:
    """Render *body* as lines, eliding the middle if it exceeds *limit*.

    Prompts keep both ends (``head=True``); a reply keeps only the head,
    because a truncated JSON reply is only useful from the start.
    """
    text = body.strip()
    if len(text) <= limit:
        return text.splitlines() or [""]

    marker = f"\n... [{len(text) - limit} chars elided] ...\n"
    if head:
        half = max(limit // 2, 1)
        chunk = text[:half] + marker + text[-half:]
    else:
        chunk = text[:limit] + marker
    return chunk.splitlines()


# ── Activity ring buffer (Gradio pane) ───────────────────────────────────
# Separate from the console trace above: the UI wants every hop (not gated
# on CORA_TRACE_LLM), shorter clips so several hops fit on screen, and a
# live "still waiting?" answer the 0.5s timer can poll.  In-memory only —
# never written to disk.

#: Max characters of a hop's prompt/system shown in the activity pane.
UI_PROMPT_CHARS = 240
#: Max characters of a hop's reply shown in the activity pane.
UI_REPLY_CHARS = 160
#: Bounded history. A busy shopping turn can fire a dozen calls; older hops
#: fall off the top so the pane stays a "recent activity" view, not a log.
UI_MAX_EVENTS = 40

_activity: list[dict] = []
_activity_lock = threading.Lock()


def _ui_clip(body: str, limit: int, *, head: bool = True) -> str:
    """One-line-ish clip for the activity pane. Never raises."""
    try:
        text = str(body or "").strip()
        if not text:
            return ""
        if len(text) <= limit:
            return text
        marker = f" …[{len(text) - limit} chars]… "
        if head:
            half = max(limit // 2, 1)
            return text[:half] + marker + text[-half:]
        return text[:limit] + marker
    except Exception:
        return ""


def activity_reset() -> None:
    """Clear the pane (tests / explicit user clear). Never raises."""
    try:
        with _activity_lock:
            _activity.clear()
    except Exception:
        pass


def activity_push_start(n: int, label, model, prompt, system=None) -> None:
    """Record an in-flight LLM hop. Always on; never raises."""
    try:
        # Prefer the user prompt; prepend a short system head only when
        # there is no prompt (some plugin paths pass system only).
        body = str(prompt or "").strip() or str(system or "").strip()
        excerpt = _ui_clip(body, UI_PROMPT_CHARS, head=True)
        event = {
            "n": int(n),
            "label": str(label or "llm"),
            "model": str(model or ""),
            "status": "waiting",
            "prompt": excerpt,
            "reply": "",
            "started_at": time.time(),
            "elapsed_s": 0.0,
        }
        with _activity_lock:
            _activity.append(event)
            while len(_activity) > UI_MAX_EVENTS:
                _activity.pop(0)
    except Exception:
        pass


def activity_push_done(n: int, reply, elapsed_s: float) -> None:
    """Mark hop *n* finished with its reply head. Never raises."""
    try:
        with _activity_lock:
            for event in reversed(_activity):
                if event.get("n") == int(n):
                    event["status"] = "done"
                    event["reply"] = _ui_clip(str(reply or ""), UI_REPLY_CHARS, head=False)
                    event["elapsed_s"] = float(elapsed_s or 0.0)
                    return
    except Exception:
        pass


def activity_snapshot() -> list[dict]:
    """Copy of recent hops, oldest first, with live elapsed for waiters."""
    try:
        now = time.time()
        with _activity_lock:
            out = []
            for event in _activity:
                item = dict(event)
                if item.get("status") == "waiting":
                    item["elapsed_s"] = max(0.0, now - float(item.get("started_at") or now))
                out.append(item)
            return out
    except Exception:
        return []


def activity_has_waiting() -> bool:
    """True while at least one hop is still in flight."""
    try:
        with _activity_lock:
            return any(e.get("status") == "waiting" for e in _activity)
    except Exception:
        return False


@contextmanager
def trace_call(label, model, prompt, system=None, tools=None):
    """Print the prompt going in, the reply head and the timing coming out.

    Yields a dict; callers may stuff ``response``/``model``/``tools`` into it
    (which :func:`src.llm.llm_call._trace_done` does at each return).  Tools
    are reported on the DONE line rather than the header because ``llm_call``
    resolves them *after* opening this block.
    """
    wanted = bool(ON) and (not LABEL_FILTER or LABEL_FILTER in (label or ""))
    n = next(_ids)
    t0 = time.monotonic()

    # Activity pane sees every hop, regardless of the console gate — this
    # is the "is it hung or iterating?" feed, not the debug dump.
    activity_push_start(n, label, model, prompt, system)

    if wanted:
        _say()
        _say(f"=== LLM #{n} {time.strftime('%H:%M:%S')} [{label}] {model}")
        for tag, body in (("system", system), ("prompt", prompt)):
            if body:
                _say(f"  -- {tag}:")
                for line in _clip(body, PROMPT_CHARS, head=True):
                    _say(f"     {line}")
        _say("  ... waiting")

    info: dict = {}
    try:
        yield info
    finally:
        # If the process dies mid-call this never runs, so the console is
        # left showing "... waiting" with no DONE line under it.  That
        # dangling marker is the intended "was the process killed?" signal,
        # so it is deliberately not cleaned up.
        secs = time.monotonic() - t0
        activity_push_done(n, info.get("response") or "", secs)
        # Telemetry record: written for every call when the sink is set,
        # regardless of the console gate above -- the file is data, the
        # console is decoration.
        if TRACE_FILE:
            reply_text = str(info.get("response") or "")
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "n": n,
                "label": label or "",
                "model": model or "",
                "prompt_chars": len(prompt or ""),
                "system_chars": len(system or ""),
                "prompt_tokens": (len((system or "") + (prompt or "")) + 3) // 4,
                "prompt_tokens_source": "chars/4 estimate",
                "output_label": label or "",
                "reply_chars": len(reply_text.strip()),
                "elapsed_s": round(secs, 3),
            }
            if PROMPTS_IN_TRACE or (ANALYSIS_PROMPTS and label == "analysis"):
                record["prompt"] = prompt or ""
                record["system"] = system or ""
            _write_record(record)
        if wanted:
            _say(f"=== LLM #{n} DONE {time.strftime('%H:%M:%S')} {secs:.2f}s")
            tool_names = sorted(
                (x.get("function") or {}).get("name", "?")
                for x in (info.get("tools") or [])
                if isinstance(x, dict)
            )
            if tool_names:
                _say(f"     tools: {', '.join(tool_names)}")
            reply = str(info.get("response") or "").strip()
            if not reply:
                _say("     > (empty)")
            else:
                for line in _clip(reply, REPLY_CHARS, head=False):
                    _say(f"     > {line}")
            _say()
