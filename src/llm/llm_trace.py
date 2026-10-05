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
"""

from __future__ import annotations

import itertools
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
        if wanted:
            secs = time.monotonic() - t0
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
