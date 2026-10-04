"""TEMPORARY debugging aid: print LLM prompts and replies to the console.

Turn on with:  $env:CORA_TRACE_LLM=1

Delete this file and its three hooks in llm_call.py when done debugging.
"""

import itertools
import os
import threading
import time
from contextlib import contextmanager

ON = os.getenv("CORA_TRACE_LLM", "").strip() not in {"", "0", "false", "no"}

_ids = itertools.count(1)
_lock = threading.Lock()


def _say(line=""):
    # Never raise. This runs inside llm_call, so a broken print would replace
    # the real error with an I/O one.
    try:
        with _lock:
            print(line, flush=True)
    except Exception:
        pass


@contextmanager
def trace_call(label, model, prompt, system=None):
    """Print the prompt going in, the reply head and timing coming out."""
    n = next(_ids)
    t0 = time.monotonic()
    if ON:
        _say()
        _say(f"--- LLM #{n} {time.strftime('%H:%M:%S')} [{label}] {model}")
        for tag, body in (("system", system), ("prompt", prompt)):
            if body:
                _say(f"  {tag}:")
                for line in body.strip().splitlines():
                    _say(f"    {line}")
        _say("  ...waiting")

    info = {}
    try:
        yield info
    finally:
        # If the process dies mid-call this never runs, so the console is left
        # showing "...waiting" with no DONE line under it.
        if ON:
            secs = time.monotonic() - t0
            _say(f"--- LLM #{n} DONE {time.strftime('%H:%M:%S')} {secs:.2f}s")
            reply = str(info.get("response") or "").strip()
            for line in (reply[:400] or "(empty)").splitlines():
                _say(f"    > {line}")
