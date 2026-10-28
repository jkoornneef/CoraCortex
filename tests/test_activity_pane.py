"""Activity ring buffer for the Gradio activity pane.

The pane answers "is it hung or iterating?" while a turn runs, so two
properties matter more than pretty text:

1. **Always on.** Unlike the console trace (``CORA_TRACE_LLM``), every hop
   must land in the buffer — a UI that only appears with a debug flag is
   useless for the normal wait.
2. **Never raise.** The buffer is written from inside ``trace_call``, which
   runs inside ``llm_call``; a throw there would replace a real LLM failure
   with an internal one.
"""

from __future__ import annotations

import time

from src.llm import llm_trace
from src.llm.llm_trace import (
    _clip,
    activity_has_waiting,
    activity_push_done,
    activity_push_start,
    activity_reset,
    activity_snapshot,
    trace_call,
)
from src.ui.chat_pane import (
    DEFAULT_ACTIVITY_H,
    MIN_ACTIVITY_H,
    render_activity,
)


def setup_function():
    activity_reset()


def teardown_function():
    activity_reset()


# ── ring buffer ──────────────────────────────────────────────────────────


def test_push_start_then_done_marks_the_hop():
    activity_push_start(1, "synthesis", "ollama/qwen", "Write a reply …")
    hops = activity_snapshot()
    assert len(hops) == 1
    assert hops[0]["status"] == "waiting"
    assert hops[0]["label"] == "synthesis"
    assert "Write a reply" in hops[0]["prompt"]

    activity_push_done(1, "The answer is 42.", 1.25)
    hops = activity_snapshot()
    assert hops[0]["status"] == "done"
    assert "42" in hops[0]["reply"]
    assert hops[0]["elapsed_s"] == 1.25
    assert activity_has_waiting() is False


def test_waiting_elapsed_is_live():
    activity_push_start(2, "analysis", "m", "compare A vs B")
    hops = activity_snapshot()
    assert hops[0]["elapsed_s"] >= 0.0
    # started_at is wall-clock so the timer can compute a live value.
    assert hops[0]["started_at"] <= time.time()


def test_buffer_is_bounded():
    for i in range(llm_trace.UI_MAX_EVENTS + 10):
        activity_push_start(i, "synthesis", "m", f"prompt {i}")
        activity_push_done(i, "ok", 0.1)
    hops = activity_snapshot()
    assert len(hops) == llm_trace.UI_MAX_EVENTS
    # Newest survives; oldest falls off.
    assert hops[-1]["n"] == llm_trace.UI_MAX_EVENTS + 9


def test_trace_call_feeds_the_buffer_even_with_console_off(monkeypatch):
    """The pane must work without CORA_TRACE_LLM=1."""
    monkeypatch.setattr(llm_trace, "ON", False)
    activity_reset()
    with trace_call("synthesis", "ollama/qwen", "prompt body", system="sys"):
        pass
    hops = activity_snapshot()
    assert len(hops) == 1
    assert hops[0]["label"] == "synthesis"
    assert hops[0]["status"] == "done"


def test_never_raises_on_junk():
    activity_push_start(3, None, None, None, None)  # type: ignore[arg-type]
    activity_push_done(3, None, float("nan"))  # type: ignore[arg-type]
    activity_push_done(999, "orphan", 1.0)  # unknown n is a no-op
    assert len(activity_snapshot()) == 1


# ── clip / render ────────────────────────────────────────────────────────


def test_ui_clip_is_head_and_tail():
    text = "HEAD" + ("x" * 500) + "TAIL"
    out = llm_trace._ui_clip(text, 40, head=True)
    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert "chars" in out


def test_render_activity_escapes_html():
    html = render_activity(
        [{"n": 1, "label": "<script>", "model": "m", "status": "done",
          "prompt": "<b>p</b>", "reply": "r", "elapsed_s": 1.0}],
        stage_html="",
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_render_activity_includes_stage_and_waiting_icon():
    html = render_activity(
        [{"n": 2, "label": "synthesis", "model": "m", "status": "waiting",
          "prompt": "…", "reply": "", "elapsed_s": 3.0}],
        stage_html='<div class="pill">Writing</div>',
    )
    assert "Writing" in html
    assert "cora-hop-waiting" in html
    assert "3.0s" in html


def test_render_activity_empty_is_quiet():
    assert "Waiting" in render_activity([], "")


def test_css_and_js_share_the_default_height():
    from src.ui.chat_pane import CHAT_PANE_CSS, CHAT_PANE_JS

    assert str(DEFAULT_ACTIVITY_H) in CHAT_PANE_CSS
    assert str(MIN_ACTIVITY_H) in CHAT_PANE_JS
    assert "--cora-activity-h" in CHAT_PANE_CSS
    assert "cora_splitter" in CHAT_PANE_JS
