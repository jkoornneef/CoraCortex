"""Tests for the opt-in LLM console tracer and the request retry policy.

Two things are pinned here, both of which are invisible when broken:

1. **The tracer must never raise and never silently vanish.**  It runs inside
   ``llm_call``; a throw there replaces the real error with an I/O one.  And
   on a cp1252 console a plain ``print`` of a prompt containing an arrow
   raises ``UnicodeEncodeError`` — the trace must still appear.

2. **Not every failure is retryable.**  A timeout is transient and worth
   another attempt; a 400 will fail identically forever, and retrying it just
   spends ``max_retries x timeout`` seconds to reach the same error.  Retrying
   non-transient failures is what made the local-backend timeout look like a
   broken model rather than a slow one.
"""

from __future__ import annotations

import io

import pytest

from src.llm import llm_trace
from src.llm.llm_trace import _clip
from src.llm.llmrequest import (
    _default_timeout,
    _DEFAULT_TIMEOUT,
    _is_retryable,
    _LOCAL_TIMEOUT,
    ChatAgent,
)


# ── _is_retryable ────────────────────────────────────────────────────────

class _Status(Exception):
    """Stand-in for ``openai.APIStatusError``, which carries status_code."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class _Timeout(Exception):
    """Stand-in for ``openai.APITimeoutError``."""


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_not_retryable(status):
    """A malformed/denied request fails the same way forever."""
    assert _is_retryable(_Status(status)) is False


@pytest.mark.parametrize("status", [408, 429])
def test_transient_client_errors_are_retryable(status):
    """408 and 429 are 4xx but transient — worth another attempt."""
    assert _is_retryable(_Status(status)) is True


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_errors_are_retryable(status):
    assert _is_retryable(_Status(status)) is True


def test_timeout_is_retryable():
    """The live 2026-10-05 case: a slow local model, not a broken request."""
    assert _is_retryable(_Timeout("Request timed out.")) is True


def test_unknown_exception_defaults_to_retryable():
    """Never tighten below the old behaviour, which retried everything."""
    assert _is_retryable(RuntimeError("something new")) is True


def test_status_read_from_nested_response():
    """``status_code`` may sit on ``exc.response`` rather than the exception."""
    exc = RuntimeError("no status")
    exc.response = type("R", (), {"status_code": 400})()
    assert _is_retryable(exc) is False


# ── provider-aware timeout defaults ──────────────────────────────────────
#
# The live 2026-10-08 case: the first message after >5 min idle paid a cold
# Ollama model load, blew the old fixed 60s timeout, and retried — ~2.5
# minutes for "how are we today?".  Local backends need cold-load headroom
# by default; hosted ones must stay tight.

def test_local_provider_gets_cold_load_headroom(monkeypatch):
    monkeypatch.delenv("CORA_LLM_TIMEOUT", raising=False)
    assert _default_timeout("ollama") == _LOCAL_TIMEOUT
    assert _LOCAL_TIMEOUT > _DEFAULT_TIMEOUT


def test_hosted_provider_stays_tight(monkeypatch):
    monkeypatch.delenv("CORA_LLM_TIMEOUT", raising=False)
    assert _default_timeout("openai") == _DEFAULT_TIMEOUT


def test_env_override_wins_for_every_provider(monkeypatch):
    """CORA_LLM_TIMEOUT is the operator's single dial — it must stay predictable."""
    monkeypatch.setenv("CORA_LLM_TIMEOUT", "42")
    assert _default_timeout("ollama") == 42
    assert _default_timeout("openai") == 42


def test_chat_agent_ollama_uses_local_default(monkeypatch):
    monkeypatch.delenv("CORA_LLM_TIMEOUT", raising=False)
    agent = ChatAgent(provider="ollama")
    assert float(agent.client.timeout) == float(_LOCAL_TIMEOUT)


def test_chat_agent_explicit_timeout_still_wins(monkeypatch):
    monkeypatch.setenv("CORA_LLM_TIMEOUT", "42")
    agent = ChatAgent(provider="ollama", timeout=7)
    assert float(agent.client.timeout) == 7.0


# ── _clip ────────────────────────────────────────────────────────────────

def test_clip_leaves_short_text_alone():
    assert _clip("hello", 100) == ["hello"]


def test_clip_keeps_both_ends_of_a_long_prompt():
    """Head+tail, because the rules are at the top and the query at the bottom.

    Head-only would drop the user query — the one part that explains most
    misroutes.
    """
    text = "RULES-AT-TOP " + ("x" * 500) + " USER-QUERY-AT-BOTTOM"
    out = "\n".join(_clip(text, 100))
    assert "RULES-AT-TOP" in out
    assert "USER-QUERY-AT-BOTTOM" in out
    assert "chars elided" in out


def test_clip_reply_keeps_only_the_head():
    """A truncated JSON reply is only useful from the start."""
    text = "HEAD-OF-REPLY " + ("y" * 500) + " TAIL-OF-REPLY"
    out = "\n".join(_clip(text, 100, head=False))
    assert "HEAD-OF-REPLY" in out
    assert "TAIL-OF-REPLY" not in out
    assert "chars elided" in out


def test_clip_empty_body_returns_single_blank_line():
    assert _clip("   ", 100) == [""]


# ── trace_call ───────────────────────────────────────────────────────────

def test_trace_is_silent_when_disabled(monkeypatch, capsys):
    monkeypatch.setattr(llm_trace, "ON", False)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")
    with llm_trace.trace_call("synthesis", "ollama/m", "prompt body"):
        pass
    assert capsys.readouterr().out == ""


def test_trace_prints_prompt_and_reply(monkeypatch, capsys):
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")
    with llm_trace.trace_call("synthesis", "ollama/m", "the prompt") as info:
        info["response"] = "the reply"
    out = capsys.readouterr().out
    assert "the prompt" in out
    assert "the reply" in out
    assert "synthesis" in out
    assert "DONE" in out


def test_trace_reports_empty_reply_rather_than_nothing(monkeypatch, capsys):
    """An empty response must be visible — silence looks like a lost trace."""
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")
    with llm_trace.trace_call("synthesis", "ollama/m", "p"):
        pass
    assert "(empty)" in capsys.readouterr().out


def test_trace_lists_tools(monkeypatch, capsys):
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")
    tools = [
        {"type": "function", "function": {"name": "web_search"}},
        {"type": "function", "function": {"name": "todo_ops"}},
    ]
    with llm_trace.trace_call("synthesis", "ollama/m", "p") as info:
        info["tools"] = tools
    out = capsys.readouterr().out
    assert "todo_ops" in out and "web_search" in out


def test_label_filter_selects_one_route(monkeypatch, capsys):
    """CORA_TRACE_LABEL narrows the trace to the stage being debugged."""
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "synthesis")
    with llm_trace.trace_call("analysis", "ollama/a", "analysis-prompt"):
        pass
    assert capsys.readouterr().out == ""
    with llm_trace.trace_call("synthesis", "ollama/s", "synth-prompt"):
        pass
    assert "synth-prompt" in capsys.readouterr().out


def test_trace_survives_non_ascii_on_a_narrow_console(monkeypatch):
    """The cp1252 trap: the trace must still be written, not swallowed.

    Windows consoles default to cp1252, which cannot encode the arrows and
    em dashes these prompts are full of.  A bare ``print`` raises
    UnicodeEncodeError; the naive fix (``except Exception: pass``) then drops
    the whole trace, which is indistinguishable from tracing being off.
    """
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")

    written: list[bytes] = []

    class _NarrowStdout(io.TextIOWrapper):
        encoding = "cp1252"

        def write(self, s):  # type: ignore[override]
            # Emulate a console that refuses anything outside cp1252.
            s.encode("cp1252")
            return super().write(s)

    raw = io.BytesIO()
    stdout = _NarrowStdout(raw, encoding="cp1252", newline="", write_through=True)
    monkeypatch.setattr(llm_trace.sys, "stdout", stdout)

    prompt = "rules: prefer -> then — always"
    try:
        with llm_trace.trace_call("synthesis", "ollama/m", prompt):
            pass
        stdout.flush()
        written.append(raw.getvalue())
    finally:
        monkeypatch.undo()

    text = b"".join(written).decode("utf-8", "replace")
    # The trace reached the stream, with the unencodable glyphs escaped.
    assert "rules: prefer" in text
    assert "\\u2192" in text or "->" in text


def test_say_never_raises_on_a_broken_stream(monkeypatch):
    """A tracer that throws inside llm_call would mask the real failure."""
    class _Broken:
        encoding = "utf-8"
        buffer = None

        def write(self, s):
            raise OSError("stream gone")

    monkeypatch.setattr(llm_trace.sys, "stdout", _Broken())
    # Must not raise.
    llm_trace._say("anything")
    llm_trace._say()