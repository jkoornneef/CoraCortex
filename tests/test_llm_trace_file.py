"""Tests for the JSONL telemetry sink in llm_trace (CORA_TRACE_FILE).

The sink is data plumbing for the routing optimizer (context floors,
quality gates, `simulate --log`), so what is pinned here is the contract
that matters to that consumer:

1. **One JSON line per completed call**, with the documented keys, written
   for every call -- including calls whose console trace is off or
   filtered.  A consumer reading a half-written line would poison a
   batch, so the write is a single line.
2. **Never raises, never blocks a call.**  The tracer runs inside
   ``llm_call``; an exception here would replace the real error with an
   I/O one.  A broken sink path degrades to "no data".
3. **Off by default.**  With no env var, no file is opened and no writes
   happen (a bare run must not grow a log file).
"""

from __future__ import annotations

import json

from src.llm import llm_trace


def _one_record(path):
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1, f"expected exactly one JSON line, got {len(lines)}"
    return json.loads(lines[0])


def test_sink_writes_one_json_line_per_call(tmp_path, monkeypatch):
    target = tmp_path / "traces.jsonl"
    monkeypatch.setattr(llm_trace, "TRACE_FILE", str(target))

    with llm_trace.trace_call("synthesis", "ollama/qwen3.5", "prompt body") as info:
        info["response"] = "the reply"

    record = _one_record(target)
    assert record["label"] == "synthesis"
    assert record["model"] == "ollama/qwen3.5"
    assert record["prompt_chars"] == len("prompt body")
    assert record["reply_chars"] == len("the reply")
    assert record["elapsed_s"] >= 0
    assert record["ts"]
    assert record["n"] >= 1
    assert record["output_label"] == "synthesis"
    assert record["prompt_tokens"] == (len("prompt body") + 3) // 4
    assert record["prompt_tokens_source"] == "chars/4 estimate"


def test_analysis_prompt_capture_is_explicit_opt_in(tmp_path, monkeypatch):
    target = tmp_path / "analysis.jsonl"
    monkeypatch.setattr(llm_trace, "TRACE_FILE", str(target))
    monkeypatch.setattr(llm_trace, "ANALYSIS_PROMPTS", True)
    monkeypatch.setattr(llm_trace, "PROMPTS_IN_TRACE", False)

    with llm_trace.trace_call("analysis", "ollama/mistral", "question", "rules"):
        pass

    record = _one_record(target)
    assert record["prompt"] == "question"
    assert record["system"] == "rules"
    assert record["prompt_tokens"] == (len("rulesquestion") + 3) // 4


def test_sink_writes_even_when_console_trace_is_off(tmp_path, monkeypatch):
    """The file is data, the console is decoration -- they are independent."""
    target = tmp_path / "traces.jsonl"
    monkeypatch.setattr(llm_trace, "TRACE_FILE", str(target))
    monkeypatch.setattr(llm_trace, "ON", False)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "")

    with llm_trace.trace_call("analysis", "ollama/mistral", "p"):
        pass

    assert _one_record(target)["label"] == "analysis"


def test_sink_ignores_the_label_filter(tmp_path, monkeypatch):
    """CORA_TRACE_LABEL filters the console, never the telemetry."""
    target = tmp_path / "traces.jsonl"
    monkeypatch.setattr(llm_trace, "TRACE_FILE", str(target))
    monkeypatch.setattr(llm_trace, "ON", True)
    monkeypatch.setattr(llm_trace, "LABEL_FILTER", "synthesis")

    # Console filter says no, file must still record.
    with llm_trace.trace_call("analysis", "ollama/mistral", "p"):
        pass

    assert _one_record(target)["label"] == "analysis"


def test_broken_sink_path_never_raises(tmp_path, monkeypatch):
    """A tracer that throws replaces the real error -- it must not."""
    monkeypatch.setattr(
        llm_trace, "TRACE_FILE", str(tmp_path / "no-such-dir" / "deep" / "traces.jsonl")
    )
    with llm_trace.trace_call("analysis", "ollama/mistral", "p") as info:
        info["response"] = "ok"
    # The call itself completed; the data was silently dropped.


def test_sink_off_by_default_opens_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_trace, "TRACE_FILE", "")
    with llm_trace.trace_call("analysis", "ollama/mistral", "p"):
        pass
    assert list(tmp_path.iterdir()) == []


def test_appended_across_calls(tmp_path, monkeypatch):
    target = tmp_path / "traces.jsonl"
    monkeypatch.setattr(llm_trace, "TRACE_FILE", str(target))

    for label in ("analysis", "synthesis", "analysis"):
        with llm_trace.trace_call(label, "ollama/m", "p"):
            pass

    lines = [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["label"] for r in lines] == ["analysis", "synthesis", "analysis"]
    # Call numbers are monotonic -- a consumer can order a shuffled file.
    assert [r["n"] for r in lines] == sorted(r["n"] for r in lines)
