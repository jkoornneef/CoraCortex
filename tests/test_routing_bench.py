"""Tests for the benchmark stage (plan Phase 5, TASK-040).

A canned-payload fake stands in for the host: the numbers below are the
shapes Ollama actually returns (durations in nanoseconds, sizes in
bytes), so what is pinned here is the MATH and the CONTRACT — median of
runs, footprint read from the snapshot AFTER real generation, partial
offload recorded not judged, ``None`` (never guessed numbers) on failure.
"""

from __future__ import annotations

from src.llm.model_routing.ollama_state import OllamaState, normalize_model
from src.llm.model_routing.profiler.bench import (
    BENCH_MAX_PREDICT,
    bench_footprint,
    bench_model,
    bench_vision,
)

_MB = 1024 * 1024


class FakeBenchState:
    """Serves canned generate payloads and a snapshot.

    ``speed`` maps call order to (prompt_eval_count, prompt_ns,
    eval_count, eval_ns).  The first call is the cold one.
    """

    def __init__(self, *, size_mb=5000, vram_mb=None, fails=False,
                 cold_load_s=12.5, images_rejected=False):
        self._size = size_mb * _MB
        self._vram = (vram_mb if vram_mb is not None else size_mb) * _MB
        self._fails = fails
        self._cold = cold_load_s
        self._images_rejected = images_rejected
        self.calls: list[dict] = []
        self.unloaded = 0
        self.generate_calls = 0

    def unload(self, model):
        self.unloaded += 1
        return not self._fails

    def snapshot(self):
        return {
            normalize_model("fake/model"): {
                "name": "fake/model",
                "size": self._size,
                "size_vram": self._vram,
                "digest": "d", "expires_at": "", "context_length": 2048,
            }
        }

    def generate(
        self, model, prompt, *, ctx=None, num_predict=None, keep_alive=None,
        images=None,
    ):
        self.generate_calls += 1
        self.calls.append({"model": model, "prompt": prompt, "ctx": ctx,
                           "num_predict": num_predict, "keep_alive": keep_alive,
                           "images": images})
        if self._fails:
            return None
        if images and self._images_rejected:
            return None
        if self.generate_calls == 1:
            # cold: load_duration present, no evals
            return {"load_duration": int(self._cold * 1e9)}
        # warm runs: 1500 prompt tokens in 0.5s prefill; 40 tokens in 2s decode
        return {
            "load_duration": int(0.1 * 1e9),
            "prompt_eval_count": 1500,
            "prompt_eval_duration": int(0.5 * 1e9),
            "eval_count": 40,
            "eval_duration": int(2.0 * 1e9),
        }


class TestBenchModel:
    def test_cold_load_and_speeds_and_footprint(self):
        state = FakeBenchState(size_mb=5000, vram_mb=5000, cold_load_s=12.5)
        result = bench_model(state, "fake/model", ctx=4096)
        assert result is not None
        assert result.load_s == 12.5
        assert result.prefill_tps == 3000.0      # 1500 / 0.5
        assert result.decode_tps == 20.0         # 40 / 2.0
        assert result.size_mb == 5000
        assert result.size_vram_mb == 5000
        assert result.fully_offloaded is True
        assert result.model == normalize_model("fake/model")
        # Unloaded first, then one cold + three warm generations.
        assert state.unloaded == 1
        assert state.generate_calls == 1 + 3

    def test_partial_offload_is_recorded_not_judged(self):
        state = FakeBenchState(size_mb=6000, vram_mb=4000)
        result = bench_model(state, "fake/model", ctx=2048)
        assert result.size_mb == 6000
        assert result.size_vram_mb == 4000
        # Recorded; the property states the fact.  Disqualification is the
        # fit search's job, scoped to discrete-VRAM hosts (REQ-010).
        assert result.fully_offloaded is False

    def test_unknown_footprint_gives_benefit_of_the_doubt(self):
        state = FakeBenchState(size_mb=1000, vram_mb=0)  # host reports nothing
        result = bench_model(state, "fake/model", ctx=2048)
        # vram 0 → treated as unknown → not a false "partially offloaded".
        assert result.fully_offloaded is True

    def test_failure_returns_none_never_guesses(self):
        state = FakeBenchState(fails=True)
        assert bench_model(state, "fake/model", ctx=2048) is None

    def test_sends_pinned_ctx_and_keep_alive(self):
        state = FakeBenchState()
        bench_model(state, "fake/model", ctx=8192, keep_alive="10m")
        for call in state.calls:
            assert call["ctx"] == 8192
            assert call["keep_alive"] == "10m"

    def test_bounds_output_tokens_for_every_benchmark_generation(self):
        state = FakeBenchState()
        bench_model(state, "fake/model", ctx=4096)
        assert all(call["num_predict"] == BENCH_MAX_PREDICT for call in state.calls)

    def test_runs_respected(self):
        state = FakeBenchState()
        bench_model(state, "fake/model", ctx=4096, runs=1)
        assert state.generate_calls == 1 + 1

    def test_progress_callback_ticks_for_each_generation(self):
        state = FakeBenchState()
        events = []
        result = bench_model(
            state, "fake/model", ctx=4096,
            progress=lambda model, phase: events.append((model, phase)),
        )
        assert result is not None
        assert len(events) == state.generate_calls == 4
        assert [phase for _, phase in events] == [
            "cold load", "speed sample 1/3", "speed sample 2/3", "speed sample 3/3",
        ]

class TestBenchFootprint:
    def test_reads_snapshot_after_real_generation(self):
        state = FakeBenchState(size_mb=3000, vram_mb=3000)
        point = bench_footprint(state, "fake/model", ctx=1024)
        assert point is not None
        assert (point.ctx, point.size_mb, point.size_vram_mb) == (1024, 3000, 3000)
        assert state.generate_calls == 1

    def test_failure_returns_none(self):
        assert bench_footprint(FakeBenchState(fails=True), "fake/model", 1024) is None

    def test_progress_marks_a_missing_footprint_response(self):
        events = []
        assert bench_footprint(
            FakeBenchState(fails=True), "fake/model", 1024,
            progress=lambda model, phase: events.append((model, phase)),
        ) is None
        assert events == [
            (normalize_model("fake/model"), "footprint @ctx 1024 (no response)")
        ]


class TestBenchVision:
    def test_no_fixtures_is_none_not_error(self):
        assert bench_vision(FakeBenchState(), "fake/model", []) is None

    def test_rejection_is_none(self):
        state = FakeBenchState(images_rejected=True)
        assert bench_vision(state, "fake/model", [b"img"]) is None

    def test_passes_images_and_returns_median(self):
        state = FakeBenchState()
        result = bench_vision(state, "fake/model", [b"a", b"b", b"c"])
        assert result is not None and result >= 0
        assert all(call["images"] for call in state.calls)


def test_ollama_generate_merges_output_limit_with_context_options(monkeypatch):
    requests = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "ok"}

    class Client:
        def __init__(self, *, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def post(self, url, *, json):
            requests.append((url, json))
            return Response()

    monkeypatch.setattr(
        "src.llm.model_routing.ollama_state.httpx.Client", Client,
    )
    state = OllamaState("http://ollama")

    result = state.generate(
        "fake/model", "prompt", ctx=16384, num_predict=BENCH_MAX_PREDICT,
    )

    assert result == {"response": "ok"}
    assert requests[0][1]["options"] == {
        "num_ctx": 16384,
        "num_predict": BENCH_MAX_PREDICT,
    }
