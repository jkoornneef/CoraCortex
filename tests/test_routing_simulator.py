from src.llm.model_routing.simulator import FakeModel, FakeOllama


def test_fake_ollama_interpolates_context_and_evicts_lru():
    host = FakeOllama(
        10_000,
        {
            "a": FakeModel(size_by_ctx={4096: 4000, 8192: 6000}, load_s=2.0),
            "b": FakeModel(size_mb=5000, load_s=3.0),
            "c": FakeModel(size_mb=6000, load_s=4.0),
        },
    )

    assert host.size_at("a", 6144) == 5000
    assert host.load("a", ctx=4096)
    assert host.load("b", ctx=4096)
    assert host.is_loaded("a")
    assert host.is_loaded("b")
    assert host.load("a", ctx=4096)  # touch a; b becomes the LRU
    assert host.load("c", ctx=4096)

    assert host.last_evicted == ("b:latest",)
    assert set(host.snapshot()) == {"a:latest", "c:latest"}
    assert host.api_ps()["models"][0]["context_length"] == 4096


def test_fake_ollama_reloads_on_context_change_and_reports_timings():
    host = FakeOllama(10_000, {
        "a": FakeModel(size_mb=4000, load_s=2.0, prefill_tps=100, decode_tps=10),
    })
    assert host.generate("a", "one two", ctx=4096)["load_duration"] == 2_000_000_000
    result = host.generate("a", "one two", ctx=8192)

    assert result["load_duration"] == 2_000_000_000
    assert result["prompt_eval_count"] == 2
    assert host.api_ps()["models"][0]["context_length"] == 8192
    assert host.last_evicted == ("a:latest",)


def test_oversized_load_fails_without_evicting_resident_models():
    host = FakeOllama(5000, {
        "resident": FakeModel(size_mb=4000),
        "oversized": FakeModel(size_mb=6000),
    })

    assert host.load("resident")
    assert not host.load("oversized")

    assert set(host.snapshot()) == {"resident:latest"}
    assert host.last_evicted == ()


def test_from_plan_uses_host_budget_and_accepts_larger_simulated_gpu():
    plan = {
        "host": {
            "vram_budget_mb": 12_288,
            "vram_reserve_mb": 1110,
            "vram_percent_cap": 90,
        },
        "ctx": {"a": 8192, "b": 4096},
        "stats": {
            "a": {"ctx": 8192, "size_mb": 6500, "size_vram_mb": 5500,
                "size_by_ctx": {"4096": 4200, "8192": 5500}, "load_s": 2},
            "b": {"ctx": 4096, "size_mb": 5000, "size_vram_mb": 5000, "load_s": 3},
        },
        "profiles": {"analysis": {"home": "a"}, "synthesis": {"home": "b"}},
    }

    host = FakeOllama.from_plan(plan, vram_mb=16_384)

    assert host.budget_mb == 14_745
    assert host.size_at("a", 4096) == 4200
    assert host.load("a", ctx=8192)
    assert host.load("b", ctx=4096)
    assert set(host.snapshot()) == {"a:latest", "b:latest"}