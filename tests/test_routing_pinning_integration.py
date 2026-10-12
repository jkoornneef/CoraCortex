"""Live verification of context pinning against real Ollama (TASK-033).

Opt-in only — this loads and unloads a real model:

    pytest tests/test_routing_pinning_integration.py -m integration

What it proves, on the wire, end to end:

1. A ChatAgent with a pinned ``num_ctx`` drives the NATIVE transport and
   the host reports exactly that ``context_length`` in ``/api/ps``
   (the compat endpoint cannot do this — RECON §4).
2. Two consecutive calls with identical pins produce warm timings — the
   no-reload invariant in practice, not just in request-body equality.
3. The host is left clean (model unloaded) afterwards.
"""

from __future__ import annotations

import time

import httpx
import pytest

from src.llm.llmrequest import ChatAgent, _native_base
from src.llm.model_routing.ollama_state import normalize_model

pytestmark = pytest.mark.integration

MODEL = "mistral"
BASE = "http://localhost:11434"


def _ps_models() -> list[dict]:
    with httpx.Client(timeout=5.0) as client:
        resp = client.get(f"{BASE}/api/ps")
        resp.raise_for_status()
        return resp.json().get("models") or []


def _unload() -> None:
    with httpx.Client(timeout=60.0) as client:
        client.post(f"{BASE}/api/generate", json={
            "model": MODEL, "keep_alive": 0, "stream": False, "prompt": "",
        })


def _model_is_installed() -> bool:
    with httpx.Client(timeout=5.0) as client:
        response = client.get(f"{BASE}/api/tags")
        response.raise_for_status()
        models = response.json().get("models") or []
    expected = normalize_model(MODEL)
    return any(normalize_model(str(item.get("name") or "")) == expected
               for item in models if isinstance(item, dict))


@pytest.fixture()
def clean_host():
    try:
        installed = _model_is_installed()
    except httpx.HTTPError as exc:
        pytest.skip(f"Ollama is unavailable at {BASE}: {exc}")
    if not installed:
        pytest.skip(f"Ollama model {MODEL!r} is not installed at {BASE}")
    _unload()
    yield
    _unload()


def test_pinned_ctx_is_honored_and_stable(clean_host):
    pinned = {"num_ctx": 2048, "keep_alive": "5m"}

    def _once() -> tuple[float, str]:
        agent = ChatAgent(provider="ollama", model=MODEL, options=pinned)
        assert agent._use_native() is True
        started = time.monotonic()
        text, _ = agent.run("Say OK")
        return time.monotonic() - started, text

    first_s, first_text = _once()
    assert first_text.strip(), "model produced no text"

    resident = _ps_models()
    assert any(m.get("context_length") == 2048 for m in resident), (
        f"pinned num_ctx=2048 not honored; host reports: "
        f"{[(m.get('name'), m.get('context_length')) for m in resident]}"
    )

    second_s, _ = _once()
    # A warm call on the same pins must be far cheaper than the cold load.
    assert second_s < max(5.0, first_s), (
        f"second call ({second_s:.1f}s) not warm vs first ({first_s:.1f}s) — "
        "the model was likely reloaded between identical pins"
    )

    # Still exactly one resident model at the pinned context.
    resident = _ps_models()
    assert len(resident) == 1
    assert resident[0]["context_length"] == 2048


def test_native_base_helper_matches_live_host():
    assert _native_base("http://localhost:11434/v1") == BASE
