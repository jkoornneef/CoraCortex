"""Tests for context pinning and the hybrid transport (plan Phase 4).

What is pinned here:

1. **Transport selection** — a pinned ``num_ctx`` switches Ollama calls
   to the native ``/api/chat`` endpoint (the compat endpoint ignores
   ``num_ctx`` — verified live 2026-10-09, RECON §4).  ``keep_alive`` /
   ``think`` alone stay on compat via ``extra_body``.
2. **The no-reload invariant** (REQ-004 / TASK-032): the same pinned
   options produce identical request bodies on every call — Ollama
   reloads a resident model when ``num_ctx`` drifts, so drift is the bug
   this whole feature exists to prevent.
3. **Message conversion** at the wire boundary: the accumulated messages
   stay OpenAI-format internally; only the native request converts.
4. **Options flow** — Resolution.options rides ModelRouter → RoutedModel
   → ChatAgent; without a plan nothing is sent (legacy, REQ-001).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.llm.modality import ModelRoute
from src.llm.llmrequest import (
    ChatAgent,
    _native_base,
    _NativeMessage,
    _NativeToolCall,
    _to_native_messages,
)
from src.llm.model_router import ModelRouter, RoutedModel
from src.llm.model_routing import (
    OptimalModelRouter,
    OverrideFile,
    Resolution,
    begin_turn,
    end_turn,
)


# ---------------------------------------------------------------------------
# Wire-boundary conversions
# ---------------------------------------------------------------------------

class TestNativeBase:
    def test_strips_v1_suffix(self):
        assert _native_base("http://localhost:11434/v1") == "http://localhost:11434"

    def test_plain_url_untouched(self):
        assert _native_base("http://host:11434") == "http://host:11434"

    def test_trailing_slash_stripped(self):
        assert _native_base("http://host:11434/v1/") == "http://host:11434"


class TestMessageConversion:
    def test_plain_messages_pass_through(self):
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]
        assert _to_native_messages(messages) == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]

    def test_assistant_tool_call_arguments_become_objects(self):
        messages = [{
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_7",
                "type": "function",
                "function": {"name": "ping", "arguments": '{"x": 1}'},
            }],
        }]
        native = _to_native_messages(messages)
        assert native[0]["tool_calls"] == [
            {"function": {"name": "ping", "arguments": {"x": 1}}}
        ]

    def test_tool_result_gets_its_callers_name(self):
        messages = [
            {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "call_1", "function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
        ]
        native = _to_native_messages(messages)
        assert native[1] == {"role": "tool", "content": "pong", "tool_name": "ping"}

    def test_unmatched_tool_id_omits_tool_name(self):
        native = _to_native_messages([
            {"role": "tool", "tool_call_id": "ghost", "content": "x"},
        ])
        assert "tool_name" not in native[0]

    def test_unparseable_arguments_become_a_raw_marker(self):
        messages = [{
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c", "function": {"name": "n", "arguments": "not json{"}}],
        }]
        native = _to_native_messages(messages)
        assert native[0]["tool_calls"][0]["function"]["arguments"] == {"_raw": "not json{"}


class TestNativeResponseShim:
    def test_tool_call_arguments_are_json_strings_openai_style(self):
        message = _NativeMessage("", [_NativeToolCall("call_0", "ping", '{"a": 1}')])
        assert message.tool_calls[0].function.arguments == '{"a": 1}'
        dumped = message.model_dump()
        assert dumped["tool_calls"][0]["function"]["name"] == "ping"

    def test_model_dump_is_reusable_chat_message(self):
        dumped = _NativeMessage("ok", []).model_dump()
        assert dumped == {"role": "assistant", "content": "ok"}


# ---------------------------------------------------------------------------
# Transport selection & the no-reload invariant
# ---------------------------------------------------------------------------

def _agent(**pinned):
    return ChatAgent(
        provider="ollama",
        model="mistral",
        options=pinned or None,
    )


def _capture_native(agent, *, tools=None, response=None):
    """Run one native create against a captured fake httpx."""
    captured: dict = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return response or {
                "message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 10,
                "eval_count": 2,
                "load_duration": 1_000_000,
            }

    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None):
            captured["url"] = url
            captured["body"] = json
            return _Resp()

    with patch("src.llm.llmrequest.httpx.Client", _Client):
        response = agent._native_create(
            [{"role": "user", "content": "hi"}], tools, 0.2,
        )
    return captured, response


class TestTransportSelection:
    def test_num_ctx_pinned_switches_to_native(self):
        assert _agent(num_ctx=2048)._use_native() is True

    def test_keep_alive_alone_stays_on_compat(self):
        assert _agent(keep_alive="30m")._use_native() is False

    def test_no_pins_stays_on_compat(self):
        assert _agent()._use_native() is False

    def test_cloud_provider_never_switches(self):
        agent = ChatAgent(provider="openai", model="gpt-4o",
                          provider_configs={"openai": SimpleNamespace(
                              base_url="", api_key="k", default_model="gpt-4o")},
                          options={"num_ctx": 2048})
        assert agent._use_native() is False

    def test_native_body_carries_pinned_options(self):
        captured, _ = _capture_native(_agent(
            num_ctx=2048, keep_alive="30m", think=False,
        ))
        assert captured["url"].endswith("/api/chat")
        body = captured["body"]
        assert body["options"]["num_ctx"] == 2048
        assert body["keep_alive"] == "30m"
        assert body["think"] is False
        assert body["stream"] is False

    def test_same_pins_produce_identical_bodies(self):
        """TASK-032: identical pins ⇒ identical requests ⇒ no reload.

        Ollama reloads a resident model when num_ctx changes between
        requests; determinism at this layer is what makes co-residency
        possible at all.
        """
        agent = _agent(num_ctx=4096, keep_alive="30m")
        first, _ = _capture_native(agent)
        second, _ = _capture_native(agent)
        assert first["url"] == second["url"]
        assert first["body"] == second["body"]

    def test_native_parses_tool_calls_into_openai_shape(self):
        response_payload = {
            "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "ping", "arguments": {"x": 1}}}],
            },
            "prompt_eval_count": 5,
            "eval_count": 3,
        }
        _, response = _capture_native(
            _agent(num_ctx=2048), response=response_payload,
        )
        tool = response.choices[0].message.tool_calls[0]
        assert tool.function.name == "ping"
        assert json.loads(tool.function.arguments) == {"x": 1}
        assert response.usage == {"prompt_tokens": 5, "completion_tokens": 3}

    def test_compat_extra_omits_num_ctx(self):
        """The compat endpoint ignores num_ctx — sending it would lie."""
        extra = _agent(num_ctx=2048, keep_alive="30m", think=False)._compat_extra()
        assert "num_ctx" not in extra
        assert extra == {"keep_alive": "30m", "think": False}

    def test_compat_path_sends_extra_body(self):
        agent = _agent(keep_alive="30m")
        agent.client = MagicMock()
        agent.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="ok", tool_calls=None,
                model_dump=lambda exclude_unset=False: {"role": "assistant", "content": "ok"},
            ))],
        )
        text, _ = agent._run_impl("hi")
        assert text == "ok"
        kwargs = agent.client.chat.completions.create.call_args.kwargs
        assert kwargs["extra_body"] == {"keep_alive": "30m"}

    def test_unpinned_compat_sends_no_extra(self):
        agent = _agent()
        agent.client = MagicMock()
        agent.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="ok", tool_calls=None,
                model_dump=lambda exclude_unset=False: {"role": "assistant", "content": "ok"},
            ))],
        )
        agent._run_impl("hi")
        kwargs = agent.client.chat.completions.create.call_args.kwargs
        assert kwargs["extra_body"] is None


# ---------------------------------------------------------------------------
# Options flow: Resolution → RoutedModel → ChatAgent
# ---------------------------------------------------------------------------

class TestOptionsFlow:
    def _config(self):
        from src.config import AppConfig
        return AppConfig()

    def test_routed_model_carries_resolution_options(self):
        class _StubRouter:
            def resolve(self, name, **kwargs):
                return Resolution(
                    provider="ollama", model="mistral",
                    options={"num_ctx": 4096, "keep_alive": "30m"},
                    reason="home",
                )

        router = ModelRouter(self._config())
        router.set_optimal_router(_StubRouter())
        model = router._model(
            router._configured_route("analysis"), profile="analysis",
        )
        assert isinstance(model, RoutedModel)
        assert model.options == {"num_ctx": 4096, "keep_alive": "30m"}

    def test_no_router_means_no_options(self):
        router = ModelRouter(self._config())
        model = router._model(router._configured_route("analysis"), profile="analysis")
        assert model.options == {}

    def test_router_options_are_deterministic_across_resolves(self):
        """Same plan + same host state ⇒ same options every time (the
        no-reload invariant at the router layer)."""
        from pathlib import Path

        from src.llm.model_routing.ollama_state import normalize_model
        from src.llm.model_routing.overrides import apply_overrides
        from src.llm.model_routing.plan import ProfilePlan, RoutingPlan

        light = normalize_model("ollama/light")
        plan = RoutingPlan(
            host_id="test",
            ctx={light: 4096},
            resident_set=(light,),
            profiles={
                "analysis": ProfilePlan(home=light, think=False),
            },
        )

        class _State:
            def snapshot(self):
                return {light: {"name": light}}

            def installed(self):
                return {light: {"name": light, "digest": ""}}

        router = OptimalModelRouter(
            {"analysis": ModelRoute(provider="ollama", model=light)},
            state=_State(),
            plan_path=Path("/nonexistent"),
            overrides=OverrideFile(Path("/nonexistent")),
        )
        router._loaded = True
        router._plan = plan
        router._effective = apply_overrides(plan, None)

        begin_turn()
        try:
            first = router.resolve("analysis").options
            second = router.resolve("analysis").options
        finally:
            end_turn()
        assert first == second
        assert first["num_ctx"] == 4096
        assert first["keep_alive"] == "30m"
        assert first["think"] is False
