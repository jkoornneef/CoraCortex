"""End-to-end tool-calling pipeline tests.

Two layers:

1. **Semi-integration** (``TestChatAgentToolLoop``)
   Mocks the OpenAI client to return realistic ``tool_calls`` responses,
   then verifies the full ChatAgent loop:
   prompt → LLM returns tool_call → handler executes → result fed back
   → LLM produces final answer.

   These tests are deterministic, fast, and run in CI.

2. **Live integration** (``TestLiveOllamaToolCall``)
   Sends a real prompt + real tool schemas to a local Ollama model and
   verifies the model actually issues a tool call.  DESELECTED BY DEFAULT via
   ``addopts = -m 'not integration'`` in pyproject.toml, so a bare ``pytest``
   never touches the network.  Opt in with::

       pytest tests/test_tool_pipeline.py -m integration -v
       # or, to run them inside a full suite:
       CORA_RUN_INTEGRATION=1 pytest tests/

   Requires Ollama running at localhost:11434 with a tool-capable model
   (llama3.1, mistral, qwen3.5, etc.).

3. **Pipeline cascade** (``TestToolPipelineCascade``)
   Tests the full policy → llm_call → resolve → ChatAgent chain with
   mocks, verifying the 6-level cascading filter actually reaches the
   handler.



Run commands
   # Unit tests only (default — hermetic, no network)
    pytest tests/test_tool_pipeline.py tests/test_tool_policy.py -v

   # Live Ollama (opt in explicitly; requires Ollama running)
    pytest tests/test_tool_pipeline.py -m integration -v
    CORA_RUN_INTEGRATION=1 pytest tests/

"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from src.llm.llmrequest import ChatAgent


# ---------------------------------------------------------------------------
# Helpers — mock OpenAI responses
# ---------------------------------------------------------------------------

def _make_tool_call_message(
    tool_name: str,
    arguments: dict,
    call_id: str = "call_001",
):
    """Build a mock ChatCompletion response with a tool call.

    Returns an object that mimics ``response.choices[0].message``
    with ``tool_calls`` populated.
    """
    msg = MagicMock()
    msg.content = None
    msg.tool_calls = [
        MagicMock(
            id=call_id,
            function=MagicMock(
                name=tool_name,
                arguments=json.dumps(arguments),
            ),
        ),
    ]
    # Override .name on the function mock (MagicMock's name is reserved)
    msg.tool_calls[0].function.name = tool_name

    choice = MagicMock()
    choice.message = msg

    response = MagicMock()
    response.choices = [choice]
    return response


def _make_text_message(content: str):
    """Build a mock ChatCompletion response with plain text."""
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = None

    choice = MagicMock()
    choice.message = msg

    response = MagicMock()
    response.choices = [choice]
    return response


def _make_multi_tool_call_message(calls: list[tuple[str, dict]]):
    """Build a mock response with multiple simultaneous tool calls.

    ``calls`` is a list of ``(tool_name, arguments)`` tuples.
    """
    tool_calls = []
    for i, (name, args) in enumerate(calls):
        tc = MagicMock(
            id=f"call_{i:03d}",
            function=MagicMock(
                arguments=json.dumps(args),
            ),
        )
        tc.function.name = name
        tool_calls.append(tc)

    msg = MagicMock()
    msg.content = None
    msg.tool_calls = tool_calls

    choice = MagicMock()
    choice.message = msg

    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# Tool schemas & handlers (real, not mocked)
# ---------------------------------------------------------------------------

READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read file contents",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file",
                },
            },
            "required": ["file_path"],
        },
    },
}

WRITE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write content to a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["file_path", "content"],
        },
    },
}

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
}


def _fake_read_file_handler(args: dict) -> dict:
    """Fake read_file handler that returns content."""
    path = args.get("file_path", "")
    return {"content": f"Contents of {path}: Hello, world!"}


def _fake_write_file_handler(args: dict) -> dict:
    """Fake write_file handler."""
    return {"success": True, "bytes_written": len(args.get("content", ""))}


def _fake_web_search_handler(args: dict) -> dict:
    """Fake web_search handler."""
    return {"results": [{"title": "Test Result", "url": "https://example.com"}]}


# ---------------------------------------------------------------------------
# 1. Semi-integration: ChatAgent tool loop
# ---------------------------------------------------------------------------

class TestChatAgentToolLoop:
    """Mock the OpenAI client, verify the full tool-call → execute →
    feed-back → final-answer loop works correctly.
    """

    def _make_agent(self) -> ChatAgent:
        """Create a ChatAgent with a mocked OpenAI client."""
        agent = ChatAgent.__new__(ChatAgent)
        agent.client = MagicMock()
        agent.model = "test-model"
        agent.max_iterations = 10
        agent.max_retries = 1
        return agent

    def test_single_tool_call_round_trip(self):
        """LLM issues one tool call, gets result, returns final answer."""
        agent = self._make_agent()

        # Turn 1: LLM calls read_file
        # Turn 2: LLM returns final answer
        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/test.txt"}),
            _make_text_message("The file contains: Hello, world!"),
        ]

        result, history = agent.run(
            prompt="Read the test file",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )

        assert result == "The file contains: Hello, world!"
        assert agent.client.chat.completions.create.call_count == 2
        # History should contain: user, assistant(tool_call), tool, assistant(final)
        assert len(history) >= 3

    def test_tool_result_is_in_history(self):
        """The tool result message is correctly appended to history."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/a.txt"}),
            _make_text_message("Done"),
        ]

        _, history = agent.run(
            prompt="read it",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )

        # Find the tool role message
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        tool_content = json.loads(tool_msgs[0]["content"])
        assert "Contents of /a.txt" in tool_content["content"]

    def test_multiple_tool_calls_in_one_turn(self):
        """LLM issues two tool calls simultaneously, both are executed."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_multi_tool_call_message([
                ("read_file", {"file_path": "/a.txt"}),
                ("web_search", {"query": "test"}),
            ]),
            _make_text_message("Found results from both."),
        ]

        result, history = agent.run(
            prompt="Read the file and search the web",
            tools=[READ_FILE_SCHEMA, WEB_SEARCH_SCHEMA],
            handlers={
                "read_file": _fake_read_file_handler,
                "web_search": _fake_web_search_handler,
            },
        )

        assert result == "Found results from both."
        assert agent.client.chat.completions.create.call_count == 2

        # Two tool result messages
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        assert len(tool_msgs) == 2

    def test_tool_call_then_another_tool_call(self):
        """LLM issues tool call, gets result, issues ANOTHER tool call."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/a.txt"}),
            _make_tool_call_message("write_file", {
                "file_path": "/b.txt",
                "content": "copy",
            }),
            _make_text_message("Copied."),
        ]

        result, history = agent.run(
            prompt="Read a.txt and write to b.txt",
            tools=[READ_FILE_SCHEMA, WRITE_FILE_SCHEMA],
            handlers={
                "read_file": _fake_read_file_handler,
                "write_file": _fake_write_file_handler,
            },
        )

        assert result == "Copied."
        assert agent.client.chat.completions.create.call_count == 3
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        assert len(tool_msgs) == 2

    def test_no_tools_skips_loop(self):
        """When no tools provided, single round-trip, no tool calls."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_text_message("Just a plain answer."),
        ]

        result, history = agent.run(prompt="Hello")
        assert result == "Just a plain answer."
        assert agent.client.chat.completions.create.call_count == 1

    def test_handler_exception_is_caught(self):
        """If a handler raises, the error is returned as tool result."""
        agent = self._make_agent()

        def broken_handler(args):
            raise ValueError("Handler broke!")

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/x.txt"}),
            _make_text_message("There was an error."),
        ]

        result, history = agent.run(
            prompt="Read x.txt",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": broken_handler},
        )

        assert result == "There was an error."
        # Tool message should contain error
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        error_data = json.loads(tool_msgs[0]["content"])
        assert "error" in error_data

    def test_unknown_tool_name_returns_error(self):
        """If LLM calls a tool not in handlers, error is returned."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("nonexistent_tool", {"x": 1}),
            _make_text_message("OK"),
        ]

        result, history = agent.run(
            prompt="do something",
            tools=[READ_FILE_SCHEMA],  # schema says read_file
            handlers={"read_file": _fake_read_file_handler},  # only read_file
        )

        assert result == "OK"
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        content = tool_msgs[0]["content"]
        assert "not found" in content

    def test_tool_result_carries_timing_block(self):
        """The native tool loop attaches _timing, like the text path does."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/a.txt"}),
            _make_text_message("Done"),
        ]

        _, history = agent.run(
            prompt="read it",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )

        tool_msgs = [m for m in history if m.get("role") == "tool"]
        payload = json.loads(tool_msgs[0]["content"])
        # Sibling injection: the tool's own keys stay where they were.
        assert payload["content"].startswith("Contents of /a.txt")
        assert payload["_timing"]["tool"] == "read_file"
        assert "duration" in payload["_timing"]

    def test_no_timing_block_when_time_awareness_off(self):
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/a.txt"}),
            _make_text_message("Done"),
        ]

        _, history = agent.run(
            prompt="read it",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
            time_awareness=False,
        )

        tool_msgs = [m for m in history if m.get("role") == "tool"]
        payload = json.loads(tool_msgs[0]["content"])
        assert list(payload) == ["content"]
        assert payload["content"].startswith("Contents of /a.txt")

    def test_timing_failure_does_not_destroy_the_tool_result(self, monkeypatch):
        """Timing is metadata — a bug in it must never eat a real result."""
        import src.llm.time_awareness as ta

        def boom(*a, **kw):
            raise RuntimeError("timing is broken")

        monkeypatch.setattr(ta, "attach_timing", boom)

        agent = self._make_agent()
        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/a.txt"}),
            _make_text_message("Done"),
        ]

        _, history = agent.run(
            prompt="read it",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )

        tool_msgs = [m for m in history if m.get("role") == "tool"]
        payload = json.loads(tool_msgs[0]["content"])
        # Untimed, but the real data survived.
        assert payload["content"].startswith("Contents of /a.txt")
        assert "_timing" not in payload

    def test_handler_error_is_still_timed(self):
        """A tool that failed fast should look fast to the model."""
        agent = self._make_agent()

        def broken_handler(args):
            raise ValueError("Handler broke!")

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/x.txt"}),
            _make_text_message("There was an error."),
        ]

        _, history = agent.run(
            prompt="Read x.txt",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": broken_handler},
        )

        tool_msgs = [m for m in history if m.get("role") == "tool"]
        payload = json.loads(tool_msgs[0]["content"])
        assert payload["error"] == "Handler broke!"
        assert payload["_timing"]["tool"] == "read_file"

    def test_unknown_tool_name_still_uses_path_specific_wording(self):
        """Guards the deliberate split between the two dispatch paths.

        The native loop says "not found"; ``_dispatch_tool`` has always said
        "No handler registered".  They were deliberately NOT unified, so
        this pins both so a future refactor doesn't silently change either
        user-visible string.
        """
        from src.llm.llmrequest import _dispatch_tool

        agent = self._make_agent()
        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("nonexistent_tool", {"x": 1}),
            _make_text_message("OK"),
        ]
        _, history = agent.run(
            prompt="do something",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )
        native = next(m for m in history if m.get("role") == "tool")["content"]
        assert "not found" in native

        # ...whereas the text-envelope path has always said something else.
        assert "not found" not in _dispatch_tool(
            "nonexistent_tool", {"x": 1},
            {"read_file": _fake_read_file_handler},
        )

    def test_no_handlers_with_tools_raises(self):
        """If tools are provided but no handlers, RuntimeError."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/x.txt"}),
        ]

        with pytest.raises(RuntimeError, match="no handlers provided"):
            agent.run(
                prompt="Read x.txt",
                tools=[READ_FILE_SCHEMA],
                handlers=None,
            )

    def test_max_iterations_reached(self):
        """If LLM keeps calling tools forever, RuntimeError after limit."""
        agent = self._make_agent()
        agent.max_iterations = 2

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": f"/{i}.txt"})
            for i in range(5)  # more than max_iterations
        ]

        with pytest.raises(RuntimeError, match="Maximum tool iterations"):
            agent.run(
                prompt="read files",
                tools=[READ_FILE_SCHEMA],
                handlers={"read_file": _fake_read_file_handler},
            )

    def test_system_prompt_preserved(self):
        """System prompt is included in messages alongside tool calls."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_tool_call_message("read_file", {"file_path": "/x.txt"}),
            _make_text_message("OK"),
        ]

        agent.run(
            prompt="Read x.txt",
            system="You are a helpful assistant.",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": _fake_read_file_handler},
        )

        # First call should have system message
        first_call_args = agent.client.chat.completions.create.call_args_list[0]
        messages = first_call_args.kwargs.get("messages") or first_call_args[1]["messages"]
        assert messages[0]["role"] == "system"
        assert "helpful assistant" in messages[0]["content"]

    def test_tool_schemas_passed_to_api(self):
        """Verify tool schemas are forwarded to the OpenAI API."""
        agent = self._make_agent()

        agent.client.chat.completions.create.side_effect = [
            _make_text_message("No tools needed."),
        ]

        agent.run(
            prompt="Hello",
            tools=[READ_FILE_SCHEMA, WRITE_FILE_SCHEMA],
            handlers={
                "read_file": _fake_read_file_handler,
                "write_file": _fake_write_file_handler,
            },
        )

        call_args = agent.client.chat.completions.create.call_args_list[0]
        tools_sent = call_args.kwargs.get("tools")
        assert len(tools_sent) == 2
        assert tools_sent[0]["function"]["name"] == "read_file"
        assert tools_sent[1]["function"]["name"] == "write_file"


# ---------------------------------------------------------------------------
# 2. Live integration: real Ollama tool call
# ---------------------------------------------------------------------------

def _ollama_available() -> bool:
    """Check if Ollama is reachable."""
    try:
        import httpx
        with httpx.Client(timeout=2) as client:
            resp = client.get("http://localhost:11434/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


def _ollama_tool_model() -> str | None:
    """Find the first tool-capable model on Ollama."""
    try:
        import httpx
        with httpx.Client(timeout=2) as client:
            resp = client.get("http://localhost:11434/api/tags")
            data = resp.json()
            for m in data.get("models", []):
                if "tools" in m.get("capabilities", []):
                    return m["name"]
    except Exception:
        pass
    return None


def _integration_opted_in() -> bool:
    """True when the operator explicitly asked for live-network tests.

    ``pyproject.toml`` sets ``addopts = -m 'not integration'``, so these are
    deselected by default and a bare ``pytest`` stays hermetic.  This opt-in
    exists so ``CORA_RUN_INTEGRATION=1 pytest tests/`` runs everything,
    live tests included, without having to override the marker expression.

    The trade-off is deliberate: availability-based skipping ("skip if Ollama
    is down") makes the suite's behaviour depend on the operator's machine.
    Explicit opt-in means the default is always the same.
    """
    import os

    return os.environ.get("CORA_RUN_INTEGRATION") == "1"


@pytest.mark.integration
@pytest.mark.skipif(
    not (_integration_opted_in() and _ollama_available()),
    reason=(
        "live-network test: opt in with CORA_RUN_INTEGRATION=1 "
        "(and Ollama running at localhost:11434)"
    ),
)
class TestLiveOllamaToolCall:
    """Send a real prompt to a real Ollama model with real tool schemas
    and verify it actually issues a tool call.

    Run with::

        pytest tests/test_tool_pipeline.py -m integration -v

    These tests are slower (1-10s each) and non-deterministic, so they
    are excluded from the default run by ``addopts`` in pyproject.toml.
    Opt in with ``-m integration`` or ``CORA_RUN_INTEGRATION=1``.
    """

    def test_ollama_calls_read_file_tool(self):
        """Ask the LLM to read a file — it should issue a read_file tool call."""
        model = _ollama_tool_model()
        if not model:
            pytest.skip(
                "No tool-capable model on Ollama (CORA_RUN_INTEGRATION=1 "
                "was set, so this one is a real environment gap, not a "
                "default skip)"
            )

        agent = ChatAgent(provider="ollama", model=model, max_retries=2)

        tool_call_received = {"called": False, "args": {}}

        def capture_handler(args):
            tool_call_received["called"] = True
            tool_call_received["args"] = args
            return {"content": "File content: The answer is 42."}

        # Write a temp file for the model to "read"
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("The answer is 42.")
            tmp_path = f.name

        try:
            result, history = agent.run(
                prompt=f"Use the read_file tool to read the file at {tmp_path} "
                       f"and tell me what it contains.",
                system="You are a helpful assistant. Use the read_file tool "
                       "when asked to read files. Do not make up file contents.",
                tools=[READ_FILE_SCHEMA],
                handlers={"read_file": capture_handler},
            )

            # The model should have issued at least one tool call
            assert tool_call_received["called"], (
                f"Model did not call read_file tool. "
                f"Response was: {result[:200]}"
            )
            # The tool args should reference the file
            assert "file_path" in tool_call_received["args"]
            # The final answer should reference the content
            assert "42" in result or "answer" in result.lower()

        finally:
            os.unlink(tmp_path)

    def test_ollama_calls_web_search_tool(self):
        """Ask the LLM to search the web — it should issue a web_search call."""
        model = _ollama_tool_model()
        if not model:
            pytest.skip("No tool-capable model on Ollama")

        agent = ChatAgent(provider="ollama", model=model, max_retries=2)

        tool_call_received = {"called": False}

        def capture_handler(args):
            tool_call_received["called"] = True
            return {
                "results": [
                    {"title": "Python Tutorial", "url": "https://python.org",
                     "snippet": "Python is a programming language."},
                ]
            }

        result, history = agent.run(
            prompt="Use the web_search tool to search for 'Python tutorial'.",
            system="You are a helpful assistant. Use the web_search tool.",
            tools=[WEB_SEARCH_SCHEMA],
            handlers={"web_search": capture_handler},
        )

        assert tool_call_received["called"], (
            f"Model did not call web_search. Response: {result[:200]}"
        )

    def test_ollama_tool_call_to_final_answer_flow(self):
        """Full flow: tool call → handler → result back → final answer."""
        model = _ollama_tool_model()
        if not model:
            pytest.skip("No tool-capable model on Ollama")

        agent = ChatAgent(provider="ollama", model=model, max_retries=2)

        call_log = []

        def logging_handler(args):
            call_log.append(("read_file", args))
            return {"content": "The weather today is sunny, 22°C."}

        result, history = agent.run(
            prompt="Read the file at /weather.txt using read_file, "
                   "then summarize what it says about the weather.",
            system="Use the read_file tool to get information. "
                   "Base your answer on the tool results.",
            tools=[READ_FILE_SCHEMA],
            handlers={"read_file": logging_handler},
        )

        # Verify tool was called
        assert len(call_log) >= 1, "Handler was never called"
        # Verify history has the full cycle
        roles = [m.get("role") for m in history]
        assert "tool" in roles, "No tool result in history"
        # Final answer should exist
        assert result and len(result) > 5


# ---------------------------------------------------------------------------
# 3. Pipeline cascade: policy → llm_call → resolve → ChatAgent
# ---------------------------------------------------------------------------

class TestToolPipelineCascade:
    """Test the full cascading filter pipeline with mocks, verifying
    that plugin policy → model policy → capabilities → ChatAgent
    correctly enables/disables tools.
    """

    def test_policy_request_defaults_to_synthesis_when_tools_survive(self):
        from src.plugins.tool_policy import PluginToolPolicy

        request = PluginToolPolicy().to_permission_request(
            requested_tools=["read_file"],
        )
        plain_request = PluginToolPolicy().to_permission_request()

        assert request.model_category == "synthesis"
        assert request.requested_tools == ["read_file"]
        assert plain_request.model_category == "analysis"

    def test_policy_request_with_tools_and_no_capability_requirement_uses_synthesis(self):
        from src.plugins.tool_policy import PluginToolPolicy

        request = PluginToolPolicy(model_tools=False).to_permission_request(
            requested_tools=["read_file"],
        )

        assert request.model_category == "synthesis"
        assert request.tools is False
        assert request.requested_tools == ["read_file"]

    def test_policy_allows_tools_through_to_handler(self):
        """Tools requested by plugin, not disallowed, model supports →
        handler is called."""
        from src.plugins.tool_policy import PluginToolPolicy
        from src.llm.modality import LLMPermissionRequest, ModelCapabilities
        from src.llm.llm_call import llm_call
        from src.llm.capability_resolver import CapabilityResolver
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig
        from src.llm.modality import ModelRoute, ProcessingTier

        # Plugin policy allows read_file
        policy = PluginToolPolicy(
            tools_enabled=True,
            tools_disallowed=[],
        )
        request = policy.to_permission_request(
            model_category="synthesis",
            requested_tools=["read_file"],
        )

        # Model also allows it
        assert request.tools is True
        assert request.requested_tools == ["read_file"]

        # Set up router with fake model
        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("Got it!", [])

        config = AppConfig(model_routes={
            "analysis": ModelRoute("fake", "test", ProcessingTier.FAST),
            "synthesis": ModelRoute("fake", "test", ProcessingTier.STANDARD),
            "vision": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "speech": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "video": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
        })
        router = ModelRouter(config, fake_models={("fake", "test"): fake_model})

        # Model capabilities: tools enabled, nothing disallowed
        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="fake", model="test", tools=True,
        )

        llm_call(
            request,
            prompt="Read the file",
            model_router=router,
            capability_resolver=resolver,
        )

        # Verify generate_with_tools was called (not plain generate)
        fake_model.generate_with_tools.assert_called_once()
        call_kwargs = fake_model.generate_with_tools.call_args
        tools_sent = call_kwargs.kwargs.get("tools") or call_kwargs[1].get("tools")
        assert tools_sent is not None
        assert len(tools_sent) == 1
        assert tools_sent[0]["function"]["name"] == "read_file"

    def test_plugin_disallowed_removes_tool_before_model_check(self):
        """Plugin disallows write_file → only read_file reaches the LLM."""
        from src.plugins.tool_policy import PluginToolPolicy
        from src.llm.modality import LLMPermissionRequest, ModelCapabilities
        from src.llm.llm_call import llm_call
        from src.llm.capability_resolver import CapabilityResolver
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig
        from src.llm.modality import ModelRoute, ProcessingTier

        policy = PluginToolPolicy(
            tools_disallowed=["write_file"],
        )
        request = policy.to_permission_request(
            model_category="synthesis",
            requested_tools=["read_file", "write_file"],
        )

        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("Done", [])

        config = AppConfig(model_routes={
            "analysis": ModelRoute("fake", "test", ProcessingTier.FAST),
            "synthesis": ModelRoute("fake", "test", ProcessingTier.STANDARD),
            "vision": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "speech": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "video": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
        })
        router = ModelRouter(config, fake_models={("fake", "test"): fake_model})

        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="fake", model="test", tools=True,
        )

        llm_call(
            request,
            prompt="do stuff",
            model_router=router,
            capability_resolver=resolver,
        )

        fake_model.generate_with_tools.assert_called_once()
        call_kwargs = fake_model.generate_with_tools.call_args
        tools_sent = call_kwargs.kwargs.get("tools") or call_kwargs[1].get("tools")
        assert len(tools_sent) == 1
        assert tools_sent[0]["function"]["name"] == "read_file"

    def test_plugin_kill_switch_blocks_all_tools(self):
        """Plugin tools.enabled=false → no tools reach the LLM."""
        from src.plugins.tool_policy import PluginToolPolicy
        from src.llm.modality import LLMPermissionRequest
        from src.llm.llm_call import llm_call
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig
        from src.llm.modality import ModelRoute, ProcessingTier

        policy = PluginToolPolicy(tools_enabled=False)
        request = policy.to_permission_request(
            model_category="synthesis",
            requested_tools=["read_file"],
        )
        assert request.tools is False
        assert request.requested_tools is None

        fake_model = MagicMock()
        fake_model.generate.return_value = "No tools."

        config = AppConfig(model_routes={
            "analysis": ModelRoute("fake", "test", ProcessingTier.FAST),
            "synthesis": ModelRoute("fake", "test", ProcessingTier.STANDARD),
            "vision": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "speech": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "video": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
        })
        router = ModelRouter(config, fake_models={("fake", "test"): fake_model})

        llm_call(
            request,
            prompt="read the file",
            model_router=router,
        )

        # Should use plain generate, not generate_with_tools
        fake_model.generate.assert_called_once()
        fake_model.generate_with_tools.assert_not_called()

    def test_model_disallowed_removes_after_plugin(self):
        """Model disallowed list removes tools that passed plugin filter."""
        from src.plugins.tool_policy import PluginToolPolicy
        from src.llm.modality import ModelCapabilities
        from src.llm.llm_call import llm_call
        from src.llm.capability_resolver import CapabilityResolver
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig
        from src.llm.modality import ModelRoute, ProcessingTier

        # Plugin allows everything
        policy = PluginToolPolicy()
        request = policy.to_permission_request(
            model_category="synthesis",
            requested_tools=["read_file", "write_file"],
        )

        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("Done", [])

        config = AppConfig(model_routes={
            "analysis": ModelRoute("fake", "test", ProcessingTier.FAST),
            "synthesis": ModelRoute("fake", "test", ProcessingTier.STANDARD),
            "vision": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "speech": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "video": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
        })
        router = ModelRouter(config, fake_models={("fake", "test"): fake_model})

        # Model disallows write_file
        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="fake", model="test", tools=True,
            tools_disallowed=("write_file",),
        )

        llm_call(
            request,
            prompt="do it",
            model_router=router,
            capability_resolver=resolver,
        )

        fake_model.generate_with_tools.assert_called_once()
        call_kwargs = fake_model.generate_with_tools.call_args
        tools_sent = call_kwargs.kwargs.get("tools") or call_kwargs[1].get("tools")
        assert len(tools_sent) == 1
        assert tools_sent[0]["function"]["name"] == "read_file"

    def test_model_no_tools_capability_blocks_all(self):
        """Model capabilities.tools=false → falls through to plain generate."""
        from src.plugins.tool_policy import PluginToolPolicy
        from src.llm.modality import ModelCapabilities
        from src.llm.llm_call import llm_call
        from src.llm.capability_resolver import CapabilityResolver
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig
        from src.llm.modality import ModelRoute, ProcessingTier

        policy = PluginToolPolicy()
        request = policy.to_permission_request(
            model_category="synthesis",
            requested_tools=["read_file"],
        )

        fake_model = MagicMock()
        fake_model.generate.return_value = "No tools here."

        config = AppConfig(model_routes={
            "analysis": ModelRoute("fake", "test", ProcessingTier.FAST),
            "synthesis": ModelRoute("fake", "test", ProcessingTier.STANDARD),
            "vision": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "speech": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
            "video": ModelRoute("fake", "test", ProcessingTier.COMPLEX),
        })
        router = ModelRouter(config, fake_models={("fake", "test"): fake_model})

        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="fake", model="test", tools=False,
        )

        llm_call(
            request,
            prompt="read it",
            model_router=router,
            capability_resolver=resolver,
        )

        fake_model.generate.assert_called_once()
        fake_model.generate_with_tools.assert_not_called()
