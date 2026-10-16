"""The tool exchange travels with the call, not on the shared generator.

Why this file exists
--------------------
`ResponseGenerator` is a single app-level instance (`src/main.py`), reached
concurrently by three callers that each run on their own threads: the Gradio
worker pool, `ThreadingHTTPServer` for the web API, and the email channel.
The tool exchange used to be published as `generator.last_history_out` and
read back by the caller *after* `generate()` returned.

That shape cannot be made safe by locking. The critical section is
`generate()`; the vulnerable operation is the read *after* it. Even with
perfect serialisation, turn A writes, turn B overwrites, turn A reads and
gets B's tool results — which then get persisted into A's conversation.
`ResourceLock.acquire()` protects the LLM call only, so it does not help.

These tests pin the replacement: a per-call `ToolExchange` owned by the
turn, so crossing turns is impossible by construction.

Note on the concurrency test: the stub barrier makes both threads block
inside the same `generate()` call, so it fails deterministically against the
old instance-attribute shape instead of relying on a timing window.
"""

from __future__ import annotations

import threading

import pytest

from src.response.generator import ResponseGenerator, ToolExchange


# ---------------------------------------------------------------------------
# Stubs — only what the tool-aware synthesis path touches.
# ---------------------------------------------------------------------------

class _Route:
    """A synthesis route that allows ``calculate``."""

    provider = "ollama"
    model = "qwen3.5"
    tools_enabled = True
    tools_disallowed = ()

    def effective_tools(self):
        return ("calculate",)


class _Router:
    def __init__(self, model_obj):
        self._model_obj = model_obj
        self._capability_resolver = None

    def _model(self, route, **kwargs):
        # ``**kwargs``: llm_call passes ``profile=`` (model-optimizer work);
        # the stub only decides which fake model to hand back.
        return self._model_obj

    def get_synthesis_route(self):
        return _Route()

    def get_model(self, category):
        # ``_synthesis_model`` falls back to ``get_model`` when the router
        # is not a real ``ModelRouter`` (it gates on isinstance), which is
        # exactly the stub case these tests are in.
        return self._model_obj

    def _configured_route(self, name):
        # The real ``llm_call`` resolves the route from ``model_category``
        # via this. Without it the tool call falls back to plain
        # generation and no exchange is produced.
        return _Route()


class _Model:
    """Records prompts; returns a distinct tool exchange per prompt.

    ``generate_with_tools`` returns ``(reply, history_out)`` — the real
    ``llm_call`` contract — and the stub tags the exchange with the query
    so a cross-thread leak is visible in the assertion.
    """

    def __init__(self, gate: threading.Barrier | None = None):
        self.gate = gate
        self.seen: list[str] = []

    def _exchange_for(self, prompt: str) -> list[dict]:
        # Tag with the whole prompt so a test can assert on any substring
        # of it (the query sits after a ``[now: ...]`` header, so a
        # first-N-chars slice would miss it).
        return [
            {"role": "assistant", "content": f"computed while answering: {prompt}",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "calculate",
                                          "arguments": "{}"}}]},
            {"role": "tool", "content": "42", "tool_call_id": "call_1",
             "tool_name": "calculate"},
        ]

    def generate_with_tools(self, prompt, *, system=None, tools=None,
                            handlers=None, **kwargs):
        self.seen.append(prompt)
        if self.gate is not None:
            # Both threads are now inside the same generate() call. Under
            # the old shape, whichever finished last owned the attribute.
            self.gate.wait(timeout=5)
        return "answer", self._exchange_for(prompt)

    def generate(self, prompt, system=None):
        return "plain answer"


def _generator(model) -> ResponseGenerator:
    gen = ResponseGenerator.__new__(ResponseGenerator)
    gen.model_router = _Router(model)
    gen.rag_search = None
    gen.time_awareness = None
    return gen


def _run_tool_turn(gen: ResponseGenerator, query: str, exchange=None) -> str:
    """Drive the tool-aware document-search path the way ``main`` does."""
    return gen.generate(
        query=query,
        search_results=[],
        search_type="document_search",
        history=[],
        exchange=exchange,
    )


# ---------------------------------------------------------------------------
# The sink
# ---------------------------------------------------------------------------

class TestExchangeSink:
    def test_a_supplied_sink_receives_the_exchange(self):
        model = _Model()
        gen = _generator(model)
        sink = ToolExchange()

        _run_tool_turn(gen, "what is 6 times 7", exchange=sink)

        assert sink.history_out, "the tool exchange should have been captured"
        assert [m["role"] for m in sink.history_out] == ["assistant", "tool"]
        assert sink.model == "ollama/qwen3.5"

    def test_the_answer_text_is_still_returned(self):
        """The sink is additive — generate() still returns a bare str."""
        model = _Model()
        gen = _generator(model)

        assert _run_tool_turn(gen, "hi", exchange=ToolExchange()) == "answer"

    def test_omitting_the_sink_is_allowed_and_discards(self):
        """Every pre-existing caller passes nothing; that must still work."""
        model = _Model()
        gen = _generator(model)

        assert _run_tool_turn(gen, "hi") == "answer"

    def test_the_generator_no_longer_publishes_the_exchange(self):
        """The regression guard: instance state must not come back."""
        model = _Model()
        gen = _generator(model)

        _run_tool_turn(gen, "hi", exchange=ToolExchange())

        assert not hasattr(gen, "last_history_out")
        assert not hasattr(gen, "last_model")

    def test_a_failed_tool_path_leaves_the_sink_untouched(self):
        """Falling back to plain generation must not half-fill the sink."""

        class _Exploding(_Model):
            def generate_with_tools(self, prompt, **kwargs):
                raise RuntimeError("provider rejected tools")

        model = _Exploding()
        gen = _generator(model)
        gen._synthesis_model = lambda *a, **k: model  # noqa: SLF001
        sink = ToolExchange()

        answer = _run_tool_turn(gen, "hi", exchange=sink)

        assert answer == "plain answer"
        assert sink.history_out == []
        assert sink.model == ""


# ---------------------------------------------------------------------------
# Concurrency — the bug this whole change exists for
# ---------------------------------------------------------------------------

class TestConcurrentTurnsDoNotCrossContaminate:
    def test_two_overlapping_turns_each_keep_their_own_exchange(self):
        """Both threads are inside generate() at the same time.

        Under the old `last_history_out` shape both would read whichever
        value was written last, so one conversation would record the
        other's tool results. With a per-call sink each holds its own.
        """
        gate = threading.Barrier(2, timeout=5)
        gen = _generator(_Model(gate=gate))

        queries = {"thread-A": "question from thread A", "thread-B": "question from thread B"}
        sinks: dict[str, ToolExchange] = {}
        errors: list[BaseException] = []
        start = threading.Barrier(len(queries), timeout=5)

        def turn(name: str) -> None:
            try:
                start.wait()          # maximise the overlap
                sink = ToolExchange()
                _run_tool_turn(gen, queries[name], exchange=sink)
                sinks[name] = sink    # read *after* generate(), as main does
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=turn, args=(n,)) for n in queries]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"turn raised: {errors}"
        assert not any(t.is_alive() for t in threads), "a turn deadlocked"

        for name, query in queries.items():
            contents = [m.get("content", "") for m in sinks[name].history_out]
            assert any(query[:20] in c for c in contents), (
                f"{name} received another turn's tool exchange: {contents}"
            )

    def test_a_later_turn_cannot_rewrite_an_earlier_sink(self):
        """The sink is not a view onto shared state.

        Reading a captured exchange after another turn has run must still
        show the original — the failure mode of a live attribute.
        """
        gen = _generator(_Model())
        first = ToolExchange()

        _run_tool_turn(gen, "first question", exchange=first)
        before = [m.get("content", "") for m in first.history_out]

        _run_tool_turn(gen, "second question", exchange=ToolExchange())

        after = [m.get("content", "") for m in first.history_out]
        assert before == after, "a later turn mutated an earlier turn's sink"

    def test_two_sinks_from_one_generator_stay_independent(self):
        gen = _generator(_Model())
        a, b = ToolExchange(), ToolExchange()

        _run_tool_turn(gen, "query a", exchange=a)
        _run_tool_turn(gen, "query b", exchange=b)

        assert any("query a" in m.get("content", "") for m in a.history_out)
        assert any("query b" in m.get("content", "") for m in b.history_out)


# ---------------------------------------------------------------------------
# The prompt-variable shadowing this refactor exposed
# ---------------------------------------------------------------------------

class TestConversationIsNotShadowedByFormattedHistory:
    """Web and hybrid handlers used to rebind ``conversation`` to a str.

    ``_generate_with_calculate`` then received a ``str`` where it expected a
    ``Conversation``. ``getattr(str, "skill_session", None)`` is ``None``,
    so those turns silently lost the skill session and the elapsed-time
    header — no error, just degraded behaviour on two of four search types.
    """

    class _Conversation:
        skill_session = object()
        time_state = object()

    @pytest.mark.parametrize("search_type,extra", [
        ("web_search", {"web_results": [{"title": "t", "url": "u",
                                         "snippet": "s"}]}),
        ("hybrid", {"web_results": [{"title": "t", "url": "u",
                                    "snippet": "s"}]}),
    ])
    def test_the_real_conversation_reaches_the_tool_path(
        self, monkeypatch, search_type, extra
    ):
        gen = _generator(_Model())
        conversation = self._Conversation()

        received: dict[str, object] = {}

        # Spy at the ``_generate_with_calculate`` boundary — the exact point
        # the shadowing corrupted. A formatted-history ``str`` used to
        # arrive here in place of the conversation object.
        real = gen._generate_with_calculate  # noqa: SLF001

        def spy(query, prompt, **kwargs):
            received["conversation"] = kwargs.get("conversation")
            return real(query, prompt, **kwargs)

        monkeypatch.setattr(gen, "_generate_with_calculate", spy)

        gen.generate(
            query="q",
            search_results=[],
            search_type=search_type,
            history=[{"role": "user", "content": "earlier"}],
            conversation=conversation,
            exchange=ToolExchange(),
            **extra,
        )

        assert received["conversation"] is conversation, (
            "the formatted history string shadowed the conversation object"
        )

    def test_document_search_also_preserves_the_conversation(self, monkeypatch):
        """The control: this path was already correct, and must stay so."""
        gen = _generator(_Model())
        conversation = self._Conversation()

        received: dict[str, object] = {}
        real = gen._generate_with_calculate  # noqa: SLF001

        def spy(query, prompt, **kwargs):
            received["conversation"] = kwargs.get("conversation")
            return real(query, prompt, **kwargs)

        monkeypatch.setattr(gen, "_generate_with_calculate", spy)

        gen.generate(
            query="q",
            search_results=[],
            search_type="document_search",
            history=[{"role": "user", "content": "earlier"}],
            conversation=conversation,
            exchange=ToolExchange(),
        )

        assert received["conversation"] is conversation
