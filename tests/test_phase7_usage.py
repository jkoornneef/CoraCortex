"""Usage and cost capture — 7.1/7.2 of the LLM refactor.

Why this file exists
--------------------
Nothing recorded what an LLM call cost.  ``ChatAgent.run`` read
``response.usage`` and discarded it, so ``prompt_tokens`` /
``completion_tokens`` appeared nowhere in ``src/``.  The motivating
workflow — a plugin returns a price in USD, synthesis converts it to CAD —
had no substrate at all.

Two decisions are pinned here.

**Attribution is per instance, not global.**  A five-step orchestrator may
make twenty calls.  The question worth answering is "what did *this*
research cost", not "what has this app cost today".  ``UsageStore`` keys
totals by a caller-supplied scope for exactly that reason.

**A missing report is not a zero.**  Several OpenAI-compatible servers
return ``usage: null``.  Flattening that to "zero tokens" would report an
unmeasured call as a free one, so ``TokenUsage.reported`` tracks the
difference and the store surfaces it.

Timing note: none needed — usage accounting is pure arithmetic. The frozen
conftest clock is harmless here precisely because nothing reads a duration.
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest

from src.llm.llmrequest import ChatAgent
from src.llm.usage import (
    DEFAULT_PRICES,
    TokenUsage,
    UsageStore,
    estimate_cost,
    usage_from_response,
    usage_kwargs_for,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _Usage:
    """Stands in for the provider's usage object."""

    def __init__(self, prompt_tokens=None, completion_tokens=None):
        if prompt_tokens is not None:
            self.prompt_tokens = prompt_tokens
        if completion_tokens is not None:
            self.completion_tokens = completion_tokens


def _text_response(text="ok", usage=_Usage(100, 50)):
    msg = MagicMock()
    msg.content = text
    msg.tool_calls = None
    msg.model_dump = lambda **k: {"role": "assistant", "content": text}
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


def _tool_response(name="calculate", usage=_Usage(80, 20)):
    tc = MagicMock(id="call_1")
    tc.function.name = name
    tc.function.arguments = "{}"
    msg = MagicMock()
    msg.content = None
    msg.tool_calls = [tc]
    msg.model_dump = lambda **k: {"role": "assistant", "content": ""}
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


def _agent(*responses):
    agent = ChatAgent.__new__(ChatAgent)
    agent.client = MagicMock()
    agent.model = "test-model"
    agent.provider = "ollama"
    agent.max_iterations = 10
    agent.max_retries = 1
    agent.client.chat.completions.create.side_effect = list(responses)
    return agent


@pytest.fixture(autouse=True)
def _isolated_store(monkeypatch):
    """Point the process-wide store at a fresh one for every test.

    ``llmrequest`` calls ``get_usage_store()`` at record time, so patching
    the accessor is what gives isolation — constructing a ``UsageStore``
    locally would not intercept it.
    """
    import src.llm.llmrequest as llmrequest

    store = UsageStore()
    monkeypatch.setattr(llmrequest, "get_usage_store", lambda: store)
    return store


# ---------------------------------------------------------------------------
# Reading usage off a response
# ---------------------------------------------------------------------------

class TestUsageFromResponse:
    def test_standard_field_names(self):
        assert usage_from_response(_text_response()) == TokenUsage(
            input_tokens=100, output_tokens=50, reported=True,
        )

    def test_alternate_field_names_are_accepted(self):
        """input/output naming, used by some OpenAI-compatible servers."""
        class Alt:
            input_tokens = 11
            output_tokens = 3
        r = MagicMock()
        r.usage = Alt()
        got = usage_from_response(r)
        assert (got.input_tokens, got.output_tokens) == (11, 3)

    def test_a_dict_response_is_understood(self):
        got = usage_from_response(
            {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        )
        assert got.total_tokens == 10

    def test_null_usage_is_reported_as_unmeasured_not_zero(self):
        """The distinction that keeps a broken report from reading as free."""
        got = usage_from_response(_text_response(usage=None))
        assert got.reported is False
        assert got.total_tokens == 0
        assert not got, "an unmeasured call must not look like a real one"

    def test_a_mocked_usage_is_not_counted_as_one_token(self):
        """``int(MagicMock())`` is 1 — a silent miscount that would pass a test.

        Every existing tool-loop test mocks the provider response, so a
        permissive parser books a fabricated token for each. Requiring a
        real number keeps those records honestly unmeasured.
        """
        response = MagicMock()          # usage attribute is itself a Mock
        assert usage_from_response(response).reported is False

    def test_a_non_numeric_token_count_is_rejected(self):
        class Weird:
            prompt_tokens = "many"
            completion_tokens = None
        r = MagicMock()
        r.usage = Weird()
        assert usage_from_response(r).reported is False

    def test_a_partial_report_keeps_what_it_got(self):
        got = usage_from_response(_text_response(usage=_Usage(prompt_tokens=42)))
        assert got.input_tokens == 42
        assert got.reported is True


# ---------------------------------------------------------------------------
# TokenUsage arithmetic
# ---------------------------------------------------------------------------

class TestTokenUsageArithmetic:
    def test_addition_sums_both_sides(self):
        total = TokenUsage(10, 5) + TokenUsage(3, 2)
        assert (total.input_tokens, total.output_tokens) == (13, 7)
        assert total.calls == 2

    def test_reported_is_anded_so_a_total_is_a_floor(self):
        """One blind call makes the whole total a lower bound."""
        total = TokenUsage(10, 5, reported=True) + TokenUsage(1, 1, reported=False)
        assert total.reported is False

    def test_total_tokens(self):
        assert TokenUsage(4, 6).total_tokens == 10

    def test_an_empty_accumulator_is_falsy(self):
        assert not TokenUsage(reported=True, calls=0)


# ---------------------------------------------------------------------------
# 7.1 — capture
# ---------------------------------------------------------------------------

class TestCapture:
    def test_a_plain_call_is_recorded(self, _isolated_store):
        agent = _agent(_text_response())
        agent.run(prompt="hi")

        assert len(_isolated_store) == 1
        rec = _isolated_store.records()[0]
        assert rec.usage.input_tokens == 100
        assert rec.usage.output_tokens == 50
        assert rec.provider == "ollama"

    def test_a_tool_loop_accumulates_every_provider_call(self, _isolated_store):
        """One logical turn can cost several calls; all of them were spent."""
        agent = _agent(
            _tool_response(usage=_Usage(80, 20)),
            _text_response("done", usage=_Usage(120, 60)),
        )
        agent.run(
            prompt="compute",
            tools=[{"type": "function", "function": {"name": "calculate"}}],
            handlers={"calculate": lambda a: "42"},
        )

        rec = _isolated_store.records()[0]
        assert rec.usage.input_tokens == 200, "80 + 120"
        assert rec.usage.output_tokens == 80, "20 + 60"
        assert rec.usage.calls == 2, "one record for the whole turn"

    def test_a_turn_that_never_reached_the_provider_records_nothing(
        self, _isolated_store
    ):
        """No billable response means no record, not a zero-token one."""
        agent = _agent()
        agent.client.chat.completions.create.side_effect = RuntimeError("down")

        with pytest.raises(RuntimeError):
            agent.run(prompt="hi")

        assert len(_isolated_store) == 0

    def test_usage_is_still_recorded_when_the_turn_raises(self, _isolated_store):
        """Tokens spent are spent, whether or not the turn succeeded.

        A tool loop that burns three calls and then hits the iteration
        ceiling has still cost three calls.
        """
        agent = _agent(_tool_response(), _tool_response(), _tool_response())
        agent.max_iterations = 3
        with pytest.raises(RuntimeError):
            agent.run(
                prompt="loop",
                tools=[{"type": "function", "function": {"name": "calculate"}}],
                handlers={"calculate": lambda a: "42"},
            )

        assert len(_isolated_store) == 1
        assert _isolated_store.records()[0].usage.calls == 3

    def test_the_return_contract_is_unchanged(self, _isolated_store):
        """Six call sites destructure a 2-tuple; that must not change."""
        agent = _agent(_text_response("the answer"))
        result = agent.run(prompt="hi")
        assert isinstance(result, tuple) and len(result) == 2
        assert result[0] == "the answer"

    def test_each_turn_records_separately(self, _isolated_store):
        agent = _agent(_text_response(), _text_response())
        agent.run(prompt="one")
        agent.run(prompt="two")
        assert len(_isolated_store) == 2

    def test_a_broken_store_cannot_break_a_turn(self, monkeypatch, _isolated_store):
        """Accounting must never cost the user their answer."""
        import src.llm.llmrequest as llmrequest

        def explode(*a, **k):
            raise RuntimeError("store down")

        monkeypatch.setattr(llmrequest, "get_usage_store", explode)
        agent = _agent(_text_response("still works"))
        assert agent.run(prompt="hi")[0] == "still works"

    def test_a_constructed_agent_knows_its_provider(self, monkeypatch):
        """A real ChatAgent must be able to name its provider.

        Found by running against live Ollama: ``ChatAgent`` accepted
        ``provider`` as a constructor argument but never stored it, so
        every record raised AttributeError and was swallowed by the
        recording guard.  Usage was silently never captured in production
        while every hand-built fixture in this file passed, because they
        set ``provider`` by hand.
        """
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        agent = ChatAgent(provider="ollama", model="qwen3.5")
        assert agent.provider == "ollama"
        assert agent.model == "qwen3.5"

    def test_recording_a_constructed_agent_does_not_raise(
        self, monkeypatch, _isolated_store
    ):
        """The end-to-end shape: a real agent, a stubbed client, a record."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        agent = ChatAgent(provider="ollama", model="qwen3.5")
        agent.client = MagicMock()
        agent.max_iterations = 10
        agent.max_retries = 1
        agent.client.chat.completions.create.return_value = _text_response(
            "hi", usage=_Usage(5, 3),
        )

        agent.run(prompt="q", usage_scope="live")

        recs = _isolated_store.records()
        assert len(recs) == 1
        assert recs[0].provider == "ollama"
        assert recs[0].scope == "live"
        assert recs[0].usage.total_tokens == 8


# ---------------------------------------------------------------------------
# Per-instance attribution
# ---------------------------------------------------------------------------

class TestPerInstanceAttribution:
    def test_a_scope_is_recorded(self, _isolated_store):
        agent = _agent(_text_response())
        agent.run(prompt="hi", usage_scope="wf-42", usage_label="step-1")

        rec = _isolated_store.records()[0]
        assert rec.scope == "wf-42"
        assert rec.label == "step-1"

    def test_two_workflows_are_totalled_separately(self, _isolated_store):
        """The whole reason usage is scoped: 'what did *this* cost?'."""
        for _ in range(3):
            _agent(_text_response(usage=_Usage(10, 5))).run(
                prompt="a", usage_scope="research",
            )
        _agent(_text_response(usage=_Usage(100, 50))).run(
            prompt="b", usage_scope="chat",
        )

        assert _isolated_store.total("research").input_tokens == 30
        assert _isolated_store.total("chat").input_tokens == 100
        # The grand total spans both, but each stays addressable.
        assert _isolated_store.total().input_tokens == 130

    def test_an_unattributed_call_is_visible_not_folded_away(self, _isolated_store):
        _agent(_text_response()).run(prompt="a", usage_scope="wf")
        _agent(_text_response()).run(prompt="b")

        assert "" in _isolated_store.scopes()
        assert len(_isolated_store.records("")) == 1
        assert len(_isolated_store.records("wf")) == 1

    def test_scopes_are_listed_in_first_seen_order(self, _isolated_store):
        for scope in ("b", "a", "c"):
            _agent(_text_response()).run(prompt="x", usage_scope=scope)
        assert _isolated_store.scopes() == ["b", "a", "c"]


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

class TestCost:
    def test_cost_is_computed_from_tokens(self):
        usage = TokenUsage(1_000_000, 1_000_000)
        cost = estimate_cost(usage, "openai")
        assert cost == pytest.approx(2.50 + 10.00)

    def test_a_local_provider_is_free(self):
        assert estimate_cost(TokenUsage(1_000_000, 1_000_000), "ollama") == 0.0

    def test_an_unknown_provider_is_unpriced_not_free(self):
        """None, not 0.0 — a $0.00 report reads as 'free' and gets trusted."""
        assert estimate_cost(TokenUsage(1000, 1000), "mystery-vendor") is None

    def test_a_custom_price_table_overrides_the_default(self):
        prices = {"openai": (1.0, 2.0)}
        cost = estimate_cost(TokenUsage(1_000_000, 0), "openai", prices)
        assert cost == pytest.approx(1.0)

    def test_summary_flags_an_unknown_cost(self, _isolated_store):
        _isolated_store.record_call(
            provider="mystery", model="m", prompt_tokens=100, completion_tokens=10,
        )
        report = _isolated_store.summary()
        assert report["cost_usd"] is None
        assert report["cost_known"] is False

    def test_summary_reports_tokens_and_calls(self, _isolated_store):
        _isolated_store.record_call(
            provider="openai", model="gpt", prompt_tokens=100, completion_tokens=20,
            scope="wf",
        )
        report = _isolated_store.summary("wf")
        assert report["calls"] == 1
        assert report["total_tokens"] == 120
        assert report["usage_reported"] is True
        assert report["cost_known"] is True

    def test_summary_surfaces_an_unmeasured_turn(self, _isolated_store):
        """A run of these means the accounting is blind, and says so."""
        _isolated_store.record(
            TokenUsage(reported=False), provider="ollama", model="m",
        )
        assert _isolated_store.summary()["usage_reported"] is False

    def test_an_empty_summary_is_zero_and_priced(self, _isolated_store):
        report = _isolated_store.summary("never-used")
        assert report["calls"] == 0
        assert report["total_tokens"] == 0
        assert report["cost_known"] is False


# ---------------------------------------------------------------------------
# Store hygiene
# ---------------------------------------------------------------------------

class TestStore:
    def test_drain_empties_the_store(self, _isolated_store):
        _isolated_store.record_call(provider="ollama", model="m", prompt_tokens=1)
        assert len(_isolated_store.drain()) == 1
        assert len(_isolated_store) == 0
        assert _isolated_store.drain() == []

    def test_reset_empties_without_returning(self, _isolated_store):
        _isolated_store.record_call(provider="ollama", model="m", prompt_tokens=1)
        _isolated_store.reset()
        assert len(_isolated_store) == 0

    def test_concurrent_records_are_not_lost(self):
        """Web, email and scheduler threads all record into this store."""
        store = UsageStore()
        start = threading.Barrier(4, timeout=5)

        def worker(n):
            start.wait()
            for i in range(25):
                store.record_call(
                    provider="ollama", model="m",
                    prompt_tokens=1, scope=f"w{n}",
                )

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(store) == 100
        assert store.total().input_tokens == 100

    def test_a_record_gets_a_timestamp(self, _isolated_store):
        rec = _isolated_store.record_call(provider="ollama", model="m")
        assert rec.at, "a record without a timestamp cannot be aged"


# ---------------------------------------------------------------------------
# The signature shim
# ---------------------------------------------------------------------------

class TestUsageKwargsFor:
    def test_a_narrow_signature_drops_the_kwargs(self):
        """A duck-typed model that does not declare them still works.

        This is the silent-failure guard: passing them unconditionally
        raised TypeError, which the routing phase swallowed, and skill
        routing quietly degraded to single-phase.
        """
        def narrow(prompt, *, system=None):
            return prompt

        assert usage_kwargs_for(narrow, usage_scope="s", usage_label="l") == {}

    def test_a_declaring_signature_keeps_them(self):
        def wide(prompt, *, usage_scope="", usage_label=""):
            return prompt

        got = usage_kwargs_for(wide, usage_scope="s", usage_label="l")
        assert got == {"usage_scope": "s", "usage_label": "l"}

    def test_filtering_is_per_keyword(self):
        """Mixing a usage kwarg with a pre-existing one must not drop both."""
        def partial(prompt, *, system=None):
            return prompt

        got = usage_kwargs_for(partial, system="s", usage_scope="scope")
        assert got == {"system": "s"}, "system survives, usage_scope does not"

    def test_a_bare_catch_all_is_treated_as_narrow(self):
        """A mock reporting ``**kwargs`` may forward to something narrower."""
        def look_open(prompt, **kwargs):
            return prompt

        assert usage_kwargs_for(look_open, usage_scope="s") == {}

    def test_no_wanted_kwargs_yields_nothing(self):
        assert usage_kwargs_for(lambda prompt: prompt) == {}

    def test_an_unintrospectable_callable_is_tolerated(self):
        assert usage_kwargs_for(print, usage_scope="s") == {}
