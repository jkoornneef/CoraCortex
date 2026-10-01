"""Token and cost accounting for LLM calls.

Why this exists
---------------
Nothing recorded what an LLM call cost.  ``ChatAgent.run`` read
``response.usage`` from the provider and threw it away, so
``prompt_tokens`` / ``completion_tokens`` appeared nowhere in ``src/``.
``SkillUsageRecorder`` (``src/skills/usage.py``) records only *that* a
skill ran — no tokens, no cost, no duration.  The motivating workflow (a
plugin returns a price in USD, synthesis converts it to CAD) had no
substrate at all.

Design
------
**Attribution is per *instance*, not global.**  A five-step orchestrator
may make twenty calls; the question that matters is "what did *this*
research cost", not "what has this app cost today".  A single running
total cannot answer that.  So usage is recorded against a **scope** — a
short caller-supplied label identifying the workflow instance — and the
store keeps totals per scope alongside the grand total.

**Recording is a side channel, not a return value.**  ``ChatAgent.run``
returns ``(text, messages)`` and is called in six places; widening it to a
triple would ripple through every caller for data most of them discard.
Recording on the side means the accounting works for *all* five LLM
wirings, including the ones that bypass ``llm_call`` (image enrichment,
skill extraction, the analysis classifier) — exactly the paths a return
value would miss.

**Cost is derived, never primary.**  Providers report tokens; prices live
in configuration and change.  Tokens are the fact, cost is an opinion
about them, so the store keeps tokens authoritative and computes cost only
when a price is known.  A call with no price is recorded, not dropped.

Durability is deliberately absent.  Like ``SkillUsageRecorder``, usage is
in-process and bounded: a missed total on restart is a reporting gap, not
a correctness problem, and a write on every model call would put disk I/O
in the hot path.  Persistence belongs behind a drain, if it is ever wanted.

Known gaps
----------
* Local providers (Ollama) usually report tokens; some OpenAI-compatible
  servers report ``usage: null``.  A call with no usage is counted as a
  call with zero tokens and flagged, never silently reported as free.
* The tool loop issues several provider calls per ``run()``; ``run()``
  accumulates all of them, so one logical turn is one recorded total.
"""

from __future__ import annotations

import inspect
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


#: Providers report these in USD per million tokens.  Kept as the
#: fallback when a route carries no explicit price, and deliberately
#: conservative — a stale guess that is obviously wrong is better than a
#: confident number nobody can audit.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    # provider: (input_per_1m, output_per_1m)
    "ollama": (0.0, 0.0),          # local — free to run, not to host
    "openai": (2.50, 10.00),       # representative mid-tier model
    "google": (1.25, 5.00),
}


@dataclass(frozen=True)
class TokenUsage:
    """Tokens for one logical LLM call (or one whole tool loop).

    ``reported`` is False when the provider omitted usage entirely.  That
    is a different fact from zero tokens, so it is tracked rather than
    flattened — a run of ``reported=False`` calls means the accounting is
    blind, and should be visible as such.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reported: bool = True
    calls: int = 1

    @property
    def total_tokens(self) -> int:
        return int(self.input_tokens) + int(self.output_tokens)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Accumulate across the provider calls of one tool loop.

        ``reported`` is AND-ed: if any constituent call came back without
        usage, the total is a floor, not a measurement.
        """
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reported=self.reported and other.reported,
            calls=self.calls + other.calls,
        )

    def __bool__(self) -> bool:
        """True when this represents an actual, measurable call.

        An accumulator with no calls is falsy even though it is nominally
        ``reported``: it means "nothing has been spent yet", and treating
        that as truthy would let a turn that never reached the provider
        book a zero-token record.
        """
        return self.calls > 0 and (self.reported or self.total_tokens > 0)


@dataclass
class UsageRecord:
    """One recorded call, with enough context to audit it later."""

    scope: str
    provider: str
    model: str
    route: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    at: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if not self.at:
            self.at = datetime.now(timezone.utc).isoformat()


def estimate_cost(usage: TokenUsage, provider: str,
                  prices: dict[str, tuple[float, float]] | None = None) -> float | None:
    """Return the USD cost of *usage*, or None when no price is known.

    Returning None rather than 0.0 is deliberate: a local Ollama call is
    genuinely free, whereas an unknown provider is *unpriced*, and
    reporting that as $0.00 would understate spend in a report whose whole
    purpose is to inform a budget decision.
    """
    table = prices if prices is not None else DEFAULT_PRICES
    price = table.get((provider or "").lower())
    if price is None:
        return None
    per_in, per_out = price
    return (usage.input_tokens / 1_000_000) * per_in + \
           (usage.output_tokens / 1_000_000) * per_out


class UsageStore:
    """Thread-safe accumulation of :class:`UsageRecord` by scope.

    A process-wide default is exposed via :func:`get_usage_store`, but the
    class takes no global state itself, so tests can construct their own
    and be fully isolated.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_scope: dict[str, list[UsageRecord]] = defaultdict(list)
        self._all: list[UsageRecord] = []

    # -- recording ---------------------------------------------------------

    def record(
        self,
        usage: TokenUsage,
        *,
        provider: str,
        model: str,
        scope: str = "",
        route: str = "",
        label: str = "",
    ) -> UsageRecord:
        """Record one logical call.  Returns the stored record.

        ``scope`` is the workflow-instance key.  The empty string is a
        valid scope meaning "unattributed", kept separately so unattributed
        calls are visible in :meth:`summary` rather than folded into some
        arbitrary bucket.
        """
        rec = UsageRecord(
            scope=scope or "",
            provider=provider or "",
            model=model or "",
            route=route or "",
            usage=usage,
            label=label or "",
        )
        with self._lock:
            self._by_scope[rec.scope].append(rec)
            self._all.append(rec)
        return rec

    def record_call(
        self,
        *,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reported: bool = True,
        scope: str = "",
        route: str = "",
        label: str = "",
    ) -> UsageRecord:
        """Convenience wrapper around :meth:`record` for raw token counts."""
        return self.record(
            TokenUsage(
                input_tokens=int(prompt_tokens or 0),
                output_tokens=int(completion_tokens or 0),
                reported=bool(reported),
            ),
            provider=provider, model=model,
            scope=scope, route=route, label=label,
        )

    # -- reading -----------------------------------------------------------

    def scopes(self) -> list[str]:
        """Known scope keys, in first-seen order."""
        with self._lock:
            seen: list[str] = []
            for rec in self._all:
                if rec.scope not in seen:
                    seen.append(rec.scope)
            return seen

    def records(self, scope: str | None = None) -> list[UsageRecord]:
        """Records for one scope, or everything when *scope* is None."""
        with self._lock:
            if scope is None:
                return list(self._all)
            return list(self._by_scope.get(scope, ()))

    def total(self, scope: str | None = None) -> TokenUsage:
        """Summed usage for one scope, or across all scopes."""
        acc = TokenUsage(reported=True, calls=0)
        for rec in self.records(scope):
            acc = acc + rec.usage
        return acc

    def summary(self, scope: str | None = None,
                prices: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
        """A report dict: tokens, calls, cost, and whether cost is known.

        ``cost_usd`` is None when the provider has no configured price, and
        ``cost_known`` says so explicitly.  A report that silently showed
        $0.00 for an unpriced provider would read as "free" and be trusted.
        """
        recs = self.records(scope)
        total = self.total(scope)
        provider = recs[-1].provider if recs else ""
        cost = estimate_cost(total, provider, prices) if recs else None
        return {
            "scope": scope,
            "calls": len(recs),
            "provider_calls": total.calls,
            "input_tokens": total.input_tokens,
            "output_tokens": total.output_tokens,
            "total_tokens": total.total_tokens,
            "usage_reported": total.reported,
            "cost_usd": cost,
            "cost_known": cost is not None,
        }

    def drain(self) -> list[UsageRecord]:
        """Return and clear everything recorded.

        Mirrors :meth:`SkillUsageRecorder.drain` so the reflection/sync
        pass has one shape to deal with.  Draining loses nothing that
        matters for an in-memory accounting surface.
        """
        with self._lock:
            out = list(self._all)
            self._all.clear()
            self._by_scope.clear()
            return out

    def reset(self) -> None:
        """Drop all records without returning them."""
        with self._lock:
            self._all.clear()
            self._by_scope.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._all)


_DEFAULT = UsageStore()


def get_usage_store() -> UsageStore:
    """Return the process-wide usage store."""
    return _DEFAULT


# ---------------------------------------------------------------------------
# Reading usage off a provider response
# ---------------------------------------------------------------------------

def usage_kwargs_for(fn: Callable, **wanted: Any) -> dict[str, Any]:
    """Return the subset of *wanted* kwargs that *fn* actually accepts.

    Routers and models flowing through this code are duck-typed — plugins,
    tests and older callers supply their own objects with narrower
    signatures.  Passing a kwarg such a caller does not declare turns it
    into a ``TypeError``, and because the skill-routing phase swallows
    exceptions the failure is *silent*: routing quietly degrades to
    single-phase and the skill simply stops being selected.  A warning in
    a log is not a sufficient signal for "your skill no longer runs".

    Filtering is **per keyword**, not all-or-nothing.  Callers routinely
    mix a usage kwarg with a pre-existing one (``system=`` here), and a
    delegate may accept the second but not the first; dropping both would
    silently change unrelated behaviour.

    A signature that merely *looks* open — a bare ``(prompt, **kwargs)``
    — is treated as accepting nothing.  Nothing in production needs that
    case, and a mock reporting a catch-all while forwarding to a narrower
    callable cannot be told apart from a real one by introspection.
    Losing usage attribution is a far better failure than losing a
    feature.
    """
    if not wanted:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {name: value for name, value in wanted.items() if name in params}


def usage_from_response(response: Any) -> TokenUsage:
    """Extract a :class:`TokenUsage` from a provider chat-completion object.

    Defensive by necessity: ``usage`` is ``None`` on several
    OpenAI-compatible servers, and the field names are not standardised
    across the SDK versions CoraCortex supports.  Anything unreadable
    yields ``reported=False`` with zero tokens, which the store keeps as
    "we were not told" rather than "it was free".
    """
    raw = getattr(response, "usage", None)
    if raw is None and isinstance(response, dict):
        raw = response.get("usage")
    if raw is None:
        return TokenUsage(reported=False)

    def _field(*names: str) -> int | None:
        for name in names:
            value = getattr(raw, name, None)
            if value is None and isinstance(raw, dict):
                value = raw.get(name)
            if value is not None:
                # Require a genuine number. ``int()`` accepts anything with
                # ``__int__`` — including a MagicMock, which returns 1 — so
                # a mocked response would otherwise be recorded as a real
                # one-token call.  Silently wrong accounting is worse than
                # none: it would survive a test and be believed.
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return None
                try:
                    return int(value)
                except (TypeError, ValueError, OverflowError):
                    return None
        return None

    prompt = _field("prompt_tokens", "input_tokens")
    completion = _field("completion_tokens", "output_tokens")
    if prompt is None and completion is None:
        return TokenUsage(reported=False)
    return TokenUsage(
        input_tokens=prompt or 0,
        output_tokens=completion or 0,
        reported=True,
    )
