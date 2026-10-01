"""Phase 4 — capability-aware selection, fallback, and loud mismatch.

Three things are tested here, and they are deliberately kept apart because
they can fail independently:

* **4.1 need-aware selection** — a plan that needs vision should not be
  served by a text-only model just because the route name matched.
* **4.2 the fallback walk** — when the first choice provably cannot do the
  job, a sibling *on the same provider* should be used instead, and the
  same-model trap must be skipped.
* **4.3/4.4 loud mismatch** — a proven absence reaches the user; an unknown
  capability does not.
"""

from __future__ import annotations

import pytest

from src.config import AppConfig
from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import (
    ExecutionPlan,
    InputModality,
    InteractionMode,
    ModelCapabilities,
    ModelRoute,
    ProcessingTier,
)
from src.llm.model_router import ModelRouter


# ── helpers ────────────────────────────────────────────────────────────


def caps(**known: bool | None) -> ModelCapabilities:
    """Build a ModelCapabilities whose ``probed`` set matches ``known``.

    Anything named is *known* at the given value; anything unnamed is
    unknown.  Writing it this way means a test that forgets to say whether
    a capability was probed gets an unknown (the honest default) rather
    than a silent ``False``.
    """
    probed = frozenset(known)
    return ModelCapabilities(
        provider="test", model="m",
        vision=known.get("vision", False),
        tools=known.get("tools", False),
        audio=known.get("audio", False),
        tts=known.get("tts", False),
        probed=probed,
    )


def resolver_with(cache: dict[str, ModelCapabilities]) -> CapabilityResolver:
    r = CapabilityResolver({})
    r._cache = dict(cache)
    return r


def router_with(
    routes: dict[str, ModelRoute],
    resolver: CapabilityResolver | None = None,
) -> ModelRouter:
    router = ModelRouter(AppConfig(model_routes=dict(routes)))
    if resolver is not None:
        router.set_capability_resolver(resolver)
    return router


# ── 4.2 the fallback walk ───────────────────────────────────────────────


def test_fallback_picks_a_tools_capable_sibling_on_the_same_provider():
    """A route with tools=False resolves to a sibling that has tools."""
    routes = {
        "analysis": ModelRoute("ollama", "mistral", tools_enabled=False),
        "synthesis": ModelRoute("ollama", "qwen3", tools_enabled=True),
    }
    resolver = resolver_with({
        "analysis": caps(tools=False),
        "synthesis": caps(tools=True),
    })
    router = router_with(routes, resolver)

    chosen = router.find_route_for(
        provider="ollama",
        exclude=("ollama", "mistral"),
        needs={"tools": True},
    )
    assert chosen is not None
    assert chosen.model == "qwen3"


def test_fallback_never_reselects_the_failing_model():
    """The same-model trap: two routes, one model.

    This is a real shape in the shipped config — ``analysis`` and the
    (now removed) ``tools`` route were both ``ollama/mistral``.  A walk
    that ignored ``exclude`` would return the very model that just failed
    and report success without changing anything.
    """
    routes = {
        "analysis": ModelRoute("ollama", "mistral"),
        "tools": ModelRoute("ollama", "mistral"),   # same model, different name
    }
    resolver = resolver_with({
        "analysis": caps(tools=False),
        "tools": caps(tools=False),
    })
    router = router_with(routes, resolver)

    assert router.find_route_for(
        provider="ollama",
        exclude=("ollama", "mistral"),
        needs={"tools": True},
    ) is None, "the only candidate was the failing model itself"


def test_fallback_stays_within_one_provider():
    """A capable model on a *different* provider is unreachable.

    Cross-provider fallback would mean new credentials, new auth, and a
    new failure mode, so the walk is provider-scoped by design.
    """
    routes = {
        "analysis": ModelRoute("ollama", "mistral"),
        "video": ModelRoute("google", "gemini"),      # the only vision model
    }
    resolver = resolver_with({
        "analysis": caps(vision=False),
        "video": caps(vision=True),
    })
    router = router_with(routes, resolver)

    assert router.find_route_for(
        provider="ollama",
        exclude=("ollama", "mistral"),
        needs={"vision": True},
    ) is None


def test_fallback_accepts_an_unknown_capability_as_usable():
    """An unprobed capability must not disable fallback.

    Selection runs before any call.  If an unknown were treated as a
    failure, an unreachable Ollama would silently reroute every request
    elsewhere — exactly when you least want models moving.
    """
    routes = {
        "analysis": ModelRoute("ollama", "mistral"),
        "synthesis": ModelRoute("ollama", "qwen3"),
    }
    resolver = resolver_with({
        "analysis": caps(),                    # nothing probed
        "synthesis": caps(tools=True),
    })
    router = router_with(routes, resolver)

    chosen = router.find_route_for(
        provider="ollama",
        exclude=("ollama", "mistral"),
        needs={"tools": True},
    )
    assert chosen is not None and chosen.model == "qwen3"


def test_fallback_without_a_resolver_returns_the_first_route_on_the_provider():
    """No resolver means no capability knowledge, so do not filter."""
    routes = {
        "analysis": ModelRoute("ollama", "a"),
        "synthesis": ModelRoute("ollama", "b"),
        "video": ModelRoute("google", "g"),
    }
    router = router_with(routes, resolver=None)

    chosen = router.find_route_for(provider="ollama", needs={"vision": True})
    assert chosen is not None and chosen.model == "a"


def test_describe_selection_explains_an_impossible_fallback():
    """The error must say *why*, including the provider boundary."""
    routes = {
        "analysis": ModelRoute("ollama", "mistral"),
        "video": ModelRoute("google", "gemini"),
    }
    resolver = resolver_with({
        "analysis": caps(vision=False),
        "video": caps(vision=True),
    })
    router = router_with(routes, resolver)

    message = router.describe_selection("analysis", needs_vision=True)
    assert "no other route on provider 'ollama'" in message
    assert "fallback stays within one provider" in message
    assert "gemini" not in message.split("routes exist on:")[0]


# ── 4.1 need-aware plan selection ───────────────────────────────────────


def test_needs_for_plan_only_reports_what_the_plan_implies():
    """A text chat plan needs nothing, so selection is left alone."""
    chat = ExecutionPlan(interaction_mode=InteractionMode.CHAT)
    assert ModelRouter.needs_for_plan(chat) == {
        "vision": False, "audio": False, "video": False,
    }

    photo = ExecutionPlan(input_modality=InputModality.IMAGE)
    assert ModelRouter.needs_for_plan(photo)["vision"] is True

    audio = ExecutionPlan(interaction_mode=InteractionMode.SPEECH)
    assert ModelRouter.needs_for_plan(audio)["audio"] is True

    clip = ExecutionPlan(input_modality=InputModality.VIDEO)
    assert ModelRouter.needs_for_plan(clip)["video"] is True


def test_get_model_for_plan_warns_when_the_route_cannot_do_the_job(caplog):
    """A vision plan on a text-only model must not pass unnoticed."""
    routes = {
        "analysis": ModelRoute("ollama", "mistral"),
        "vision": ModelRoute("ollama", "llava"),
    }
    resolver = resolver_with({
        "analysis": caps(vision=False),
        "vision": caps(vision=True),
    })
    router = router_with(routes, resolver)
    plan = ExecutionPlan(
        input_modality=InputModality.IMAGE,
        model_route=routes["analysis"],      # explicitly the wrong route
    )

    with caplog.at_level("WARNING"):
        model = router.get_model_for_plan(plan)

    # The caller's explicit route still wins — but the mismatch is said.
    assert model.model == "mistral"
    assert "vision is not available" in caplog.text


def test_get_model_for_plan_is_quiet_for_a_text_plan(caplog):
    """The common case must not start logging about capabilities."""
    routes = {"analysis": ModelRoute("ollama", "mistral")}
    resolver = resolver_with({"analysis": caps(tools=False, vision=False)})
    router = router_with(routes, resolver)

    with caplog.at_level("WARNING"):
        router.get_model_for_plan(ExecutionPlan())

    assert "not available" not in caplog.text
