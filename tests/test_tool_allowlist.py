"""Tests for the route-level tool allow-list (``tools.allowed``).

Semantics under test, stated once here so the config contract is explicit:

* ``tools_enabled is False``  -> tools unavailable for the route entirely.
* ``tools_allowed is None``   -> no allow-list; only the deny-list applies.
* ``tools_allowed == ()``     -> NO tools at all (an explicit ``allowed: []``).
* ``tools_allowed == ("*",)`` -> every tool, including ones added later;
  collapses onto the deny-only path, so "disallowed wins" still applies.
* both set                   -> allow-list narrowed by the deny-list, so a
  name in BOTH is EXCLUDED ("disallowed wins").
"""

from __future__ import annotations

import pytest

from src.config import AppConfig
from src.llm.agent_tools import resolve_agent_tools
from src.llm.modality import ModelCapabilities, ModelRoute, ProcessingTier
from src.llm.model_router import ModelRouter


# Sentinel so "not passed" is distinguishable from an explicit empty list.
# Without this, `_models_block(allowed=[])` omits the `allowed:` key entirely
# and silently tests the absent case instead of the empty-list case.
_UNSET = object()


# ---------------------------------------------------------------------------
# YAML parsing
# ---------------------------------------------------------------------------

def _models_block(*, enabled=None, allowed=_UNSET, disallowed=_UNSET,
                  raw_tools=None) -> str:
    """Render the body of a `models:` mapping with one `analysis` route.

    Exactly one of `raw_tools` (legacy scalar form) or the `enabled`/`allowed`/
    `disallowed` keyword form is emitted.  ``allowed``/``disallowed`` are
    omitted when left unset, so passing an explicit ``[]`` really does emit
    ``allowed: []``.  Returns YAML already indented by two spaces, ready to be
    appended to a `models:` line.
    """
    if raw_tools is not None:
        tools = f"    tools: {raw_tools}\n"
    else:
        lines = ["    tools:\n"]
        if enabled is not None:
            lines.append(f"      enabled: {str(enabled).lower()}\n")
        if allowed is not _UNSET:
            lines.append(f"      allowed: {allowed!r}\n".replace("'", '"'))
        if disallowed is not _UNSET:
            lines.append(f"      disallowed: {disallowed!r}\n".replace("'", '"'))
        tools = "".join(lines)
    return "  analysis:\n    model: \"m\"\n" + tools

def _parse_models(tmp_path, models_yaml: str) -> dict:
    """Write a minimal app.yaml fragment and load it through AppConfig.

    `models_yaml` is the body of the `models:` mapping, so it must already be
    indented by two spaces. We deliberately avoid `textwrap.dedent` here: it
    would strip the very indentation that nests the routes under `models:`.
    """
    path = tmp_path / "app.yaml"
    path.write_text("models:\n" + models_yaml, encoding="utf-8")
    return AppConfig.from_file(str(path)).model_routes


class TestConfigParsing:
    def test_allowed_only(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(
            enabled=True, allowed=["calculate"],
        ))
        assert routes["analysis"].tools_allowed == ("calculate",)

    def test_disallowed_only(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(
            enabled=True, disallowed=["run_python"],
        ))
        assert routes["analysis"].tools_allowed is None
        assert routes["analysis"].tools_disallowed == ("run_python",)

    def test_both(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(
            enabled=True,
            allowed=["calculate", "run_python"],
            disallowed=["run_python"],
        ))
        assert routes["analysis"].tools_allowed == ("calculate", "run_python")
        assert routes["analysis"].tools_disallowed == ("run_python",)

    def test_absent_allowed_is_none(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(enabled=True))
        assert routes["analysis"].tools_allowed is None

    def test_empty_allowed_list_means_no_tools(self, tmp_path):
        """`allowed: []` means NO tools at all, not "no allow-list".

        Regression: this used to parse as None (= every tool minus the
        deny-list) because the parser used a truthiness check.  An explicit
        empty list is now preserved as an empty tuple, which
        effective_tools()/resolve_agent_tools() read as "allow nothing".
        """
        routes = _parse_models(tmp_path, _models_block(allowed=[]))
        assert routes["analysis"].tools_allowed == ()
        assert routes["analysis"].effective_tools() == ()

    def test_enabled_false_still_parses_allowed(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(
            enabled=False, allowed=["calculate"],
        ))
        assert routes["analysis"].tools_enabled is False
        assert routes["analysis"].tools_allowed == ("calculate",)

    def test_legacy_boolean_form_still_works(self, tmp_path):
        routes = _parse_models(tmp_path, _models_block(raw_tools="true"))
        assert routes["analysis"].tools_enabled is True
        assert routes["analysis"].tools_allowed is None

    def test_bare_models_key_does_not_crash(self, tmp_path):
        """`models:` with no body is valid YAML and must not blow up loading."""
        path = tmp_path / "app.yaml"
        path.write_text("models:\n", encoding="utf-8")
        AppConfig.from_file(str(path))  # must not raise


# ---------------------------------------------------------------------------
# effective_tools() — the allowed/disallowed interaction
# ---------------------------------------------------------------------------

class TestEffectiveTools:
    def test_no_lists(self):
        route = ModelRoute("ollama", "m")
        assert route.effective_tools() is None

    def test_allowed_only(self):
        route = ModelRoute("ollama", "m", tools_allowed=("calculate", "read_file"))
        assert route.effective_tools() == ("calculate", "read_file")

    def test_disallowed_only(self):
        route = ModelRoute("ollama", "m", tools_disallowed=("run_python",))
        assert route.effective_tools() is None

    def test_both_disjoint(self):
        route = ModelRoute(
            "ollama", "m",
            tools_allowed=("calculate", "read_file"),
            tools_disallowed=("write_file",),
        )
        assert route.effective_tools() == ("calculate", "read_file")

    def test_overlap_is_excluded(self):
        """The key rule: disallowed wins when a name is in both lists."""
        route = ModelRoute(
            "ollama", "m",
            tools_allowed=("calculate", "run_python", "read_file"),
            tools_disallowed=("run_python",),
        )
        assert route.effective_tools() == ("calculate", "read_file")
        assert "run_python" not in route.effective_tools()

    def test_all_allowed_blocked_yields_empty(self):
        route = ModelRoute(
            "ollama", "m",
            tools_allowed=("calculate",),
            tools_disallowed=("calculate",),
        )
        assert route.effective_tools() == ()

    def test_disallowed_name_not_in_allowed_is_noop(self):
        route = ModelRoute(
            "ollama", "m",
            tools_allowed=("calculate",),
            tools_disallowed=("screenshot",),
        )
        assert route.effective_tools() == ("calculate",)

    def test_preserves_allowed_order(self):
        route = ModelRoute(
            "ollama", "m",
            tools_allowed=("zeta", "alpha", "mid"),
            tools_disallowed=("mid",),
        )
        assert route.effective_tools() == ("zeta", "alpha")

    def test_empty_allowed_tuple_yields_empty(self):
        route = ModelRoute("ollama", "m", tools_allowed=())
        assert route.effective_tools() == ()


# ---------------------------------------------------------------------------
# resolve_agent_tools enforcement
# ---------------------------------------------------------------------------

class TestResolutionEnforcement:
    def test_allow_list_drops_others(self):
        schemas, handlers = resolve_agent_tools(
            ["calculate", "read_file", "run_python"],
            caps_allowed=("calculate",),
        )
        assert {s["function"]["name"] for s in schemas} == {"calculate"}
        assert set(handlers) == {"calculate"}

    def test_allow_and_deny_together(self):
        schemas, _ = resolve_agent_tools(
            ["calculate", "run_python", "read_file"],
            caps_allowed=("calculate", "run_python"),
            caps_disallowed=("run_python",),
        )
        assert {s["function"]["name"] for s in schemas} == {"calculate"}

    def test_no_allow_list_allows_everything(self):
        schemas, _ = resolve_agent_tools(
            ["calculate", "read_file"], caps_allowed=None,
        )
        assert {s["function"]["name"] for s in schemas} == {"calculate", "read_file"}

    def test_empty_allow_list_allows_nothing(self):
        schemas, handlers = resolve_agent_tools(["calculate"], caps_allowed=())
        assert schemas == []
        assert handlers == {}

    def test_allow_list_of_unknown_tool(self):
        """A typo in config yields nothing, rather than silently passing."""
        schemas, _ = resolve_agent_tools(["calculate"], caps_allowed=("claculate",))
        assert schemas == []

    def test_caps_tools_false_overrides_allow_list(self):
        schemas, _ = resolve_agent_tools(
            ["calculate"], caps_tools=False, caps_allowed=("calculate",),
        )
        assert schemas == []

    def test_order_preserved_from_request(self):
        schemas, _ = resolve_agent_tools(
            ["run_python", "calculate"], caps_allowed=("calculate", "run_python"),
        )
        assert [s["function"]["name"] for s in schemas] == ["run_python", "calculate"]


# ---------------------------------------------------------------------------
# End-to-end through llm_call
# ---------------------------------------------------------------------------

class _FakeModel:
    def __init__(self):
        self.seen_tools = None

    def generate(self, prompt, system=None):
        return "plain"

    def generate_with_tools(self, prompt, *, system=None, history=None, tools=None,
                            handlers=None, temperature=0.2, text_tool_calls=False,
                            stop_after_tool_call=False, time_awareness=True):
        self.seen_tools = [t["function"]["name"] for t in (tools or [])]
        return "with tools", []


class _StubResolver:
    """Minimal CapabilityResolver stand-in.

    In production the allow-list reaches `llm_call` through the resolver,
    which merges `ModelRoute.effective_tools()` into `ModelCapabilities`.
    Stubbing that here keeps the E2E test on the real production path
    instead of the `capability_resolver=None` shortcut, which bypasses
    route configuration entirely.
    """

    def __init__(self, route: ModelRoute):
        self._route = route

    def get(self, route_name):
        return ModelCapabilities(
            provider=self._route.provider,
            model=self._route.model,
            vision=False,
            tools=self._route.tools_enabled,
            tools_allowed=self._route.effective_tools(),
            tools_disallowed=self._route.tools_disallowed,
        )

    def get_routing_flags(self, route_name):
        return (False, False)


def _router_with(route: ModelRoute, model) -> ModelRouter:
    config = AppConfig(model_routes={"analysis": route})
    router = ModelRouter(config)
    router._configured_route = lambda name: route
    router._model = lambda r: model
    return router


class TestEndToEnd:
    def _call(self, route, model, requested):
        from src.llm.llm_call import llm_call
        from src.llm.modality import LLMPermissionRequest
        return llm_call(
            LLMPermissionRequest(
                model_category="analysis", tools=True, requested_tools=requested,
            ),
            prompt="go",
            model_router=_router_with(route, model),
            capability_resolver=_StubResolver(route),
        )

    def test_allowed_narrows_to_one_tool(self):
        model = _FakeModel()
        self._call(
            ModelRoute("ollama", "m", tools_enabled=True, tools_allowed=("calculate",)),
            model, ["calculate", "read_file"],
        )
        assert model.seen_tools == ["calculate"]

    def test_disallowed_blocks_even_if_allowed(self):
        model = _FakeModel()
        self._call(
            ModelRoute(
                "ollama", "m", tools_enabled=True,
                tools_allowed=("calculate", "run_python"),
                tools_disallowed=("run_python",),
            ),
            model, ["calculate", "run_python"],
        )
        assert model.seen_tools == ["calculate"]

    def test_no_allow_list_passes_everything_through(self):
        model = _FakeModel()
        self._call(
            ModelRoute("ollama", "m", tools_enabled=True,
                       tools_disallowed=("run_python",)),
            model, ["calculate", "run_python", "read_file"],
        )
        assert model.seen_tools == ["calculate", "read_file"]

    def test_allow_list_excludes_everything_yields_plain_generate(self):
        model = _FakeModel()
        resp, _ = self._call(
            ModelRoute("ollama", "m", tools_enabled=True, tools_allowed=("nope",)),
            model, ["calculate"],
        )
        assert resp == "plain"
        assert model.seen_tools is None

    def test_tools_disabled_yields_plain_generate(self):
        """`tools_enabled is False` wins even with an allow-list present."""
        model = _FakeModel()
        resp, _ = self._call(
            ModelRoute("ollama", "m", tools_enabled=False,
                       tools_allowed=("calculate",)),
            model, ["calculate"],
        )
        assert resp == "plain"
        assert model.seen_tools is None
