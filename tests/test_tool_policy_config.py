"""Tests for model-route tool policy.

These guard two related failure modes:

1. **Unrecognised tool names are silently ignored.**  ``resolve_agent_tools``
   logs and skips an unknown name, so a deny-list containing a typo looks
   like it is doing something when it excludes nothing.  The real
   ``file_write`` vs ``write_file`` typo in ``models.analysis`` survived
   unnoticed for exactly this reason.  :class:`TestToolNamesAreRegistered`
   is the durable fix — it would have caught it on the day it was written.

2. **Routes with no stated policy.**  An absent ``allowed`` key means "every
   tool minus the deny-list", so adding a route and forgetting its policy
   yields a wide-open route.  :class:`TestEveryRouteHasExplicitPolicy`
   makes that a test failure instead of a silent default.

Also pins the four ``allowed`` semantics, since they are easy to regress:
absent = all, ``[]`` = none, ``["*"]`` = all (including future tools), and
a named list = exactly those.  Note that ``allowed: []`` once meant "all"
because of a truthiness bug in the config parser.
"""

import json
import os
from pathlib import Path

import pytest
import yaml

from src.config import AppConfig, SkillDocsConfig
from src.llm.agent_tools import list_available_tools, resolve_agent_tools
from src.llm.modality import ModelRoute

REPO_ROOT = Path(__file__).resolve().parents[1]
# Active config for this run: ``CORA_CONFIG`` (set by conftest to
# config/test.yaml) when present, else the live app.yaml.
APP_YAML = Path(os.environ.get("CORA_CONFIG") or (REPO_ROOT / "config" / "app.yaml"))
APP_YAML_SAMPLE = REPO_ROOT / "config" / "app.yaml.sample"
PLUGINS_JSON = REPO_ROOT / "config" / "ingestion_plugins.json"
PLUGINS_JSON_SAMPLE = REPO_ROOT / "config" / "ingestion_plugins.json.sample"

# "*" is a wildcard, not a real registered tool.
_WILDCARD = "*"


def _route(**kwargs) -> ModelRoute:
    """Build a ModelRoute with harmless defaults."""
    base = {"provider": "ollama", "model": "test-model"}
    base.update(kwargs)
    return ModelRoute(**base)


class TestAllowedSemantics:
    """The four states of ``allowed`` and what each one resolves to."""

    def test_absent_allowed_means_every_tool(self):
        route = _route(tools_allowed=None)
        assert route.effective_tools() is None

    def test_empty_allowed_means_no_tools(self):
        """Regression: ``allowed: []`` used to collapse to None via a
        truthiness check, granting every tool instead of none."""
        route = _route(tools_allowed=())
        assert route.effective_tools() == ()
        schemas, _ = resolve_agent_tools(
            list_available_tools(), caps_tools=True, caps_allowed=()
        )
        assert schemas == []

    def test_wildcard_means_every_tool(self):
        route = _route(tools_allowed=(_WILDCARD,))
        assert route.effective_tools() is None

    def test_named_allowed_means_exactly_those(self):
        route = _route(tools_allowed=("calculate", "convert_units"))
        assert route.effective_tools() == ("calculate", "convert_units")

    def test_wildcard_does_not_defeat_disallowed(self):
        """``disallowed wins`` must hold for the wildcard too — it collapses
        onto the deny-only path, so a denied tool stays denied."""
        route = _route(
            tools_allowed=(_WILDCARD,),
            tools_disallowed=("write_file", "clipboard"),
        )
        assert route.effective_tools() is None
        schemas, _ = resolve_agent_tools(
            list_available_tools(),
            caps_tools=True,
            caps_allowed=route.effective_tools(),
            caps_disallowed=("write_file", "clipboard"),
        )
        names = {s["function"]["name"] for s in schemas}
        assert "write_file" not in names
        assert "clipboard" not in names
        assert "calculate" in names  # something survived, so the set is real

    def test_name_in_both_lists_is_excluded(self):
        route = _route(
            tools_allowed=("calculate", "write_file"),
            tools_disallowed=("write_file",),
        )
        assert route.effective_tools() == ("calculate",)

    def test_wildcard_honoured_by_resolver_directly(self):
        """``resolve_agent_tools`` also normalises ``*`` for callers that
        build ModelCapabilities without going through effective_tools()."""
        schemas, _ = resolve_agent_tools(
            list_available_tools(),
            caps_tools=True,
            caps_allowed=(_WILDCARD,),
            caps_disallowed=(),
        )
        assert len(schemas) == len(list_available_tools())


class TestAllowedParsingFromYaml:
    """The config parser must not collapse ``allowed: []`` into ``None``."""

    @staticmethod
    def _parse(tmp_path, tools_yaml: str) -> ModelRoute:
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "models:\n"
            "  analysis:\n"
            '    provider: "ollama"\n'
            '    model: "m"\n'
            '    tier: "fast"\n'
            f"{tools_yaml}",
            encoding="utf-8",
        )
        return AppConfig.from_file(str(config_file)).model_routes["analysis"]

    def test_empty_list_parses_as_empty_tuple(self, tmp_path):
        route = self._parse(
            tmp_path,
            "    tools:\n      enabled: true\n      allowed: []\n",
        )
        assert route.tools_allowed == ()
        assert route.effective_tools() == ()

    def test_wildcard_is_preserved_in_config(self, tmp_path):
        """``*`` is kept verbatim here so startup logs can distinguish an
        explicit wildcard from an unstated allow-list; it is expanded later
        by effective_tools()."""
        route = self._parse(
            tmp_path,
            '    tools:\n      enabled: true\n      allowed: ["*"]\n',
        )
        assert route.tools_allowed == (_WILDCARD,)
        assert route.effective_tools() is None

    def test_absent_key_parses_as_none(self, tmp_path):
        route = self._parse(tmp_path, "    tools:\n      enabled: true\n")
        assert route.tools_allowed is None

    def test_legacy_scalar_form_still_works(self, tmp_path):
        """``tools: true`` sets only tools_enabled and means no allow-list."""
        route = self._parse(tmp_path, "    tools: true\n")
        assert route.tools_enabled is True
        assert route.tools_allowed is None


class TestToolNamesAreRegistered:
    """Every tool name in every config must be a real registered tool.

    This is the durable fix for the ``file_write`` typo class of bug.
    """

    @staticmethod
    def _known() -> set:
        return set(list_available_tools())

    @staticmethod
    def _model_tool_names(config_path: Path) -> dict:
        """Map route name -> (allowed, disallowed) from raw YAML."""
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        out = {}
        for name, spec in (raw.get("models") or {}).items():
            tools = (spec or {}).get("tools")
            if not isinstance(tools, dict):
                continue
            out[name] = (
                list(tools.get("allowed") or []),
                list(tools.get("disallowed") or []),
            )
        return out

    @pytest.mark.parametrize(
        "config_path",
        [APP_YAML, APP_YAML_SAMPLE],
        ids=["app.yaml", "app.yaml.sample"],
    )
    def test_model_route_tool_names_exist(self, config_path):
        known = self._known()
        offenders = []
        for route, (allowed, disallowed) in self._model_tool_names(config_path).items():
            for name in list(allowed) + list(disallowed):
                if name != _WILDCARD and name not in known:
                    offenders.append(f"{config_path.name}:{route}: {name!r}")
        assert not offenders, "Unknown tool name(s) in model routes: " + "; ".join(
            offenders
        )

    @pytest.mark.parametrize(
        "config_path",
        [PLUGINS_JSON, PLUGINS_JSON_SAMPLE],
        ids=["ingestion_plugins.json", "ingestion_plugins.json.sample"],
    )
    def test_plugin_tool_names_exist(self, config_path):
        if not config_path.exists():
            pytest.skip(f"{config_path.name} not present")
        known = self._known()
        raw = json.loads(config_path.read_text(encoding="utf-8")) or {}
        offenders = []
        for plugin, spec in raw.items():
            if not isinstance(spec, dict):
                continue
            tools = spec.get("tools")
            if not isinstance(tools, dict):
                continue
            for name in list(tools.get("allowed") or []) + list(
                tools.get("disallowed") or []
            ):
                if name != _WILDCARD and name not in known:
                    offenders.append(f"{config_path.name}:{plugin}: {name!r}")
        assert not offenders, "Unknown tool name(s) in plugin config: " + "; ".join(
            offenders
        )

    def test_file_write_is_not_mistaken_for_write_file(self):
        """Named explicitly because this exact typo shipped: ``file_write``
        is not a tool, so the real tool is ``write_file``."""
        known = self._known()
        assert "write_file" in known
        assert "file_write" not in known


class TestEveryRouteHasExplicitPolicy:
    """A new route must state a policy instead of defaulting to wide open."""

    @pytest.mark.parametrize(
        "config_path",
        [APP_YAML, APP_YAML_SAMPLE],
        ids=["app.yaml", "app.yaml.sample"],
    )
    def test_each_route_declares_allowed_or_disallowed(self, config_path):
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        routes = raw.get("models") or {}
        assert routes, f"{config_path.name} has no models block"

        missing = []
        for name, spec in routes.items():
            tools = (spec or {}).get("tools")
            if not isinstance(tools, dict):
                missing.append(f"{name} (no tools: mapping)")
                continue
            has_allowed = "allowed" in tools
            has_disallowed = bool(tools.get("disallowed"))
            if not has_allowed and not has_disallowed:
                missing.append(name)
        assert not missing, (
            f"{config_path.name}: route(s) with no explicit tool policy: "
            + ", ".join(missing)
        )

    def test_no_dead_legacy_route_blocks_remain(self):
        """``intent_detection``, ``summarization`` and ``ocr`` are only ever
        read as *fallbacks* when the primary name is absent, so with
        ``analysis``/``synthesis``/``vision`` all defined they were parsed
        never and enforced nothing."""
        raw = yaml.safe_load(APP_YAML.read_text(encoding="utf-8")) or {}
        routes = raw.get("models") or {}
        for dead in ("intent_detection", "summarization", "ocr", "entity_extraction"):
            assert dead not in routes, (
                f"{dead!r} is dead config: it is only consulted when the "
                f"primary route is missing, so it enforces nothing."
            )


class TestAppYamlRoutePolicies:
    """Spot-check the intended policy of the routes this project ships."""

    @pytest.fixture(scope="class")
    @classmethod
    def config(cls) -> AppConfig:
        return AppConfig.from_file(str(APP_YAML))

    def test_analysis_has_no_tools(self, config):
        """Analysis (the FAST-tier classification/extraction route) must NOT
        offer the agent toolset.

        Every live caller of this route is a structured-extraction task:
        the intent classifier calls plain ``llm.generate()``, and the
        orchestrator/memory-sync helpers pass ``requested_tools=[]`` so that
        two-phase skill routing is provably inert on that path.  A wildcard
        here would place the whole toolset -- including ``run_command`` --
        on the component that first sees raw user input, which is the one
        most exposed to prompt injection from ingested documents.

        Vision is deliberately still enabled: analysis may receive image
        input, and that is handled by modality rather than by the toolset.

        Changed 2026-10-01, from ``allowed: ["*"]`` minus the file tools.
        See notes/llm_model_refactor.md Part 9.
        """
        route = config.model_routes["analysis"]
        assert route.tools_enabled is False
        assert route.tools_allowed == ()
        assert route.vision is True

    def test_synthesis_stays_tight(self, config):
        """Synthesis formats user-facing answers from retrieved evidence and
        has no business writing files or running commands.

        Synthesis is no longer the only tools-enabled route — ``reasoning``
        and ``reasoning_strong`` are (see
        test_reasoning_profiles_are_tool_capable) — but it remains the route
        that writes the user's answer, so it is still the one that must stay
        narrow.  ``reasoning`` is where a plugin does multi-step work; that
        separation is the point of the profiles.

        Asserted as a property (no mutating tools) rather than as a frozen
        list, so adding a capability is a deliberate edit here instead of a
        test failure.  The two structural tools are pinned separately
        because losing them silently reintroduces the "computed 17x6 from
        memory" class of bug.
        """
        route = config.model_routes["synthesis"]
        allowed = set(route.tools_allowed)
        # The two structural tools are pinned by name: losing either
        # silently reintroduces the "computed 17x6 from memory" bug.
        assert {"calculate", "convert_units"} <= allowed
        # load_skill is how a SKILL.md document is ever requested at all
        # (progressive disclosure), so synthesis must be able to call it.
        assert "load_skill" in allowed
        # run_python is a subprocess that runs with the user's permissions —
        # safe_eval calls itself "defence in depth, not a full sandbox".  It
        # stays OFF the user-facing answer route unless deliberately granted;
        # `analysis` (allowed: ["*"]) covers real snippet execution needs.
        assert "run_python" not in allowed, (
            "synthesis gained run_python — subprocess execution on the "
            "user-facing answer path needs a deliberate decision"
        )
        # Nothing that writes, deletes, or reaches outside the process.
        forbidden = {
            "write_file", "delete_file", "run_command", "clipboard",
            "search_web", "send_email", "search_kb",
        }
        assert not (allowed & forbidden), (
            f"synthesis gained mutating tools: {sorted(allowed & forbidden)}"
        )

    @pytest.mark.parametrize(
        "route_name", ["vision", "vision_ingest", "speech", "video"]
    )
    def test_non_tool_routes_have_tools_disabled(self, config, route_name):
        route = config.model_routes[route_name]
        assert route.tools_enabled is False
        # Not merely disabled — the allow-list must resolve to "nothing", so a
        # wildcard elsewhere cannot re-admit tools to a route that is off.
        assert route.effective_tools() == ()

    @pytest.mark.parametrize("route_name", ["reasoning", "reasoning_strong"])
    def test_reasoning_profiles_are_tool_capable(self, config, route_name):
        """A profile whose whole contract is tool work must actually have tools.

        A reasoning profile with ``tools.enabled: false`` would be a
        contradiction the router cannot report: the call would resolve to a
        model, pass the capability check (tools not requested, so nothing to
        prove), and then silently do nothing when the model reached for a
        tool.  Pin it here so the config and the contract cannot drift apart.
        """
        route = config.model_routes[route_name]
        assert route.tools_enabled is True, (
            f"{route_name} exists for multi-step tool work; tools off makes "
            "the profile a slower copy of synthesis"
        )
        allowed = set(route.tools_allowed)
        # A reasoning profile that cannot compute is not a reasoning profile.
        assert {"calculate", "convert_units", "load_skill"} <= allowed
        # Read-only retrieval is the point: a plugin compares documents,
        # inspects files the search surfaced, runs a calculation.
        assert {"read_file", "list_directory", "query_rag"} <= allowed
        # Mutating tools stay off without a deliberate decision.  A profile
        # that deletes files mid-reasoning is a far worse failure than one
        # that cannot.
        forbidden = {
            "write_file", "delete_file", "delete_directory",
            "run_command", "clipboard", "screenshot",
        }
        assert not (allowed & forbidden), (
            f"{route_name} gained mutating tools: {sorted(allowed & forbidden)}"
        )

    def test_reasoning_profiles_may_exceed_synthesis_in_strength(self, config):
        """`reasoning_strong` is allowed to be a more capable model.

        The profile names a ROLE, not a rank.  An operator may put
        ``synthesis`` on a small local model and ``reasoning_strong`` on a
        frontier cloud one; that is the point of separating them, and a test
        asserting "strong <= synthesis" would forbid the configuration the
        profiles exist to enable.  What is required is only that the two are
        DISTINCT profiles, so the expensive model is opt-in per call site.
        """
        strong = config.model_routes["reasoning_strong"]
        mid = config.model_routes["reasoning"]
        assert (strong.provider, strong.model) != (mid.provider, mid.model), (
            "reasoning_strong and reasoning point at the same model, so the "
            "strong profile is decorative"
        )
        # The two must not share a model with synthesis either, or the
        # reverse-lookup in _route_name_for/_caps_for (which matches on
        # (provider, model) and returns the FIRST name) would read the
        # substituted model's capabilities under the wrong profile.
        for other in ("analysis", "synthesis", "vision", "vision_ingest"):
            assert (strong.provider, strong.model) != (
                config.model_routes[other].provider,
                config.model_routes[other].model,
            ), f"reasoning_strong shares a model with {other}"

    def test_the_two_vision_profiles_are_distinct_models(self, config):
        """Chat vision and ingest vision must not collapse onto one model.

        They run the same code and differ only in profile.  Pointing both at
        one model makes the split invisible and the "why is background ingest
        using my slow chat model" question unanswerable — which is the
        question the split exists to answer.
        """
        chat = config.model_routes["vision"]
        ingest = config.model_routes["vision_ingest"]
        assert (chat.provider, chat.model) != (ingest.provider, ingest.model)
        # Both must be declared as vision routes, or a describe call would
        # fail the capability check.
        assert chat.vision is True
        assert ingest.vision is True


class TestSkillDocsRoutingExclusions:
    """`skill_docs.exclude_from_routing` is parsed and names real skills.

    Same silent-failure shape as tool names: an exclusion that matches
    nothing is inert, so the list would look effective while routing the
    very skills it claims to suppress.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def config(cls) -> AppConfig:
        return AppConfig.from_file(str(APP_YAML))

    def test_exclusions_parse_from_app_yaml(self, config):
        excluded = config.skill_docs.exclude_from_routing
        assert isinstance(excluded, tuple)
        assert set(excluded) == {"calculator", "currency", "weather"}

    def test_format_response_stays_routable(self, config):
        """It is the one built-in that is genuinely prose, not a tool restatement."""
        assert "format-response" not in config.skill_docs.exclude_from_routing

    def test_every_excluded_name_matches_a_real_skill(self, config):
        from src.skills.library import SkillLibrary

        library = SkillLibrary.discover(
            list(config.skill_docs.roots),
            exclude_from_routing=config.skill_docs.exclude_from_routing,
        )
        known = set(library.names)
        unknown = set(config.skill_docs.exclude_from_routing) - known
        assert not unknown, (
            f"exclude_from_routing names no known skill: {sorted(unknown)} "
            f"(known: {sorted(known)})"
        )

    def test_exclusion_leaves_a_non_empty_menu(self, config):
        """All-excluded would skip the probe entirely — a silent opt-out."""
        from src.skills.library import SkillLibrary

        library = SkillLibrary.discover(
            list(config.skill_docs.roots),
            exclude_from_routing=config.skill_docs.exclude_from_routing,
        )
        assert library.routable_names, (
            "every skill is excluded from routing, so user-authored skills "
            "could never be reached"
        )

    def test_defaults_to_empty_when_key_absent(self, tmp_path):
        cfg = SkillDocsConfig()
        assert cfg.exclude_from_routing == ()
        # A bare string must not iterate character-by-character.
        cfg = SkillDocsConfig(exclude_from_routing="calculator")
        assert cfg.exclude_from_routing == ("calculator",)
