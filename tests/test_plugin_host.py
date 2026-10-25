"""Plugin host: per-plugin config files, enable gates, factory registration.

Covers the soft-coding path extracted from main.py:
- dedicated ``config/<name>.yaml|.json`` preferred over legacy multi-plugin files
- ``is_enabled`` false → never registered
- factory return None → not registered
- model_router injected on SkillPlugins that accept it
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.plugins.host import (
    PluginConfig,
    PluginDeps,
    PluginHost,
    load_dedicated_settings,
    resolve_plugin_config,
)
from src.plugins.skills.base import SkillPlugin
from src.plugins.orchestrators.base import (
    OrchestratorPlugin,
    OrchestratorStatus,
)
from src.core.contracts import SkillSchema


class _Registry:
    def __init__(self):
        from src.plugins.skills.registry import SkillRegistry
        from src.plugins.orchestrators.registry import OrchestratorRegistry

        self.skill_registry = SkillRegistry()
        self.orchestrator_registry = OrchestratorRegistry()
        self.registered_skills: list[str] = []

    def register_skill(self, name: str, skill) -> None:
        self.registered_skills.append(name)
        if isinstance(skill, SkillPlugin):
            self.skill_registry.register(skill)


class _App:
    def __init__(self, tmp_path: Path):
        self.data_root = tmp_path / "data"
        self.data_root.mkdir()
        self.locale = type("L", (), {"province": "ON", "country": "CA"})()
        self.chat_email = None
        self.web_search = None
        self.road_trip_planner = None
        self.flight_planner = None


class _Skill(SkillPlugin):
    def __init__(self, label: str = "x"):
        self._label = label
        self._router = None

    @property
    def name(self):
        return self._label

    @property
    def description(self):
        return "test skill"

    def get_tool_schema(self):
        return SkillSchema(name=self.name, description=self.description)

    def execute(self, **kwargs):
        return {"ok": True}

    def set_model_router(self, router):
        self._router = router


class _Orch(OrchestratorPlugin):
    def __init__(self, label: str = "o"):
        self._label = label

    @property
    def name(self):
        return self._label

    @property
    def description(self):
        return "test orch"

    @property
    def phase(self):
        return "idle"

    @property
    def status(self):
        return OrchestratorStatus.ACTIVE

    def get_context(self):
        return None

    def handle_message(self, message, history, *, llm_call, rag_search,
                       skill_registry, now_iso):
        from src.plugins.orchestrators.base import OrchestratorResponse

        return OrchestratorResponse(message="ok")


@pytest.fixture
def config_dir(tmp_path):
    d = tmp_path / "config"
    d.mkdir()
    return d


@pytest.fixture
def deps(tmp_path, config_dir):
    app = _App(tmp_path)
    return PluginDeps(
        app=app,
        registry=_Registry(),
        config_dir=config_dir,
        model_router=object(),
    )


class TestDedicatedConfigFiles:
    def test_yaml_preferred(self, config_dir):
        (config_dir / "my_plugin.yaml").write_text(
            "enabled: false\nfoo: 1\n", encoding="utf-8"
        )
        (config_dir / "my_plugin.json").write_text(
            '{"enabled": true}', encoding="utf-8"
        )
        cfg = resolve_plugin_config("my_plugin", config_dir)
        assert cfg.source == "file"
        assert cfg.is_enabled is False
        assert cfg.get("foo") == 1

    def test_json_fallback(self, config_dir):
        (config_dir / "my_plugin.json").write_text(
            '{"enabled": false}', encoding="utf-8"
        )
        cfg = resolve_plugin_config("my_plugin", config_dir)
        assert cfg.source == "file"
        assert cfg.is_enabled is False

    def test_legacy_orchestrator_block(self, config_dir):
        (config_dir / "orchestrator_plugins.json").write_text(
            '{"vacation_planner": {"enabled": false}}', encoding="utf-8"
        )
        cfg = resolve_plugin_config(
            "vacation_planner", config_dir, family="orchestrator"
        )
        assert cfg.source == "legacy"
        assert cfg.is_enabled is False

    def test_legacy_capabilities_block(self, config_dir):
        (config_dir / "capabilities_plugins.yaml").write_text(
            "capabilities_plugins:\n  road_trip_planner:\n    enabled: false\n",
            encoding="utf-8",
        )
        cfg = resolve_plugin_config(
            "road_trip_planner", config_dir, family="capability"
        )
        assert cfg.source == "legacy"
        assert cfg.is_enabled is False

    def test_default_when_nothing_on_disk(self, config_dir):
        cfg = resolve_plugin_config("missing", config_dir)
        assert cfg.source == "default"
        assert cfg.is_enabled is True
        assert cfg.as_dict() == {}

    def test_malformed_dedicated_file_falls_through(self, config_dir):
        # Broken YAML → load_dedicated_settings returns None → default
        (config_dir / "bad.yaml").write_text(":::not yaml", encoding="utf-8")
        cfg = resolve_plugin_config("bad", config_dir)
        assert cfg.source in ("default", "legacy")

    def test_load_dedicated_settings_none_when_absent(self, config_dir):
        assert load_dedicated_settings("nope", config_dir) is None


class TestPluginHost:
    def test_registers_when_enabled(self, deps, config_dir):
        (config_dir / "demo.yaml").write_text("enabled: true\n", encoding="utf-8")
        host = PluginHost(deps)
        plugin = host.register_capability("demo", lambda d, c: _Skill("demo"))
        assert plugin is not None
        assert "demo" in deps.registry.registered_skills
        assert host.capabilities["demo"] is plugin
        # model_router injected
        assert plugin._router is deps.model_router

    def test_skips_when_disabled(self, deps, config_dir):
        (config_dir / "demo.yaml").write_text("enabled: false\n", encoding="utf-8")
        host = PluginHost(deps)
        assert host.register_capability("demo", lambda d, c: _Skill("demo")) is None
        assert "demo" not in host.capabilities
        assert "demo" not in deps.registry.registered_skills

    def test_factory_none_is_not_registered(self, deps):
        host = PluginHost(deps)
        assert host.register_capability("demo", lambda d, c: None) is None
        assert host.capabilities == {}

    def test_factory_exception_does_not_raise(self, deps):
        def boom(d, c):
            raise RuntimeError("nope")

        host = PluginHost(deps)
        assert host.register_capability("demo", boom) is None

    def test_orchestrator_registration(self, deps, config_dir):
        (config_dir / "vac.yaml").write_text(
            "enabled: true\n", encoding="utf-8"
        )
        host = PluginHost(deps)
        orch = host.register_orchestrator("vac", lambda d, c: _Orch("vac"))
        assert orch is not None
        assert deps.registry.orchestrator_registry.has("vac")
        assert host.orchestrators["vac"] is orch

    def test_orchestrator_disabled_by_legacy_file(self, deps, config_dir):
        (config_dir / "orchestrator_plugins.json").write_text(
            '{"vac": {"enabled": false}}', encoding="utf-8"
        )
        host = PluginHost(deps)
        assert host.register_orchestrator("vac", lambda d, c: _Orch("vac")) is None

    def test_shipped_orchestrator_config_still_enables_vacation(self, deps):
        """Repo orchestrator_plugins.json must keep vacation + shopping on."""
        deps.config_dir = Path(__file__).resolve().parents[1] / "config"
        cfg_v = resolve_plugin_config(
            "vacation_planner", deps.config_dir, family="orchestrator"
        )
        cfg_s = resolve_plugin_config(
            "shopping_coordinator", deps.config_dir, family="orchestrator"
        )
        assert cfg_v.is_enabled is True
        assert cfg_s.is_enabled is True

    def test_shipped_samples_parse(self):
        root = Path(__file__).resolve().parents[1] / "config"
        for name in (
            "vacation_planner",
            "shopping_coordinator",
            "road_trip_planner",
            "flight_planner",
            "web_search",
            "calendar_ops",
            "todo_ops",
            "email_ops",
        ):
            sample = root / f"{name}.yaml.sample"
            assert sample.exists(), f"missing {sample.name}"
            text = sample.read_text(encoding="utf-8")
            assert "enabled" in text


class TestFromMapping:
    def test_web_search_from_mapping(self):
        from src.config import WebSearchConfig

        cfg = WebSearchConfig.from_mapping(
            {"enabled": False, "max_results": 3, "timeout": "15"}
        )
        assert cfg.enabled is False
        assert cfg.max_results == 3
        assert cfg.timeout == 15

    def test_flight_from_mapping(self):
        from src.config import FlightPlannerConfig

        cfg = FlightPlannerConfig.from_mapping(
            {"require_llm": True, "default_passengers": 4}
        )
        assert cfg.require_llm is True
        assert cfg.default_passengers == 4

    def test_road_trip_from_mapping_meals(self):
        from src.config import RoadTripPlannerConfig

        cfg = RoadTripPlannerConfig.from_mapping(
            {
                "max_drive_hours_per_day": 6,
                "meals": {"lunch_fast_min": 10},
            }
        )
        assert cfg.max_drive_hours_per_day == 6
        assert cfg.meals.lunch_fast_min == 10

    def test_meal_chain_exclusions_default_and_replace(self):
        from src.config import RoadTripPlannerConfig

        defaults = RoadTripPlannerConfig.from_mapping({})
        custom = RoadTripPlannerConfig.from_mapping({
            "excluded_meal_chains": ["Dunkin'", "Tim Hortons"],
        })
        empty = RoadTripPlannerConfig.from_mapping({"excluded_meal_chains": []})

        assert defaults.excluded_meal_chains == [
            "Dunkin'", "Starbucks", "Clean Juice",
        ]
        assert custom.excluded_meal_chains == ["Dunkin'", "Tim Hortons"]
        assert empty.excluded_meal_chains == []

    def test_meal_chain_default_list_is_not_shared_between_configs(self):
        from src.config import RoadTripPlannerConfig

        first = RoadTripPlannerConfig()
        second = RoadTripPlannerConfig()
        first.excluded_meal_chains.append("Tim Hortons")

        assert "Tim Hortons" not in second.excluded_meal_chains
