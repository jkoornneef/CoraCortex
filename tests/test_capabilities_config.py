"""
Tests for the ``config/capabilities_plugins.yaml`` split.

The SkillPlugin family (web_search, currency, weather, road_trip_planner,
flight_planner) moved out of ``app.yaml``'s ``skills:`` block on 2026-10-02
into its own file, matching the one-config-per-plugin-family layout already
used by ingestion_plugins.json and orchestrator_plugins.json.

Covers:
- the sibling-file resolution (including a ~/.coracortex-style install)
- hard-cutover behaviour: a stale ``skills:`` key is ignored, and LOUDLY
- graceful degradation on missing / malformed / wrong-shaped files
- sample/live lockstep for the new file pair
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import pytest
import yaml

from src.config import CAPABILITIES_FILENAME, AppConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CAPS = REPO_ROOT / "config" / "capabilities_plugins.yaml"
CAPS_SAMPLE = REPO_ROOT / "config" / "capabilities_plugins.yaml.sample"
APP_YAML = REPO_ROOT / "config" / "app.yaml"
APP_YAML_SAMPLE = REPO_ROOT / "config" / "app.yaml.sample"

# The five members of the SkillPlugin family.
SKILL_KEYS = (
    "web_search",
    "currency",
    "weather",
    "road_trip_planner",
    "flight_planner",
)


def _write(root: Path, app_text: str, caps_text: str | None) -> Path:
    app = root / "app.yaml"
    app.write_text(app_text, encoding="utf-8")
    if caps_text is not None:
        (root / CAPABILITIES_FILENAME).write_text(caps_text, encoding="utf-8")
    return app


class TestSiblingResolution:
    """The capabilities file is found beside WHICHEVER app.yaml loaded."""

    def test_reads_sibling_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n",
                "capabilities_plugins:\n"
                "  flight_planner:\n"
                "    default_passengers: 4\n",
            )
            cfg = AppConfig.from_file(app)
            assert cfg.flight_planner.default_passengers == 4

    def test_missing_file_degrades_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(root, "app:\n  logging_level: INFO\n", None)
            cfg = AppConfig.from_file(app)
            assert cfg.flight_planner.default_passengers == 1
            assert cfg.web_search.enabled is True

    def test_resolution_follows_explicit_app_yaml_location(self):
        """A home-dir install must not reach back into the repo.

        This is the reason the path is derived from the resolved app.yaml
        rather than hardcoded to ./config/.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n",
                "capabilities_plugins:\n"
                "  currency:\n"
                "    home_currency: JPY\n",
            )
            cfg = AppConfig.from_file(app)
            assert cfg.currency.home_currency == "JPY"


class TestHardCutover:
    """A leftover ``skills:`` block must not silently do nothing."""

    def test_stale_skills_key_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n"
                "skills:\n"
                "  flight_planner:\n"
                "    default_passengers: 9\n",
                "capabilities_plugins:\n"
                "  flight_planner:\n"
                "    default_passengers: 2\n",
            )
            cfg = AppConfig.from_file(app)
            # The new file wins; the stale key is not consulted.
            assert cfg.flight_planner.default_passengers == 2

    def test_stale_skills_key_logs_a_warning_naming_the_keys(self, caplog):
        """A config rename that fails silently is the worst outcome here:
        every SkillPlugin would revert to defaults with no explanation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n"
                "skills:\n"
                "  weather:\n"
                "    forecast_days: 3\n"
                "  currency:\n"
                "    timeout: 99\n",
                "capabilities_plugins:\n",
            )
            with caplog.at_level(logging.WARNING, logger="src.config"):
                AppConfig.from_file(app)

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any(CAPABILITIES_FILENAME in w for w in warnings)
        # Both moved keys are named so the user knows what stopped applying.
        assert any("weather" in w and "currency" in w for w in warnings)

    def test_no_warning_when_block_is_absent(self, caplog):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n",
                "capabilities_plugins:\n",
            )
            with caplog.at_level(logging.WARNING, logger="src.config"):
                AppConfig.from_file(app)

        assert not [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and CAPABILITIES_FILENAME in r.getMessage()
        ]


class TestDegradation:
    """A bad capabilities file must never stop the app booting."""

    @pytest.mark.parametrize(
        "bad",
        [
            "capabilities_plugins: [1, 2, 3]\n",   # not a mapping
            "capabilities_plugins:\n  weather: 5\n",  # member not a mapping
            ": : not yaml : :\n",                 # malformed
            "",                                    # empty file
        ],
        ids=["block-not-mapping", "member-not-mapping", "malformed", "empty"],
    )
    def test_bad_file_falls_back_to_defaults(self, bad):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(root, "app:\n  logging_level: INFO\n", bad)
            cfg = AppConfig.from_file(app)
            assert cfg.weather.forecast_days == 7
            assert cfg.flight_planner.default_passengers == 1

    def test_non_mapping_member_is_dropped_but_others_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(
                root,
                "app:\n  logging_level: INFO\n",
                "capabilities_plugins:\n"
                "  weather: 5\n"
                "  flight_planner:\n"
                "    default_passengers: 6\n",
            )
            cfg = AppConfig.from_file(app)
            # The bad member is ignored, not fatal.
            assert cfg.flight_planner.default_passengers == 6
            assert cfg.weather.forecast_days == 7

    def test_file_without_the_block_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = _write(root, "app:\n  logging_level: INFO\n", "other: 1\n")
            cfg = AppConfig.from_file(app)
            assert cfg.weather.forecast_days == 7


class TestShippedFiles:
    """The shipped pair must stay valid and in lockstep."""

    def test_both_files_parse(self):
        for path in (CAPS, CAPS_SAMPLE):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert isinstance(data, dict), path
            assert isinstance(data.get("capabilities_plugins"), dict), path

    def test_live_file_has_all_five_skills(self):
        block = yaml.safe_load(CAPS.read_text(encoding="utf-8"))[
            "capabilities_plugins"
        ]
        for key in SKILL_KEYS:
            assert key in block, f"{key} missing from capabilities_plugins.yaml"

    def test_sample_file_has_all_five_skills(self):
        block = yaml.safe_load(CAPS_SAMPLE.read_text(encoding="utf-8"))[
            "capabilities_plugins"
        ]
        for key in SKILL_KEYS:
            assert key in block, f"{key} missing from the sample"

    def test_live_and_sample_agree_on_enabled_flags(self):
        """A sample that teaches a different default is worse than none."""
        live = yaml.safe_load(CAPS.read_text(encoding="utf-8"))[
            "capabilities_plugins"
        ]
        sample = yaml.safe_load(CAPS_SAMPLE.read_text(encoding="utf-8"))[
            "capabilities_plugins"
        ]
        for key in SKILL_KEYS:
            assert live[key].get("enabled") == sample[key].get("enabled"), (
                f"{key}.enabled differs between the live file and the sample"
            )

    def test_app_yaml_no_longer_carries_a_skills_block(self):
        """The block MOVED; leaving a copy behind would double-configure."""
        for path in (APP_YAML, APP_YAML_SAMPLE):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert "skills" not in data, (
                f"{path.name} still has a top-level `skills:` key — it moved "
                f"to capabilities_plugins.yaml and is ignored there"
            )

    def test_app_yaml_still_keeps_skill_docs(self):
        """The SKILL.md discovery block is a DIFFERENT thing and must stay.

        `skill_docs:` finds user-authored Copilot/Claude-compatible SKILL.md
        prompt documents.  It has nothing to do with the code-backed
        SkillPlugin settings that moved, and conflating the two is the
        confusion this split exists to remove.
        """
        for path in (APP_YAML, APP_YAML_SAMPLE):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert "skill_docs" in data, f"{path.name} lost its skill_docs block"
