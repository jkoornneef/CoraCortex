"""Tests for health/status reporting."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from src.health import (
    HealthReport,
    HealthState,
    SubsystemStatus,
    check_all,
    check_chroma,
    check_data_directory,
    check_llm_providers,
    check_scheduler,
    check_sqlite,
)


class TestSubsystemStatus:
    def test_to_dict_ok(self):
        s = SubsystemStatus(name="test", state=HealthState.OK, details={"a": 1})
        d = s.to_dict()
        assert d["state"] == "ok"
        assert d["details"] == {"a": 1}
        assert "message" not in d

    def test_to_dict_with_message(self):
        s = SubsystemStatus(name="test", state=HealthState.DOWN, message="boom")
        d = s.to_dict()
        assert d["state"] == "down"
        assert d["message"] == "boom"


class TestCheckSQLite:
    def test_ok_when_file_exists_and_valid(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            path = f.name
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.commit()
        conn.close()

        result = check_sqlite(path)
        assert result.state == HealthState.OK
        assert "size_mb" in result.details

    def test_down_when_file_missing(self):
        result = check_sqlite("/nonexistent/path/db.sqlite")
        assert result.state == HealthState.DOWN
        assert "not found" in result.message.lower()


class TestCheckChroma:
    def test_ok_with_mock_client(self):
        client = MagicMock()
        client.list_collections.return_value = ["col1", "col2"]
        result = check_chroma(client)
        assert result.state == HealthState.OK
        assert result.details["collections"] == 2

    def test_down_when_none(self):
        result = check_chroma(None)
        assert result.state == HealthState.DOWN


class TestCheckScheduler:
    def test_ok_when_running(self):
        scheduler = MagicMock()
        scheduler._running = True
        scheduler._scheduler.get_jobs.return_value = [MagicMock(), MagicMock()]
        result = check_scheduler(scheduler)
        assert result.state == HealthState.OK
        assert result.details["jobs"] == 2
        assert result.details["running"] is True

    def test_degraded_when_not_started(self):
        scheduler = MagicMock()
        scheduler._running = False
        scheduler._scheduler.get_jobs.return_value = []
        result = check_scheduler(scheduler)
        assert result.state == HealthState.DEGRADED
        assert result.details["running"] is False

    def test_down_when_none(self):
        result = check_scheduler(None)
        assert result.state == HealthState.DOWN


class TestCheckLLMProviders:
    def test_ok_with_routes(self):
        config = MagicMock()
        route_analysis = MagicMock()
        route_analysis.provider = "ollama"
        route_analysis.model = "mistral"
        route_synth = MagicMock()
        route_synth.provider = "ollama"
        route_synth.model = "neural-chat"
        config.model_routes = {
            "analysis": route_analysis,
            "synthesis": route_synth,
        }
        result = check_llm_providers(config)
        assert result.state == HealthState.OK
        assert "analysis" in result.details["routes"]
        assert "ollama/mistral" in result.details["routes"]["analysis"]

    def test_degraded_when_no_routes(self):
        config = MagicMock()
        config.model_routes = {}
        result = check_llm_providers(config)
        assert result.state == HealthState.DEGRADED


class TestCheckDataDirectory:
    def test_ok_when_dirs_exist(self):
        config = MagicMock()
        config.data_root = Path(tempfile.mkdtemp())
        config.kb_root = Path(tempfile.mkdtemp())
        config.wiki_root = Path(tempfile.mkdtemp())
        result = check_data_directory(config)
        assert result.state == HealthState.OK

    def test_degraded_when_missing(self):
        config = MagicMock()
        config.data_root = Path(tempfile.mkdtemp())
        config.kb_root = Path("/nonexistent/kb")
        config.wiki_root = Path(tempfile.mkdtemp())
        result = check_data_directory(config)
        assert result.state == HealthState.DEGRADED
        assert "Missing" in result.message


class TestCheckAll:
    def test_aggregates_subsystems(self):
        config = MagicMock()
        config.metadata_db_path = "/nonexistent/db"
        config.data_root = Path(tempfile.mkdtemp())
        config.kb_root = Path(tempfile.mkdtemp())
        config.wiki_root = Path(tempfile.mkdtemp())
        route = MagicMock()
        route.provider = "ollama"
        route.model = "llama3.1"
        config.model_routes = {"analysis": route}

        chroma = MagicMock()
        chroma.list_collections.return_value = ["col1"]

        scheduler = MagicMock()
        scheduler._running = True
        scheduler._scheduler.get_jobs.return_value = []

        report = check_all(config=config, chroma_client=chroma, scheduler=scheduler)
        assert isinstance(report, HealthReport)
        assert "sqlite" in report.subsystems
        assert "chroma" in report.subsystems
        assert "scheduler" in report.subsystems
        assert "llm" in report.subsystems
        assert "directories" in report.subsystems
        assert report.uptime_seconds >= 0

    def test_worst_state_wins(self):
        config = MagicMock()
        config.metadata_db_path = "/nonexistent/db"
        config.data_root = Path(tempfile.mkdtemp())
        config.kb_root = Path(tempfile.mkdtemp())
        config.wiki_root = Path(tempfile.mkdtemp())
        config.model_routes = {}

        report = check_all(config=config)
        # sqlite DOWN + llm DEGRADED + dirs OK → overall DOWN
        assert report.overall == HealthState.DOWN

    def test_to_dict(self):
        config = MagicMock()
        config.data_root = Path(tempfile.mkdtemp())
        config.kb_root = Path(tempfile.mkdtemp())
        config.wiki_root = Path(tempfile.mkdtemp())
        config.metadata_db_path = "/nonexistent/db"
        config.model_routes = {"analysis": MagicMock(provider="x", model="y")}

        report = check_all(config=config)
        d = report.to_dict()
        assert "status" in d
        assert "uptime_seconds" in d
        assert "subsystems" in d
        assert isinstance(d["subsystems"], dict)
