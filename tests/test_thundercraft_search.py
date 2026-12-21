from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.plugins.skills.thundercraft import ThunderCraftSearchSkill
from src.thundercraft.client import ThunderCraftClient, ThunderCraftError


class TestThunderCraftClient:
    def test_search_builds_database_arguments_and_parses_json(self, monkeypatch):
        captured = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps({"success": True, "count": 1, "total": 1, "items": [{"path": "C:/Photos/a.jpg"}]}),
                stderr="",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        client = ThunderCraftClient(
            executable=r"D:\Tools\thundercraft.exe",
            db=r"D:\Data\photo_cache.db",
            timeout_seconds=12,
        )

        result = client.search(
            query="church taken:2020",
            taken_from="2020",
            lat=43.65,
            lon=-79.38,
            radius_km=10,
            min_width=1920,
            has_gps=True,
            sort="taken",
            descending=True,
            limit=25,
            offset=5,
        )

        assert result["count"] == 1
        command = captured["command"]
        assert command[:4] == [
            r"D:\Tools\thundercraft.exe",
            "--cli",
            "search",
            "--json",
        ]
        assert "--db" in command
        assert r"D:\Data\photo_cache.db" in command
        assert "--taken-from" in command
        assert "--lat" in command
        assert "--radius-km" in command
        assert "--has-gps" in command
        assert "--desc" in command
        assert command[-4:] == ["--limit", "25", "--offset", "5"]
        assert captured["kwargs"]["timeout"] == 12
        assert captured["kwargs"]["check"] is False

    def test_missing_executable_is_structured(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise FileNotFoundError(command[0])

        monkeypatch.setattr(subprocess, "run", fake_run)
        with pytest.raises(ThunderCraftError, match="executable was not found"):
            ThunderCraftClient(executable="missing-thundercraft").search(query="church")

    def test_requires_lat_lon_pair(self):
        with pytest.raises(ThunderCraftError, match='"lat" requires "lon"'):
            ThunderCraftClient().search(lat=43.65)

    def test_rejects_malformed_json(self, monkeypatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 0, stdout="not-json", stderr=""
            ),
        )
        with pytest.raises(ThunderCraftError, match="invalid JSON"):
            ThunderCraftClient().search(query="church")


class TestThunderCraftSkill:
    def test_interface_and_schema(self, tmp_path: Path):
        client = ThunderCraftClient(executable="thundercraft")
        skill = ThunderCraftSearchSkill(client=client)

        assert skill.name == "thundercraft_search"
        assert "ThunderCraft" in skill.description
        schema = skill.get_tool_schema()
        tool = schema.to_openai_tool()
        props = tool["function"]["parameters"]["properties"]
        assert "query" in props
        assert "taken_from" in props
        assert "lat" in props
        assert "limit" in props

        capability = skill.get_capabilities()
        assert capability.provides_context is True
        assert capability.has_side_effects is False

    def test_execute_success(self, monkeypatch):
        skill = ThunderCraftSearchSkill(
            client=ThunderCraftClient(executable="thundercraft")
        )
        monkeypatch.setattr(
            skill._client,
            "search",
            lambda **kwargs: {
                "count": 1,
                "total": 1,
                "items": [{"name": "church.jpg", "path": "C:/Photos/church.jpg"}],
            },
        )
        result = skill.execute(query="church")
        assert result["count"] == 1
        assert result["items"][0]["path"] == "C:/Photos/church.jpg"

    def test_context_is_grounded_in_result_metadata(self, monkeypatch):
        skill = ThunderCraftSearchSkill(
            client=ThunderCraftClient(executable="thundercraft")
        )
        monkeypatch.setattr(
            skill._client,
            "search",
            lambda **kwargs: {
                "success": True,
                "count": 1,
                "total": 1,
                "items": [{"name": "church.jpg", "path": "C:/Photos/church.jpg", "city": "Toronto"}],
            },
        )
        evidence = skill.get_context("church in Toronto")
        assert evidence is not None
        assert evidence[0].evidence_type.value == "skill"
        assert evidence[0].source_path == "C:/Photos/church.jpg"
        assert "Toronto" in evidence[0].content
