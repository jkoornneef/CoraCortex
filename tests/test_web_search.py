"""Tests for the web search skill and its integration with the response generator."""

from __future__ import annotations

import asyncio
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.plugins.skills.web_search import (
    SearchResult,
    SearchResponse,
    WebSearchSkill,
    create_engine,
    DuckDuckGoEngine,
    GoogleEngine,
    BingEngine,
    ENGINE_REGISTRY,
)


# ---------------------------------------------------------------------------
# SearchResult / SearchResponse data model
# ---------------------------------------------------------------------------

class TestSearchResult:
    def test_to_dict(self):
        r = SearchResult(title="Example", url="https://example.com", snippet="Hello", engine="duckduckgo")
        assert r.to_dict() == {
            "title": "Example",
            "url": "https://example.com",
            "snippet": "Hello",
            "engine": "duckduckgo",
        }


class TestSearchResponse:
    def test_empty_when_no_results(self):
        resp = SearchResponse(query="test")
        assert resp.empty is True

    def test_not_empty_with_results(self):
        resp = SearchResponse(
            query="test",
            results=[SearchResult("T", "https://t.com", "S", "bing")],
        )
        assert resp.empty is False

    def test_to_context_block_empty(self):
        resp = SearchResponse(query="test")
        assert resp.to_context_block() == ""

    def test_to_context_block_formats_results(self):
        resp = SearchResponse(
            query="weather Toronto",
            results=[
                SearchResult("Weather", "https://weather.com", "Sunny today", "duckduckgo"),
                SearchResult("Forecast", "https://forecast.com", "Rain tomorrow", "duckduckgo"),
            ],
            engine="duckduckgo",
        )
        block = resp.to_context_block()
        assert "weather Toronto" in block
        assert "1. Weather" in block
        assert "2. Forecast" in block
        assert "Sunny today" in block


# ---------------------------------------------------------------------------
# create_engine factory
# ---------------------------------------------------------------------------

class TestCreateEngine:
    def test_duckduckgo_no_config(self):
        engine = create_engine("duckduckgo", {})
        assert isinstance(engine, DuckDuckGoEngine)

    def test_google_requires_keys(self):
        with pytest.raises(ValueError, match="api_key"):
            create_engine("google", {"api_key": "", "cx": ""})

    def test_google_valid(self):
        engine = create_engine("google", {"api_key": "k", "cx": "c"})
        assert isinstance(engine, GoogleEngine)
        assert engine.api_key == "k"

    def test_bing_requires_key(self):
        with pytest.raises(ValueError, match="api_key"):
            create_engine("bing", {})

    def test_bing_valid(self):
        engine = create_engine("bing", {"api_key": "bk"})
        assert isinstance(engine, BingEngine)
        assert engine.api_key == "bk"

    def test_unknown_engine_raises(self):
        with pytest.raises(ValueError, match="Unknown search engine"):
            create_engine("yahoo", {})


# ---------------------------------------------------------------------------
# WebSearchSkill construction and locale
# ---------------------------------------------------------------------------

class TestWebSearchSkillInit:
    def test_default_config_creates_ddg(self):
        skill = WebSearchSkill(config={"enabled": True})
        assert skill.enabled is True
        assert isinstance(skill.engine, DuckDuckGoEngine)
        assert skill.max_results == 5

    def test_disabled_skill(self):
        skill = WebSearchSkill(config={"enabled": False})
        assert skill.enabled is False

    def test_locale_aware_query(self):
        skill = WebSearchSkill(
            config={"enabled": True, "locale_aware": True},
            locale={"city": "Toronto", "province": "ON", "country": "CA"},
        )
        localized = skill._localize("weather")
        assert "Toronto" in localized
        assert "ON" in localized
        assert "CA" in localized

    def test_locale_disabled(self):
        skill = WebSearchSkill(
            config={"enabled": True, "locale_aware": False},
            locale={"city": "Toronto", "province": "ON", "country": "CA"},
        )
        assert skill._localize("weather") == "weather"

    def test_locale_empty(self):
        skill = WebSearchSkill(
            config={"enabled": True, "locale_aware": True},
            locale={},
        )
        assert skill._localize("weather") == "weather"


# ---------------------------------------------------------------------------
# WebSearchSkill.execute (mocked engine)
# ---------------------------------------------------------------------------

class TestWebSearchSkillExecute:
    def test_execute_disabled_returns_empty(self):
        skill = WebSearchSkill(config={"enabled": False})
        resp = skill.execute("anything")
        assert resp.empty is True
        assert resp.query == "anything"

    def test_execute_calls_engine(self):
        skill = WebSearchSkill(config={"enabled": True, "locale_aware": False})
        mock_results = [SearchResult("T", "https://t.com", "S", "duckduckgo")]
        skill.engine = MagicMock()
        skill.engine.name = "duckduckgo"
        skill.engine.search = AsyncMock(return_value=mock_results)

        resp = skill.execute("test query")
        assert len(resp.results) == 1
        assert resp.engine == "duckduckgo"
        skill.engine.search.assert_called_once()

    def test_execute_async_calls_engine(self):
        skill = WebSearchSkill(config={"enabled": True, "locale_aware": False})
        mock_results = [SearchResult("T", "https://t.com", "S", "duckduckgo")]
        skill.engine = AsyncMock()
        skill.engine.name = "duckduckgo"
        skill.engine.search = AsyncMock(return_value=mock_results)

        resp = asyncio.get_event_loop().run_until_complete(
            skill.execute_async("async query")
        )
        assert len(resp.results) == 1
        skill.engine.search.assert_awaited_once()


# ---------------------------------------------------------------------------
# DuckDuckGoEngine (mocked duckduckgo_search import)
# ---------------------------------------------------------------------------

class TestDuckDuckGoEngine:
    def test_returns_empty_when_package_missing(self):
        """If duckduckgo-search is not installed, should return empty list."""
        engine = DuckDuckGoEngine()
        with patch.dict("sys.modules", {"duckduckgo_search": None}):
            results = asyncio.get_event_loop().run_until_complete(
                engine.search("test", max_results=3)
            )
        assert results == []


# ---------------------------------------------------------------------------
# Integration with ResponseGenerator
# ---------------------------------------------------------------------------

class TestResponseGeneratorWebIntegration:
    def test_web_search_handler_with_results(self):
        from src.response.generator import ResponseGenerator
        from src.config import TaskCategory
        from src.llm.modality import ModelRoute, ProcessingTier

        class FakeModel:
            def generate(self, prompt):
                return "It is sunny in Toronto according to weather.com."

        router = MagicMock()
        router.get_synthesis_route.return_value = ModelRoute("fake", "model", ProcessingTier.STANDARD)
        router.get_model.return_value = FakeModel()

        gen = ResponseGenerator(model_router=router, rag_search=None)

        web_results = [
            {"title": "Weather", "url": "https://weather.com", "snippet": "Sunny", "engine": "duckduckgo"},
        ]
        result = gen.generate(
            query="What's the weather?",
            search_results=[],
            search_type="web_search",
            web_results=web_results,
        )
        assert "Toronto" in result or "sunny" in result.lower()

    def test_web_search_handler_no_results(self):
        from src.response.generator import ResponseGenerator

        router = MagicMock()
        gen = ResponseGenerator(model_router=router, rag_search=None)

        result = gen.generate(
            query="What's the weather?",
            search_results=[],
            search_type="web_search",
            web_results=None,
        )
        assert "couldn't find" in result.lower() or "disabled" in result.lower()

    def test_hybrid_handler_includes_web_context(self):
        from src.response.generator import ResponseGenerator
        from src.llm.modality import ModelRoute, ProcessingTier

        captured_prompts = []

        class FakeModel:
            def generate(self, prompt):
                captured_prompts.append(prompt)
                return "Combined answer."

        router = MagicMock()
        router.get_synthesis_route.return_value = ModelRoute("fake", "model", ProcessingTier.STANDARD)
        router.get_model.return_value = FakeModel()

        gen = ResponseGenerator(model_router=router, rag_search=None)

        doc_results = [{"evidence_id": "1:1", "source_path": "note.md", "content": "Personal info."}]
        web_results = [
            {"title": "Web Page", "url": "https://example.com", "snippet": "Web info.", "engine": "duckduckgo"},
        ]

        gen.generate(
            query="hybrid query",
            search_results=doc_results,
            search_type="hybrid",
            web_results=web_results,
        )

        assert len(captured_prompts) == 1
        prompt = captured_prompts[0]
        assert "Personal info." in prompt
        assert "Web info." in prompt
        assert "Web Page" in prompt
