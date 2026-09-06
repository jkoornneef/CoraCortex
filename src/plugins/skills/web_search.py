"""
Web Search Skill with configurable search engine adapters.

Supports:
- DuckDuckGo (free, no API key)
- Google Custom Search (requires API key + CX)
- Bing Web Search (requires API key)

Configured via app.yaml under the ``skills.web_search`` section.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """A single web search result."""
    title: str
    url: str
    snippet: str
    engine: str  # which engine produced this result

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "engine": self.engine,
        }


@dataclass
class SearchResponse:
    """Container for a set of search results."""
    query: str
    results: List[SearchResult] = field(default_factory=list)
    engine: str = ""

    @property
    def empty(self) -> bool:
        return len(self.results) == 0

    def to_context_block(self) -> str:
        """Format results as a text block suitable for LLM context injection."""
        if self.empty:
            return ""
        lines = [f"Web search results for: \"{self.query}\""]
        for i, r in enumerate(self.results, 1):
            lines.append(f"{i}. {r.title}\n   {r.url}\n   {r.snippet}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Search engine adapters
# ---------------------------------------------------------------------------

class SearchEngine(ABC):
    """Base class for search engine adapters."""

    name: str = "base"

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> List[SearchResult]:
        """Execute a search and return results."""
        pass


class DuckDuckGoEngine(SearchEngine):
    """DuckDuckGo search — free, no API key required.

    Uses the ``duckduckgo-search`` Python package which wraps the DDG instant
    answer / HTML endpoints.
    """

    name = "duckduckgo"

    async def search(self, query: str, max_results: int = 5) -> List[SearchResult]:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            logger.warning(
                "duckduckgo-search package not installed; "
                "install with: pip install duckduckgo-search"
            )
            return []

        def _blocking_search() -> List[SearchResult]:
            results: List[SearchResult] = []
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("href", ""),
                        snippet=item.get("body", ""),
                        engine=self.name,
                    ))
            return results

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _blocking_search)


class GoogleEngine(SearchEngine):
    """Google Custom Search JSON API.

    Requires:
      - ``api_key`` — Google Cloud API key with Custom Search API enabled.
      - ``cx``      — Custom Search Engine ID.
    """

    name = "google"

    def __init__(self, api_key: str, cx: str):
        self.api_key = api_key
        self.cx = cx

    async def search(self, query: str, max_results: int = 5) -> List[SearchResult]:
        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.api_key,
            "cx": self.cx,
            "q": query,
            "num": min(max_results, 10),  # Google max is 10 per request
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        results: List[SearchResult] = []
        for item in data.get("items", []):
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                engine=self.name,
            ))
        return results


class BingEngine(SearchEngine):
    """Bing Web Search API (Azure Cognitive Services).

    Requires:
      - ``api_key`` — Azure Bing Search v7 subscription key.
    """

    name = "bing"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5) -> List[SearchResult]:
        url = "https://api.bing.microsoft.com/v7.0/search"
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {
            "q": query,
            "count": min(max_results, 50),
            "mkt": "en-US",
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()

        results: List[SearchResult] = []
        for item in data.get("webPages", {}).get("value", []):
            results.append(SearchResult(
                title=item.get("name", ""),
                url=item.get("url", ""),
                snippet=item.get("snippet", ""),
                engine=self.name,
            ))
        return results


# ---------------------------------------------------------------------------
# Engine registry
# ---------------------------------------------------------------------------

ENGINE_REGISTRY: Dict[str, Type[SearchEngine]] = {
    "duckduckgo": DuckDuckGoEngine,
    "google": GoogleEngine,
    "bing": BingEngine,
}


def create_engine(engine_name: str, engine_config: dict) -> SearchEngine:
    """Instantiate a search engine by name using its config block."""
    engine_cls = ENGINE_REGISTRY.get(engine_name)
    if engine_cls is None:
        raise ValueError(
            f"Unknown search engine: {engine_name!r}. "
            f"Available: {', '.join(ENGINE_REGISTRY)}"
        )

    if engine_name == "duckduckgo":
        return engine_cls()

    if engine_name == "google":
        api_key = engine_config.get("api_key", "")
        cx = engine_config.get("cx", "")
        if not api_key or not cx:
            raise ValueError("Google search requires 'api_key' and 'cx' in engine config")
        return engine_cls(api_key=api_key, cx=cx)

    if engine_name == "bing":
        api_key = engine_config.get("api_key", "")
        if not api_key:
            raise ValueError("Bing search requires 'api_key' in engine config")
        return engine_cls(api_key=api_key)

    return engine_cls(**engine_config)


# ---------------------------------------------------------------------------
# Web Search Skill
# ---------------------------------------------------------------------------

class WebSearchSkill:
    """Search the web for current events, facts, or local information.

    Expected config block (``app.yaml`` → ``skills.web_search``)::

        skills:
          web_search:
            enabled: true
            engine: duckduckgo
            engines:
              duckduckgo: {}
              google:
                api_key: ""
                cx: ""
              bing:
                api_key: ""
            locale_aware: true
            max_results: 5
            timeout: 10
    """

    name = "web_search"
    description = "Search the web for current events, facts, or local information."

    def __init__(self, config: dict, locale: Optional[dict] = None):
        self.enabled: bool = config.get("enabled", True)
        self.max_results: int = config.get("max_results", 5)
        self.locale_aware: bool = config.get("locale_aware", True)
        self.timeout: int = config.get("timeout", 10)
        self.locale: dict = locale or {}

        engine_name = config.get("engine", "duckduckgo")
        engines_block = config.get("engines", {})
        engine_cfg = engines_block.get(engine_name, {})
        self.engine = create_engine(engine_name, engine_cfg)
        logger.info(
            "WebSearchSkill initialised — engine=%s, enabled=%s",
            engine_name, self.enabled,
        )

    # ---- public interface (sync, matches orchestrator tool-calling path) ----

    def execute(self, query: str) -> SearchResponse:
        """Synchronous entry point used by the orchestrator tool-calling path."""
        if not self.enabled:
            return SearchResponse(query=query, engine=self.engine.name)

        localized = self._localize(query)
        loop = asyncio.new_event_loop()
        try:
            results = loop.run_until_complete(
                self.engine.search(localized, self.max_results)
            )
        finally:
            loop.close()

        return SearchResponse(
            query=localized, results=results, engine=self.engine.name,
        )

    async def execute_async(self, query: str) -> SearchResponse:
        """Async entry point for use in async orchestrator paths."""
        if not self.enabled:
            return SearchResponse(query=query, engine=self.engine.name)

        localized = self._localize(query)
        results = await self.engine.search(localized, self.max_results)
        return SearchResponse(
            query=localized, results=results, engine=self.engine.name,
        )

    # ---- helpers ----

    def _localize(self, query: str) -> str:
        """Append locale context to the query when ``locale_aware`` is on."""
        if not self.locale_aware or not self.locale:
            return query

        parts = []
        for key in ("city", "province", "country"):
            val = self.locale.get(key, "")
            if val:
                parts.append(val)

        if parts:
            return f"{query} {', '.join(parts)}"
        return query
    