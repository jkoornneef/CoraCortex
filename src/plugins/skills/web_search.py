"""
Web Search Skill with multi-provider failover.

Providers (tried in configurable order):
- DDGS — DuckDuckGo via ``ddgs`` package (free, unreliable, captcha-prone)
- Tavily — Tavily Search API (free tier: 1000/month)
- Exa — Exa Search API (free tier: 1000/month)
- Brave — Brave Search API (free tier: 2000/month)

Configured via config/capabilities_plugins.yaml under
``capabilities_plugins.web_search``.
Monthly quota usage is tracked in ``data/search_quota.json``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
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
# Monthly quota tracker
# ---------------------------------------------------------------------------

class QuotaTracker:
    """Track per-provider search counts per calendar month.

    Usage is persisted to ``data/search_quota.json`` so it survives restarts.
    The file is small and updated atomically (write-to-temp + rename).
    """

    # Free-tier monthly limits (queries per calendar month).
    FREE_LIMITS: Dict[str, int] = {
        "tavily": 1000,
        "exa": 1000,
        "brave": 2000,
        "ddgs": 999_999,  # effectively unlimited
    }

    def __init__(self, data_dir: str = "./data"):
        self._path = Path(data_dir) / "search_quota.json"
        self._data: Dict[str, Dict[str, int]] = {}
        self._load()

    # -- persistence --

    def _load(self) -> None:
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                logger.warning("Corrupt quota file — starting fresh")
                self._data = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    # -- helpers --

    @staticmethod
    def _month_key() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def _bucket(self) -> Dict[str, int]:
        key = self._month_key()
        if key not in self._data:
            self._data[key] = {}
        return self._data[key]

    def _prune_old(self) -> None:
        """Remove months older than 2 to keep the file small."""
        key = self._month_key()
        to_del = [k for k in self._data if k < key[:4]]  # rough prune
        for k in to_del:
            del self._data[k]

    # -- public --

    def record(self, provider: str) -> None:
        """Record one search for *provider*."""
        bucket = self._bucket()
        bucket[provider] = bucket.get(provider, 0) + 1
        self._prune_old()
        self._save()

    def remaining(self, provider: str) -> int:
        """Return estimated remaining queries this month (-1 = unknown)."""
        limit = self.FREE_LIMITS.get(provider)
        if limit is None:
            return -1
        used = self._bucket().get(provider, 0)
        return max(0, limit - used)

    def used(self, provider: str) -> int:
        return self._bucket().get(provider, 0)

    def summary(self) -> str:
        """Human-readable monthly usage summary."""
        bucket = self._bucket()
        lines = [f"Search quota ({self._month_key()}):"]
        for name, limit in sorted(self.FREE_LIMITS.items()):
            used = bucket.get(name, 0)
            lines.append(f"  {name}: {used}/{limit}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Placeholder / API-key validation
# ---------------------------------------------------------------------------

_PLACEHOLDER_KEYS = frozenset({
    "", "PUT_TAVILY_KEY_HERE", "PUT_EXA_KEY_HERE",
    "PUT_BRAVE_KEY_HERE", "YOUR_API_KEY", "PUT_KEY_HERE",
})


def _valid_key(key: str) -> bool:
    return bool(key) and key not in _PLACEHOLDER_KEYS


# ---------------------------------------------------------------------------
# Search engine adapters
# ---------------------------------------------------------------------------

class SearchEngine(ABC):
    """Base class for search engine adapters."""

    name: str = "base"

    @abstractmethod
    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        """Execute a search and return results."""
        pass


class DDGSEngine(SearchEngine):
    """DuckDuckGo via the ``ddgs`` package.

    Supports multiple backends.  Valid text backends (as of ddgs 7.x):
    brave, duckduckgo, google, grokipedia, mojeek, startpage,
    wikipedia, yahoo.

    Using ``"auto"`` (the default) tries all backends in random order
    and picks whichever returns results first — the recommended setting
    for maximum reliability.

    Config keys: ``backend`` (str, default ``"auto"``).
    """

    # Backends known to exist in ddgs 7.x.  Used for validation.
    KNOWN_BACKENDS: set[str] = {
        "auto", "brave", "duckduckgo", "google",
        "grokipedia", "mojeek", "startpage", "wikipedia", "yahoo",
    }

    name = "ddgs"

    def __init__(self, backend: str = "auto"):
        if backend not in self.KNOWN_BACKENDS:
            logger.warning(
                "DDGS backend %r is not in known backends %s — "
                "falling back to 'auto'.",
                backend, sorted(self.KNOWN_BACKENDS - {"auto"}),
            )
            backend = "auto"
        self.backend = backend

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        try:
            from ddgs import DDGS
        except ImportError:
            logger.warning("ddgs package not installed — pip install ddgs")
            return []

        def _blocking() -> List[SearchResult]:
            results: List[SearchResult] = []
            with DDGS(timeout=timeout) as ddgs:
                for item in ddgs.text(
                    query, max_results=max_results, backend=self.backend
                ):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("href", ""),
                        snippet=item.get("body", ""),
                        engine=f"{self.name}/{self.backend}",
                    ))
            return results

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _blocking)


class TavilyEngine(SearchEngine):
    """Tavily Search API — free tier: 1000 searches/month.

    Config keys: ``api_key`` (str, required).
    """

    name = "tavily"
    _URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                self._URL, json=payload,
                headers={"User-Agent": "CoraCortex/1.0"},
            )

        if resp.status_code == 429:
            raise QuotaExhausted(f"{self.name}: rate limit / quota exceeded (429)")
        resp.raise_for_status()

        data = resp.json()
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", ""),
                engine=self.name,
            )
            for item in data.get("results", [])
        ]


class ExaEngine(SearchEngine):
    """Exa Search API — free tier: 1000 searches/month.

    Config keys: ``api_key`` (str, required).
    """

    name = "exa"
    _URL = "https://api.exa.ai/search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        payload = {
            "query": query,
            "numResults": max_results,
            "contents": {"text": {"maxCharacters": 1000}},
        }
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "CoraCortex/1.0",
        }

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(self._URL, json=payload, headers=headers)

        if resp.status_code == 429:
            raise QuotaExhausted(f"{self.name}: rate limit / quota exceeded (429)")
        resp.raise_for_status()

        data = resp.json()
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("text", ""),
                engine=self.name,
            )
            for item in data.get("results", [])
        ]


class BraveEngine(SearchEngine):
    """Brave Search API — free tier: 2000 queries/month.

    Config keys: ``api_key`` (str, required).
    """

    name = "brave"
    _URL = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
            "User-Agent": "CoraCortex/1.0",
        }
        params = {"q": query, "count": max_results}

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(self._URL, headers=headers, params=params)

        if resp.status_code == 429:
            raise QuotaExhausted(f"{self.name}: rate limit / quota exceeded (429)")
        resp.raise_for_status()

        data = resp.json()
        web_results = data.get("web", {}).get("results", [])
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("description", ""),
                engine=self.name,
            )
            for item in web_results
        ]


# Legacy Google + Bing adapters (kept for backward compat)

class GoogleEngine(SearchEngine):
    """Google Custom Search JSON API.

    Requires ``api_key`` and ``cx`` (Custom Search Engine ID).
    """

    name = "google"

    def __init__(self, api_key: str, cx: str):
        self.api_key = api_key
        self.cx = cx

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.api_key,
            "cx": self.cx,
            "q": query,
            "num": min(max_results, 10),
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                engine=self.name,
            )
            for item in data.get("items", [])
        ]


class BingEngine(SearchEngine):
    """Bing Web Search API (Azure Cognitive Services).

    Requires ``api_key`` (Azure Bing Search v7 subscription key).
    """

    name = "bing"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5,
                     timeout: int = 15) -> List[SearchResult]:
        url = "https://api.bing.microsoft.com/v7.0/search"
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": min(max_results, 50), "mkt": "en-US"}

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()

        return [
            SearchResult(
                title=item.get("name", ""),
                url=item.get("url", ""),
                snippet=item.get("snippet", ""),
                engine=self.name,
            )
            for item in data.get("webPages", {}).get("value", [])
        ]


# ---------------------------------------------------------------------------
# Custom exceptions for failover control-flow
# ---------------------------------------------------------------------------

class SearchError(Exception):
    """Non-retryable search failure (bad query, parse error, etc.)."""


class QuotaExhausted(SearchError):
    """Provider has exhausted its monthly quota or credits."""


class AuthError(SearchError):
    """API key is invalid or unauthorized."""


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------

ENGINE_REGISTRY: Dict[str, Type[SearchEngine]] = {
    "ddgs": DDGSEngine,
    "tavily": TavilyEngine,
    "exa": ExaEngine,
    "brave": BraveEngine,
    "google": GoogleEngine,
    "bing": BingEngine,
    # Legacy alias
    "duckduckgo": DDGSEngine,
}

# Backward-compatible alias — old code imports DuckDuckGoEngine by name.
DuckDuckGoEngine = DDGSEngine


def create_engine(name: str, provider_cfg: dict) -> SearchEngine:
    """Instantiate a single search engine from its config block.

    Raises ``ValueError`` if the engine is unknown or required keys are
    missing.  Does *not* validate API keys — that is the caller's job.
    """
    # Legacy alias
    if name == "duckduckgo":
        name = "ddgs"

    cls = ENGINE_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown search engine: {name!r}. "
            f"Available: {', '.join(sorted(ENGINE_REGISTRY))}"
        )

    if name == "ddgs":
        return cls(backend=provider_cfg.get("backend", "auto"))

    if name == "google":
        api_key = provider_cfg.get("api_key", "")
        cx = provider_cfg.get("cx", "")
        if not api_key or not cx:
            raise ValueError("Google requires 'api_key' and 'cx'")
        return cls(api_key=api_key, cx=cx)

    if name == "bing":
        api_key = provider_cfg.get("api_key", "")
        if not api_key:
            raise ValueError("Bing requires 'api_key'")
        return cls(api_key=api_key)

    # Tavily, Exa, Brave — all need api_key
    if name in ("tavily", "exa", "brave"):
        api_key = provider_cfg.get("api_key", "")
        if not _valid_key(api_key):
            raise ValueError(
                f"{name} requires a valid 'api_key' in the providers config"
            )
        return cls(api_key=api_key)

    # Shouldn't reach here if registry is complete
    return cls(**provider_cfg)


# ---------------------------------------------------------------------------
# Failover search engine
# ---------------------------------------------------------------------------

class FailoverSearchEngine:
    """Try multiple search engines in order until one succeeds.

    Engines are instantiated lazily and cached.  Providers with
    ``enabled: false`` or missing/placeholder API keys are skipped.
    Quota-exhausted providers are also skipped (no point retrying
    until next month).
    """

    def __init__(
        self,
        providers_cfg: Dict[str, dict],
        failover_order: List[str],
        quota_tracker: Optional[QuotaTracker] = None,
        timeout: int = 15,
    ):
        self._providers_cfg = providers_cfg
        self._failover_order = failover_order
        self._quota = quota_tracker
        self._timeout = timeout
        self._engines: Dict[str, SearchEngine] = {}
        self._disabled: set[str] = set()

        # Pre-validate and log which providers are available
        for name in failover_order:
            cfg = providers_cfg.get(name, {})
            if not cfg.get("enabled", False):
                logger.info("Web search provider %s: disabled in config", name)
                self._disabled.add(name)
                continue
            # Quick key check
            if name != "ddgs" and not _valid_key(cfg.get("api_key", "")):
                logger.info("Web search provider %s: no valid API key", name)
                self._disabled.add(name)
                continue
            # Quota check
            if self._quota and name in QuotaTracker.FREE_LIMITS:
                rem = self._quota.remaining(name)
                if rem == 0:
                    logger.info(
                        "Web search provider %s: monthly quota exhausted", name
                    )
                    self._disabled.add(name)
                    continue
            # All good — try to instantiate
            try:
                self._engines[name] = create_engine(name, cfg)
                logger.info("Web search provider %s: ready", name)
            except (ValueError, KeyError) as exc:
                logger.warning("Web search provider %s: %s", name, exc)
                self._disabled.add(name)

    def _get_engine(self, name: str) -> Optional[SearchEngine]:
        if name in self._disabled:
            return None
        return self._engines.get(name)

    async def search(
        self, query: str, max_results: int = 5
    ) -> tuple[List[SearchResult], str]:
        """Try providers in failover order.

        Returns (results, engine_name) on success, or ([], "") if all fail.
        Raises RuntimeError only if *every* provider raised an exception
        (not just returned empty results).
        """
        errors: list[str] = []

        for name in self._failover_order:
            engine = self._get_engine(name)
            if engine is None:
                continue

            logger.info("Trying web search provider: %s", name)
            try:
                results = await engine.search(
                    query, max_results, timeout=self._timeout
                )
                if results:
                    # Record quota usage
                    if self._quota:
                        self._quota.record(name)
                    logger.info(
                        "Provider %s returned %d results", name, len(results)
                    )
                    return results, name
                else:
                    msg = f"{name}: returned 0 results"
                    logger.warning(msg)
                    errors.append(msg)
            except QuotaExhausted as exc:
                logger.warning("Provider %s quota exhausted: %s", name, exc)
                errors.append(str(exc))
                self._disabled.add(name)
            except AuthError as exc:
                logger.warning("Provider %s auth error: %s", name, exc)
                errors.append(str(exc))
                self._disabled.add(name)
            except Exception as exc:
                logger.warning("Provider %s failed: %s", name, exc)
                errors.append(f"{name}: {exc}")

        logger.error("All search providers failed: %s", "; ".join(errors))
        return [], ""

    def available_providers(self) -> List[str]:
        """Return names of providers that are ready to use."""
        return [
            n for n in self._failover_order
            if n in self._engines and n not in self._disabled
        ]


# ---------------------------------------------------------------------------
# Web Search Skill  (public API consumed by the orchestrator)
# ---------------------------------------------------------------------------

class WebSearchSkill:
    """Search the web with automatic multi-provider failover.

    Config block (``config/capabilities_plugins.yaml`` →
    ``capabilities_plugins.web_search``)::

        skills:
          web_search:
            enabled: true
            locale_aware: true
            max_results: 5
            timeout: 10
            aggressive: false
            failover_order: [ddgs, tavily, exa, brave]
            providers:
              ddgs:
                enabled: true
                backend: bing
              tavily:
                enabled: false
                api_key: ""
              exa:
                enabled: true
                api_key: "..."
              brave:
                enabled: false
                api_key: ""

    Legacy config (``engine`` / ``engines`` keys) is still accepted —
    if ``failover_order`` is empty, the skill falls back to single-engine
    mode using the old ``engine`` key.
    """

    name = "web_search"
    description = "Search the web for current events, facts, or local information."

    def get_capabilities(self):
        """Read-only context provider — safe on untrusted channels.

        Declared explicitly so the channel trust gate in
        ``PersonalAssistant._answer_impl`` does not hold this skill: undeclared
        skills are assumed side-effecting by default.
        """
        from src.core.contracts import SkillCapability

        return SkillCapability(
            skill_name=self.name,
            provides_context=True,
            has_side_effects=False,
            context_description="Current web search results",
        )

    def __init__(self, config: dict, locale: Optional[dict] = None):
        self.enabled: bool = config.get("enabled", True)
        self.max_results: int = config.get("max_results", 5)
        self.locale_aware: bool = config.get("locale_aware", True)
        self.timeout: int = config.get("timeout", 10)
        self.locale: dict = locale or {}
        self.engine: Optional[SearchEngine] = None  # legacy single-engine
        self._failover: Optional[FailoverSearchEngine] = None
        self._quota: Optional[QuotaTracker] = None

        # -- New failover path --
        providers_cfg: dict = config.get("providers", {})
        failover_order: list = config.get("failover_order", [])

        if failover_order and providers_cfg:
            # Resolve data dir for quota tracking
            data_dir = config.get("data_dir", "./data")
            self._quota = QuotaTracker(data_dir)
            self._failover = FailoverSearchEngine(
                providers_cfg=providers_cfg,
                failover_order=failover_order,
                quota_tracker=self._quota,
                timeout=self.timeout,
            )
            self.engine = None  # not used in failover mode
            logger.info(
                "WebSearchSkill initialised — failover chain: %s",
                " → ".join(failover_order),
            )
        else:
            # -- Legacy single-engine fallback --
            self._failover = None
            self._quota = None
            engine_name = config.get("engine", "duckduckgo")
            engines_block = config.get("engines", {})
            engine_cfg = engines_block.get(engine_name, {})
            try:
                self.engine = create_engine(engine_name, engine_cfg)
            except ValueError as exc:
                logger.error("WebSearchSkill engine init failed: %s", exc)
                self.engine = None
            logger.info(
                "WebSearchSkill initialised — engine=%s, enabled=%s",
                engine_name, self.enabled,
            )

    # ---- public interface (sync, matches orchestrator tool-calling path) ----

    def execute(self, query: str) -> SearchResponse:
        """Synchronous entry point used by the orchestrator."""
        if not self.enabled:
            return SearchResponse(query=query, engine="(disabled)")

        localized = self._localize(query)
        loop = asyncio.new_event_loop()
        try:
            if self._failover:
                results, engine_name = loop.run_until_complete(
                    self._failover.search(localized, self.max_results)
                )
            elif self.engine:
                results = loop.run_until_complete(
                    self.engine.search(localized, self.max_results, self.timeout)
                )
                engine_name = self.engine.name
            else:
                return SearchResponse(query=query, engine="(no engine)")
        finally:
            loop.close()

        return SearchResponse(
            query=localized, results=results, engine=engine_name,
        )

    async def execute_async(self, query: str) -> SearchResponse:
        """Async entry point for use in async orchestrator paths."""
        if not self.enabled:
            return SearchResponse(query=query, engine="(disabled)")

        localized = self._localize(query)

        if self._failover:
            results, engine_name = await self._failover.search(
                localized, self.max_results
            )
        elif self.engine:
            results = await self.engine.search(
                localized, self.max_results, self.timeout
            )
            engine_name = self.engine.name
        else:
            return SearchResponse(query=query, engine="(no engine)")

        return SearchResponse(
            query=localized, results=results, engine=engine_name,
        )

    # ---- quota info (for health / status endpoints) ----

    def quota_summary(self) -> str:
        """Return human-readable monthly usage for all tracked providers."""
        if self._quota:
            return self._quota.summary()
        return "Quota tracking not available (legacy single-engine mode)"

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
