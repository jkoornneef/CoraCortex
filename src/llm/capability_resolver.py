"""Resolve model capabilities by querying provider APIs and intersecting
with YAML overrides.

On startup, this module queries each unique ``(provider, model)`` pair
via the Ollama ``/api/show`` endpoint (or equivalent) to discover
reported capabilities (vision, tools, audio, tts).  It then intersects
those with the YAML overrides using the **disabled-wins** rule:

- If the model doesn't report a capability → disabled.
- If the YAML override disables it → disabled.
- If the model reports it AND the YAML enables it (or is unspecified) → enabled.

Results are cached so we never query the same model twice.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from src.config import LLMProviderConfig
from src.llm.modality import ModelCapabilities, ModelRoute

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ollama /api/show query
# ---------------------------------------------------------------------------

_OLLAMA_SHOW_TIMEOUT = 5  # seconds


def _query_ollama_show(base_url: str, model: str) -> dict[str, Any] | None:
    """Query the Ollama ``/api/show`` endpoint for model info.

    Parameters
    ----------
    base_url:
        Provider base URL (e.g. ``http://localhost:11434/v1``).
        We strip the ``/v1`` suffix to hit the native Ollama API.
    model:
        Model name (e.g. ``"mistral"``).

    Returns
    -------
    The parsed JSON response, or *None* if the query failed.
    """
    # Ollama native API is at /api/show, not /v1/api/show
    # Strip /v1 suffix if present
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/api/show"

    try:
        with httpx.Client(timeout=_OLLAMA_SHOW_TIMEOUT) as client:
            resp = client.post(url, json={"name": model})
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        logger.debug("Could not query %s for model %r: %s", url, model, exc)
        return None


def _extract_reported_capabilities(info: dict[str, Any]) -> dict[str, bool]:
    """Extract capability booleans from an Ollama /api/show response.

    Ollama reports capabilities in the ``capabilities`` list field.
    Known values: ``"vision"``, ``"tools"``, ``"audio"``.
    """
    caps_list = info.get("capabilities", [])
    if isinstance(caps_list, str):
        caps_list = [caps_list]
    return {
        "vision": "vision" in caps_list,
        "tools": "tools" in caps_list,
        "audio": "audio" in caps_list,
        # TTS is not reported by Ollama; always False unless YAML overrides
        "tts": "tts" in caps_list,
    }


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

class CapabilityResolver:
    """Resolve and cache effective model capabilities.

    Usage::

        resolver = CapabilityResolver(providers)
        resolver.resolve_all(model_routes)   # call once at startup
        caps = resolver.get("analysis")      # ModelCapabilities
    """

    def __init__(self, providers: dict[str, LLMProviderConfig] | None = None):
        self._providers = providers or {}
        # Cache: route_name → ModelCapabilities
        self._cache: dict[str, ModelCapabilities] = {}
        # Raw reported capabilities: (provider, model) → dict
        self._reported: dict[tuple[str, str], dict[str, bool]] = {}

    # -- Public API --------------------------------------------------------

    def resolve_all(self, model_routes: dict[str, ModelRoute]) -> None:
        """Query each unique provider/model pair and resolve capabilities
        for every route.

        Call this once at startup.
        """
        for route_name, route in model_routes.items():
            key = (route.provider, route.model)
            if key not in self._reported:
                self._reported[key] = self._fetch_reported(route)
            reported = self._reported[key]
            self._cache[route_name] = self._intersect(route, reported)
            logger.info(
                "Resolved capabilities for %s (%s/%s): vision=%s tools=%s audio=%s tts=%s",
                route_name,
                route.provider,
                route.model,
                self._cache[route_name].vision,
                self._cache[route_name].tools,
                self._cache[route_name].audio,
                self._cache[route_name].tts,
            )

    def get(self, route_name: str) -> ModelCapabilities | None:
        """Return cached capabilities for a route, or None if not resolved."""
        return self._cache.get(route_name)

    def get_all(self) -> dict[str, ModelCapabilities]:
        """Return all resolved capabilities."""
        return dict(self._cache)

    # -- Internals ---------------------------------------------------------

    def _fetch_reported(self, route: ModelRoute) -> dict[str, bool]:
        """Query the provider's API for reported capabilities.

        Falls back to all-False if the query fails (e.g. non-Ollama provider
        or Ollama not running).
        """
        provider_cfg = self._providers.get(route.provider)
        if provider_cfg is None:
            logger.debug(
                "No provider config for %r, assuming no capabilities",
                route.provider,
            )
            return {"vision": False, "tools": False, "audio": False, "tts": False}

        base_url = provider_cfg.base_url or ""
        if not base_url:
            return {"vision": False, "tools": False, "audio": False, "tts": False}

        info = _query_ollama_show(base_url, route.model)
        if info is None:
            return {"vision": False, "tools": False, "audio": False, "tts": False}

        return _extract_reported_capabilities(info)

    @staticmethod
    def _intersect(
        route: ModelRoute,
        reported: dict[str, bool],
    ) -> ModelCapabilities:
        """Intersect reported capabilities with YAML overrides.

        Rule: **disabled wins**.  A capability is enabled only if:
        1. The model reports it, AND
        2. The YAML override doesn't disable it.
        """
        # Vision
        yaml_vision = route.vision  # None / True / False
        vision = reported.get("vision", False) and yaml_vision is not False

        # Tools
        yaml_tools = route.tools_enabled  # None / True / False
        tools = reported.get("tools", False) and yaml_tools is not False

        # Audio
        yaml_audio = route.audio  # None / True / False
        audio = reported.get("audio", False) and yaml_audio is not False

        # TTS
        yaml_tts = route.tts  # None / True / False
        tts = reported.get("tts", False) and yaml_tts is not False

        return ModelCapabilities(
            provider=route.provider,
            model=route.model,
            vision=vision,
            tools=tools,
            tools_disallowed=route.tools_disallowed,
            audio=audio,
            tts=tts,
        )
