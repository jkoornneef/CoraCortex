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
from src.llm.model_profiles import (
    ModelProfile,
    ModelProfileStore,
    detect_profile,
)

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

    def __init__(
        self,
        providers: dict[str, LLMProviderConfig] | None = None,
        profile_store: ModelProfileStore | None = None,
    ):
        self._providers = providers or {}
        # Cache: route_name → ModelCapabilities
        self._cache: dict[str, ModelCapabilities] = {}
        # Raw reported capabilities: (provider, model) → dict
        self._reported: dict[tuple[str, str], dict[str, bool]] = {}
        # Routing profiles (native vs. text-envelope tool calls).
        # A non-persistent store is used by default so existing callers and
        # tests keep working without touching the filesystem.
        self._profiles = profile_store or ModelProfileStore(persistent=False)
        self._profiles.load()
        # route_name → (routing_fallback, execution_fallback)
        self._routing: dict[str, tuple[bool, bool]] = {}

    # -- Public API --------------------------------------------------------

    def resolve_all(self, model_routes: dict[str, ModelRoute]) -> None:
        """Query each unique provider/model pair and resolve capabilities
        for every route.

        ``/api/show`` is queried on **every** call (it is cheap), and its
        result is merged into the cached routing profile — the file is
        rewritten when the reported capabilities drift.  The expensive
        inference probe runs only for models with no stored profile.

        Call this once at startup.
        """
        for route_name, route in model_routes.items():
            key = (route.provider, route.model)
            if key not in self._reported:
                self._reported[key] = self._fetch_reported(route)
            reported = self._reported[key]
            self._cache[route_name] = self._intersect(route, reported)
            self._resolve_profile(route_name, route, reported)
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

        # One write for the whole pass, and only if something changed.
        self._profiles.save()

    def get(self, route_name: str) -> ModelCapabilities | None:
        """Return cached capabilities for a route, or None if not resolved."""
        return self._cache.get(route_name)

    def get_all(self) -> dict[str, ModelCapabilities]:
        """Return all resolved capabilities."""
        return dict(self._cache)

    def get_routing_flags(self, route_name: str) -> tuple[bool, bool]:
        """Return ``(text_routing_fallback, text_execution_fallback)`` for a
        route.  Defaults to ``(False, False)`` (native) when unprobed."""
        return self._routing.get(route_name, (False, False))

    # -- Internals ---------------------------------------------------------

    def _resolve_profile(
        self,
        route_name: str,
        route: ModelRoute,
        reported: dict[str, bool],
    ) -> None:
        """Resolve the routing profile for one route.

        Uses the cached profile when present (refreshing only the
        ``/api/show`` data); otherwise runs the inference probe and records
        the result for persistence.
        """
        profile = self._profiles.get(f"{route.provider}/{route.model}")

        if profile is None:
            provider_cfg = self._providers.get(route.provider)
            base_url = (provider_cfg.base_url if provider_cfg else "") or ""
            api_key = provider_cfg.resolve_api_key() if provider_cfg else ""
            profile = detect_profile(
                route.provider, route.model, base_url, api_key
            )
            if profile is None:
                # Probe failed — default to native and move on.  Startup must
                # never abort because a model could not be probed.
                self._routing[route_name] = (False, False)
                return
            self._profiles.set(profile)
            logger.info(
                "[model_profiles] Probed %s/%s: routing_fallback=%s execution_fallback=%s",
                route.provider, route.model,
                profile.text_routing_fallback, profile.text_execution_fallback,
            )
        else:
            # Refresh the cheap /api/show data; rewrite only on drift.
            if profile.reported_capabilities != reported:
                self._profiles.set(ModelProfile(
                    provider=profile.provider,
                    model=profile.model,
                    text_routing_fallback=profile.text_routing_fallback,
                    text_execution_fallback=profile.text_execution_fallback,
                    reported_capabilities=dict(reported),
                    probed_at=profile.probed_at,
                ))
                logger.info(
                    "[model_profiles] Updated reported capabilities for %s",
                    profile.key,
                )

        self._routing[route_name] = (
            profile.text_routing_fallback,
            profile.text_execution_fallback,
        )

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
            tools_allowed=route.effective_tools(),
            tools_disallowed=route.tools_disallowed,
            audio=audio,
            tts=tts,
        )
