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
import time
from dataclasses import replace
from datetime import datetime, timezone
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

# Retry budget for the startup capability probe.
#
# This runs once, during startup, before the app is usable, so failing fast
# turns a slow Ollama boot into a dead app.  The retry exists to cover the
# common race where CoraCortex starts a moment before the model server begins
# accepting connections.
#
# The budget is **wall-clock, not attempt-counted**, and that is deliberate.
# On Windows the OS-level connect to a dead local port can overrun the httpx
# timeout before it fires (measured ~3.9s for a 1.5s budget), so "N attempts"
# is not a predictable bound.  A deadline is: whatever the per-attempt cost
# turns out to be, the probe still finishes within _SHOW_TOTAL_BUDGET.
#
# Only connection/transport failures are retried.  A 404 for a model that is
# not pulled will not fix itself by waiting, and retrying would add latency
# to every startup for no benefit.
_SHOW_CONNECT_TIMEOUT = 1.5   # seconds, per connection attempt
_SHOW_TOTAL_BUDGET = 8.0     # seconds, wall clock across all attempts
_SHOW_BACKOFF_SECONDS = (0.4, 1.0, 1.75)  # waits before attempts 2, 3, 4
_SHOW_MAX_ATTEMPTS = 4       # hard cap, so a fast-failing server still ends

# /api/tags returns EVERY model, so it is a much larger payload than the
# single-model probe and gets a more generous read budget.
_TAGS_READ_TIMEOUT = 15.0

# How long a routing-probe result stays trusted when the model bytes have
# not changed.  This is the bound that eventually notices an **Ollama
# upgrade** — upgrades add capabilities without altering any digest, so the
# digest check alone would never fire.  See CapabilityResolver._resolve_profile.
_PROBE_MAX_AGE_DAYS = 30


# How long to wait before retrying a probe that *failed*.  Much shorter
# than the success bound, because a failure is normally transient (the
# provider was not up yet) rather than a settled answer about the model.
# Long enough that a genuinely broken endpoint — a bad API key, a model
# that rejects tool calls — is not re-probed on every single startup.
_FAILED_PROBE_RETRY_HOURS = 6


def _query_ollama_tags(base_url: str) -> dict[str, dict[str, Any]] | None:
    """Fetch every installed model's capabilities in **one** call.

    Returns ``{model_name: {"capabilities": [...], "digest": str}}``, or
    ``None`` if the query failed.

    Why ``/api/tags`` rather than ``/api/show`` per model: the per-model
    endpoint costs a full round-trip *each* (measured ~2.6s apiece, so a
    five-route config spent ~30s at startup), and the only field used from it
    is ``capabilities`` — which ``/api/tags`` already returns for every model
    in a single request (measured 2.7s for 11 models).  Both endpoints were
    verified to report identical capabilities.

    The digest comes along free and is what lets the expensive routing probe
    notice an ``ollama pull`` or a re-tag.

    Parameters
    ----------
    base_url:
        Provider base URL (e.g. ``http://localhost:11434/v1``).  The ``/v1``
        suffix is stripped to reach the native Ollama API.

    Returns
    -------
    Mapping of model name to its metadata, or *None* on failure.
    """
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/api/tags"

    last_error: str = "unknown error"
    deadline = time.monotonic() + _SHOW_TOTAL_BUDGET

    for attempt in range(1, _SHOW_MAX_ATTEMPTS + 1):
        if attempt > 1 and time.monotonic() >= deadline:
            logger.warning(
                "Ollama at %s did not come up within %.1fs; giving up "
                "with capabilities disabled", url, _SHOW_TOTAL_BUDGET,
            )
            break
        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    _TAGS_READ_TIMEOUT, connect=_SHOW_CONNECT_TIMEOUT
                )
            ) as client:
                resp = client.get(url)
                resp.raise_for_status()
                payload = resp.json()

            if not isinstance(payload, dict):
                raise ValueError("response was not an object")

            models = payload.get("models")
            if not isinstance(models, list) or not models:
                raise ValueError("response carried no models")

            catalogue: dict[str, dict[str, Any]] = {}
            for entry in models:
                if not isinstance(entry, dict):
                    continue
                name = str(
                    entry.get("name") or entry.get("model") or ""
                ).strip()
                if not name:
                    continue
                record = {
                    "capabilities": entry.get("capabilities") or [],
                    "digest": str(entry.get("digest") or ""),
                }
                catalogue[name] = record
                # Register the alias forms a config may use, so a route
                # written as "mistral" resolves against "mistral:latest".
                stem = name.split(":", 1)[0]
                if stem and stem not in catalogue:
                    catalogue[stem] = record
                if ":" in name and f"{name}:latest" not in catalogue:
                    catalogue[f"{name}:latest"] = record

            if not catalogue:
                raise ValueError("no usable model entries")
            logger.info(
                "Ollama listed %d model(s) in one call", len(catalogue)
            )
            return catalogue

        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Both are caught because they are SIBLINGS under TransportError,
            # not parent/child: a refused local port surfaces as ConnectError
            # on some platforms but as ConnectTimeout once the connect budget
            # is short, and catching only one silently disables the retry.
            last_error = str(exc)
            if attempt < _SHOW_MAX_ATTEMPTS:
                delay = _SHOW_BACKOFF_SECONDS[
                    min(attempt - 1, len(_SHOW_BACKOFF_SECONDS) - 1)
                ]
                logger.info(
                    "Ollama not reachable at %s (attempt %d/%d); retrying "
                    "in %.1fs", url, attempt, _SHOW_MAX_ATTEMPTS, delay,
                )
                time.sleep(delay)
                continue
            logger.warning(
                "Could not reach Ollama at %s after %d attempts: %s",
                url, _SHOW_MAX_ATTEMPTS, exc,
            )
            return None

        except httpx.HTTPStatusError as exc:
            logger.debug(
                "Ollama returned %s for %s: %s",
                exc.response.status_code, url, exc,
            )
            return None

        except httpx.ReadTimeout as exc:
            last_error = str(exc)
            if attempt < _SHOW_MAX_ATTEMPTS:
                delay = _SHOW_BACKOFF_SECONDS[
                    min(attempt - 1, len(_SHOW_BACKOFF_SECONDS) - 1)
                ]
                logger.info(
                    "Ollama slow to list models (attempt %d/%d); retrying "
                    "in %.1fs", attempt, _SHOW_MAX_ATTEMPTS, delay,
                )
                time.sleep(delay)
                continue
            logger.warning(
                "Ollama did not list models after %d attempts: %s",
                _SHOW_MAX_ATTEMPTS, exc,
            )
            return None

        except Exception as exc:
            logger.warning("Could not read %s: %s", url, exc)
            return None

    logger.warning(
        "Could not read Ollama tags at %s after %d attempts: %s",
        url, _SHOW_MAX_ATTEMPTS, last_error,
    )
    return None


def _extract_reported_capabilities(info: dict[str, Any]) -> dict[str, bool]:
    """Extract capability booleans from an Ollama model entry.

    Works on either an ``/api/show`` response or one entry from the
    ``/api/tags`` catalogue — both carry the same ``capabilities`` list.
    Known values: ``"vision"``, ``"tools"``, ``"audio"``.
    """
    caps_list = info.get("capabilities", [])
    if isinstance(caps_list, str):
        caps_list = [caps_list]
    if not isinstance(caps_list, (list, tuple, set)):
        caps_list = []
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
        # Content digest per (provider, model), when the provider reports one.
        # Used to tell "the model changed" from "we already asked".
        self._digests: dict[tuple[str, str], str] = {}
        # provider → {model: {...}} from one /api/tags call.  ``None`` marks
        # a provider that could not be reached, so it is not retried per route.
        self._catalogues: dict[str, dict[str, dict[str, Any]] | None] = {}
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

        Each **provider** is queried at most once: Ollama is read with a
        single ``/api/tags`` call that returns every installed model's
        capabilities, replacing what used to be one ``/api/show`` round-trip
        per route (~2.6s each, ~30s for a five-route config; now ~2.7s
        total).  That result is merged into the cached routing profile and
        the profile file is rewritten only when something drifted.

        The expensive inference probe (real model calls) runs only when a
        profile is missing, its digest changed, or its probe is older than
        ``_PROBE_MAX_AGE_DAYS``.  See :meth:`_resolve_profile`.

        Call this once at startup.
        """
        # One metadata read per provider, reused across that provider's routes.
        for provider_name in {
            route.provider for route in model_routes.values()
        }:
            self._warm_catalogue(provider_name)

        for route_name, route in model_routes.items():
            key = (route.provider, route.model)
            if key not in self._reported:
                self._reported[key] = self._fetch_reported(route)
                self._digests[key] = self._fetch_digest(route)

            reported = self._reported[key]
            self._cache[route_name] = self._intersect(route, reported)
            # _resolve_profile runs the expensive inference probe and may
            # discover the model does NOT have a capability the cheap
            # /api/tags metadata claimed.  When it does, narrow probed and
            # the booleans together so "known absent" and "never found out"
            # stay distinguishable (Phase 4.4).
            self._resolve_profile(
                route_name, route, reported, self._digests.get(key, "")
            )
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

    def _mark_unknown(self, route_name: str) -> None:
        """Record that nothing was learned about a route, and say so.

        Nothing observed means every capability is UNKNOWN rather than
        absent.  The booleans fail closed as before; clearing ``probed`` is
        what lets a caller tell the two apart (Phase 4.4) and warn instead
        of silently degrading.  Native routing is the safe default — startup
        must never abort because a model could not be probed.
        """
        self._routing[route_name] = (False, False)
        cached = self._cache.get(route_name)
        if cached is not None:
            self._cache[route_name] = replace(
                cached,
                vision=False, tools=False, audio=False, tts=False,
                probed=frozenset(),
            )

    # -- Internals ---------------------------------------------------------

    @staticmethod
    def _probe_is_stale(profile: Any, digest: str) -> bool:
        """True when *profile*'s routing probe can no longer be trusted.

        Three triggers:

        * **The model bytes changed.**  ``digest`` is the provider's content
          hash; a new value means ``ollama pull`` or a re-tag, so the model
          that was probed is not the model installed now.
        * **The probe has aged out.**  Older than
          ``_PROBE_MAX_AGE_DAYS``, which is what catches an Ollama upgrade
          that changed capability reporting without touching any digest.
        * **The last probe failed and enough time has passed.**  A failure
          is usually transient -- Ollama was not running yet, the model was
          still loading, the machine was asleep -- and treating it as a
          settled answer for the full 30 days means one bad startup
          permanently blinds capability-aware selection for that model.
          ``probed_at`` is stamped on failure precisely so this retry can be
          measured, so a short backoff (``_FAILED_PROBE_RETRY_HOURS``) is
          used rather than the full age bound.

        A provider that reports no digest at all is treated as *unchanged*
        by the digest test, leaving the age bound as the only trigger — the
        safe default, since re-probing every boot would cost ~14s for no
        information.

        A **missing or unparseable** ``probed_at`` is deliberately treated as
        *trustworthy*, not stale.  Two reasons: a profile written by an older
        CoraCortex has no timestamp at all, and re-probing the entire fleet
        once after an upgrade would cost ~14s of startup; and a corrupt
        timestamp is not evidence that the routing answer is wrong.  The
        digest test still applies, so a genuinely replaced model is caught.
        """
        # Digest comparison only applies when BOTH sides know a digest;
        # otherwise there is nothing to compare and age decides.
        if digest and getattr(profile, "digest", "") \
                and digest != profile.digest:
            return True

        stamp = getattr(profile, "probed_at", None)
        if not stamp:
            return False
        try:
            probed = datetime.fromisoformat(str(stamp))
        except (TypeError, ValueError):
            return False
        if probed.tzinfo is None:
            probed = probed.replace(tzinfo=timezone.utc)

        age = datetime.now(timezone.utc) - probed
        if getattr(profile, "probe_failed", False):
            return age.total_seconds() > _FAILED_PROBE_RETRY_HOURS * 3600
        return age.total_seconds() / 86400.0 > _PROBE_MAX_AGE_DAYS

    def _resolve_profile(
        self,
        route_name: str,
        route: ModelRoute,
        reported: dict[str, bool],
        digest: str = "",
    ) -> None:
        """Resolve the routing profile for one route.

        Runs the expensive inference probe (real model calls) only when the
        stored profile is missing, stale, or refers to different model
        bytes.  Otherwise the cached routing flags are reused.

        The gate is deliberately asymmetric — **digest change OR age**, and
        never "capabilities look different":

        * A digest change (``ollama pull``, a re-tag) means the weights are
          different, so the old routing answer may no longer hold.
        * The age bound re-probes periodically, which is what eventually
          picks up an **Ollama upgrade** that teaches a model new
          capabilities.  Upgrades change reported capabilities without
          changing any digest, so digest alone would never notice.
        * Conversely, nothing reprobes *because* capabilities changed.  An
          upgrade mostly *adds* capabilities (vision, tools), and the user
          has already configured models for the jobs they actually run — so
          a newly-capable model stays unused until it is deliberately
          reassigned.  Waiting up to 30 days for that is harmless, whereas
          reprobing on every boot costs ~14s every time.

        Delete ``data/model_profiles.json`` to force a full reprobe.
        """
        profile = self._profiles.get(f"{route.provider}/{route.model}")

        if profile is not None and self._probe_is_stale(profile, digest):
            if profile.digest != digest:
                reason = "model changed"
            elif getattr(profile, "probe_failed", False):
                reason = f"last probe failed >{_FAILED_PROBE_RETRY_HOURS}h ago"
            else:
                reason = f"probe older than {_PROBE_MAX_AGE_DAYS}d"
            logger.info(
                "[model_profiles] Re-probing %s: %s",
                profile.key, reason,
            )
            profile = None

        if profile is None:
            provider_cfg = self._providers.get(route.provider)
            if provider_cfg is None:
                # An unknown provider is a configuration error, not a probe
                # failure, and the two must not be conflated.  Probing it
                # anyway is actively harmful: ``detect_profile`` builds an
                # OpenAI client from whatever base_url it is handed, so a
                # provider with no base_url configured gets probed against
                # api.openai.com with the placeholder key "ollama" — a 401
                # that reads like a credentials problem and hides the real
                # cause entirely.
                logger.error(
                    "[model_profiles] Route '%s' names provider '%s', which "
                    "is not in `providers:` — refusing to probe it. Add the "
                    "provider to config, or point the route at one that "
                    "exists.",
                    route_name, route.provider,
                )
                self._mark_unknown(route_name)
                return
            base_url = provider_cfg.base_url or ""
            api_key = provider_cfg.resolve_api_key() or ""
            if not base_url and not api_key:
                # Same hazard as above: no endpoint and no key means the
                # client would silently default to OpenAI.  Say so instead.
                logger.error(
                    "[model_profiles] Provider '%s' (route '%s') has neither "
                    "a base_url nor a resolvable API key — refusing to probe, "
                    "because an empty config would otherwise be probed "
                    "against OpenAI with a placeholder key.",
                    route.provider, route_name,
                )
                self._mark_unknown(route_name)
                return
            profile = detect_profile(
                route.provider, route.model, base_url, api_key
            )
            if profile is None:
                # Probe failed.  Record the failure so it is retried on a
                # short backoff (``_FAILED_PROBE_RETRY_HOURS``) rather than
                # being believed for the full 30-day success bound — most
                # failures are the provider not being up yet, and treating
                # that as a settled answer would leave the model
                # capability-blind for a month.  A genuinely broken
                # endpoint is still not re-probed on every startup.
                # Native routing is the safe default.  Startup must never
                # abort because a model could not be probed.
                self._profiles.set(ModelProfile(
                    provider=route.provider,
                    model=route.model,
                    reported_capabilities=dict(reported),
                    probed_at=datetime.now(timezone.utc).isoformat(
                        timespec="seconds"),
                    digest=digest,
                    probe_failed=True,
                ))
                logger.warning(
                    "[model_profiles] Probe failed for %s/%s — capabilities "
                    "are UNKNOWN, not absent. Falling back to the safe "
                    "default (no vision/tools) until a later probe succeeds.",
                    route.provider, route.model,
                )
                self._mark_unknown(route_name)
                return
            # Carry the digest across so the next boot can compare against
            # it.  Guarded because a test may stub detect_profile with a
            # non-dataclass, and attaching the digest is best-effort.
            try:
                profile = replace(profile, digest=digest)
            except TypeError:
                logger.debug(
                    "[model_profiles] Could not attach digest to probe "
                    "result for %s/%s", route.provider, route.model,
                )
            self._profiles.set(profile)
            logger.info(
                "[model_profiles] Probed %s/%s: routing_fallback=%s execution_fallback=%s",
                route.provider, route.model,
                profile.text_routing_fallback, profile.text_execution_fallback,
            )
        else:
            # Refresh the cheap metadata; rewrite only on drift.  The digest
            # is always carried forward, so a provider that reports one later
            # does not look like a spurious "changed" on every boot.  The
            # probe_failed marker is carried too, so refreshing reported
            # capabilities does not turn a cached failure into a fresh
            # (expensive) probe on the next startup.
            if (profile.reported_capabilities != reported
                    or profile.digest != digest):
                self._profiles.set(ModelProfile(
                    provider=profile.provider,
                    model=profile.model,
                    text_routing_fallback=profile.text_routing_fallback,
                    text_execution_fallback=profile.text_execution_fallback,
                    reported_capabilities=dict(reported),
                    probed_at=profile.probed_at,
                    digest=digest,
                    probe_failed=profile.probe_failed,
                ))
                logger.info(
                    "[model_profiles] Updated reported capabilities for %s",
                    profile.key,
                )

        self._routing[route_name] = (
            profile.text_routing_fallback,
            profile.text_execution_fallback,
        )

    def _warm_catalogue(self, provider: str) -> dict[str, dict[str, Any]]:
        """Fetch (once) and cache the model catalogue for *provider*.

        This is the single-call optimisation: every route on a provider
        shares one ``/api/tags`` response, so resolving five routes costs one
        HTTP request instead of five.
        """
        if provider in self._catalogues:
            return self._catalogues[provider] or {}

        provider_cfg = self._providers.get(provider)
        if provider_cfg is None:
            logger.debug(
                "No provider config for %r, assuming no capabilities", provider
            )
            self._catalogues[provider] = None
            return {}

        base_url = provider_cfg.base_url or ""
        if not base_url:
            self._catalogues[provider] = None
            return {}

        catalogue = _query_ollama_tags(base_url)
        self._catalogues[provider] = catalogue or {}
        return self._catalogues[provider] or {}

    def _entry_for(self, route: ModelRoute) -> dict[str, Any] | None:
        """Return the catalogue entry for *route*'s model, or ``None``."""
        return self._warm_catalogue(route.provider).get(route.model)

    def _fetch_reported(self, route: ModelRoute) -> dict[str, bool]:
        """Reported capabilities for *route*'s model.

        Reads the provider catalogue already fetched by
        :meth:`_warm_catalogue`, so this is a dict lookup rather than a
        round-trip.  Falls back to all-False when the model is unknown or the
        provider could not be reached.
        """
        entry = self._entry_for(route)
        if entry is None:
            return {"vision": False, "tools": False, "audio": False, "tts": False}
        return _extract_reported_capabilities(entry)

    def _fetch_digest(self, route: ModelRoute) -> str:
        """Content digest for *route*'s model, or ``""`` if unavailable.

        Empty means "the provider tells us nothing", which the staleness
        check treats as *unchanged* rather than as a forced re-probe.
        """
        entry = self._entry_for(route)
        return str(entry.get("digest", "")) if entry else ""

    @staticmethod
    def _intersect(
        route: ModelRoute,
        reported: dict[str, bool],
    ) -> ModelCapabilities:
        """Intersect reported capabilities with YAML overrides.

        Rule: **disabled wins**.  A capability is enabled only if:
        1. The model reports it, AND
        2. The YAML override doesn't disable it.

        ``probed`` records which names were actually present in
        ``reported``.  A missing key is UNKNOWN, not False — see
        ``ModelCapabilities``.  The booleans still fail closed (unknown
        -> False) so nothing that depends on them changes behaviour; the
        tri-state is available to callers that need to tell the
        difference, chiefly the fallback walk.
        """
        probed = frozenset(reported)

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
            probed=probed,
        )
