"""Model probe: tool-calling style, capabilities, facts, think toggle.

Consolidated out of ``src/llm/model_profiles.py`` and the probing half of
``src/llm/capability_resolver.py`` (plan Phase 2, TASK-011).  The probe
answers questions about a *model* — they travel in
``data/model_profiles.json`` and are shared across hosts.  Anything
measured on *hardware* (speed, footprint, load time) belongs in the
per-host routing plan files instead, never here.

What is probed
--------------
1. **Tool-calling style** (inference, expensive): native ``tool_calls``
   array vs. a strict text JSON envelope.  Two phases — routing and
   execution — detected independently, because a model can route natively
   yet fail to execute natively.
2. **Reported capabilities** (cheap metadata, merged in by the resolver
   from ``/api/tags``): vision / tools / audio / tts.
3. **``thinking``**: read from Ollama's reported capabilities, where
    available.  For providers without that metadata, an inference probe
    checks whether ``think: false`` is accepted; acceptance alone does not
    prove the model honors the parameter.
4. **``facts``** (cheap metadata from ``/api/show``): ``family``,
   ``param_size``, ``quant``, ``native_ctx``, ``embedding``.  These cost a
   per-model round-trip, so — like the inference probe — they are fetched
   only when a probe (re)runs: on a missing profile, a digest change, or
   the age bound.  Between probes they ride along untouched.

Re-probe rules
--------------
A stored profile is re-probed when the digest changed, or when it is older
than :func:`max_age_days` (default 30, env ``CORA_PROFILE_MAX_AGE_DAYS``),
or when the last probe failed and its short backoff has elapsed.  The env
var is read at *call* time — an import-time constant would make a runtime
override silently do nothing.

``CORA_SKIP_ROUTING_PROBE=1`` still skips every inference call (routing,
execution and thinking) and returns the bare default profile; facts are
skipped with them because they share the probe cadence by design.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

logger = logging.getLogger(__name__)


_DEFAULT_PROFILE_PATH = Path("./data/model_profiles.json")
_PROBE_TIMEOUT = 120  # seconds — a cold local model can be slow to load

# Set CORA_SKIP_ROUTING_PROBE=1 to skip the inference probe entirely and
# treat every model as native (falls back to the cheap /api/tags path only).
_SKIP_PROBE_ENV = "CORA_SKIP_ROUTING_PROBE"

# How long a routing-probe result stays trusted when the model bytes have
# not changed.  This is the bound that eventually notices an **Ollama
# upgrade** — upgrades add capabilities without altering any digest, so the
# digest check alone would never fire.
_DEFAULT_MAX_AGE_DAYS = 30
_MAX_AGE_ENV = "CORA_PROFILE_MAX_AGE_DAYS"

# How long to wait before retrying a probe that *failed*.  Much shorter
# than the success bound, because a failure is normally transient (the
# provider was not up yet) rather than a settled answer about the model.
_FAILED_PROBE_RETRY_HOURS = 6


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def max_age_days() -> int:
    """Probe age bound in days (env ``CORA_PROFILE_MAX_AGE_DAYS``).

    Read at call time so tests and operators can change it without an
    import-order surprise; a non-positive or non-numeric value falls back
    to the default.
    """
    raw = os.getenv(_MAX_AGE_ENV, "").strip()
    if not raw:
        return _DEFAULT_MAX_AGE_DAYS
    try:
        value = int(float(raw))
    except ValueError:
        logger.warning("%s=%r is not a number — using %d", _MAX_AGE_ENV, raw, _DEFAULT_MAX_AGE_DAYS)
        return _DEFAULT_MAX_AGE_DAYS
    return value if value > 0 else _DEFAULT_MAX_AGE_DAYS


# ---------------------------------------------------------------------------
# ModelProfile
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelProfile:
    """Routing characteristics for one ``(provider, model)`` pair."""

    provider: str
    model: str
    # True when the model emits tool calls as a text JSON envelope rather
    # than a native ``tool_calls`` array.
    text_routing_fallback: bool = False
    text_execution_fallback: bool = False
    # Raw /api/show capabilities: vision / tools / audio / tts, plus the
    # probed ``thinking`` toggle (added 2026-10-09, additive — old files
    # simply lack the key and readers treat absent as unknown/False).
    reported_capabilities: dict[str, bool] = field(default_factory=dict)
    probed_at: str | None = None
    # Ollama's content digest for the installed model, when the provider
    # reports one.  This is the cheap "did the model change?" signal: it
    # changes on `ollama pull` or a re-tag, and lets the expensive routing
    # probe be skipped when nothing has moved.
    digest: str = ""
    # True when the last probe attempt failed (bad credentials, model
    # rejects tool calls, provider unreachable).  The record is still
    # written, with native-tool routing as the safe default, so a model
    # that reliably fails is retried on the normal schedule instead of on
    # every single startup.
    probe_failed: bool = False
    # Hardware/model facts from /api/show (additive 2026-10-09):
    # family, param_size, quant, native_ctx, embedding.  Empty for
    # providers without a /api/show endpoint (cloud) or when the read
    # failed — facts are best-effort metadata, never a probe failure.
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Store key.  Includes the provider so two providers serving the
        same model name cannot collide."""
        return f"{self.provider}/{self.model}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text_routing_fallback": self.text_routing_fallback,
            "text_execution_fallback": self.text_execution_fallback,
            "reported_capabilities": dict(self.reported_capabilities),
            "probed_at": self.probed_at,
            "digest": self.digest,
            "probe_failed": self.probe_failed,
            "facts": dict(self.facts),
        }

    @classmethod
    def from_dict(cls, provider: str, model: str, data: dict[str, Any]) -> "ModelProfile":
        caps = data.get("reported_capabilities") or {}
        facts = data.get("facts") or {}
        return cls(
            provider=provider,
            model=model,
            text_routing_fallback=bool(data.get("text_routing_fallback", False)),
            text_execution_fallback=bool(data.get("text_execution_fallback", False)),
            reported_capabilities={k: bool(v) for k, v in caps.items()},
            probed_at=data.get("probed_at"),
            digest=str(data.get("digest", "") or ""),
            probe_failed=bool(data.get("probe_failed", False)),
            facts=dict(facts) if isinstance(facts, dict) else {},
        )


# ---------------------------------------------------------------------------
# ModelProfileStore — persistence
# ---------------------------------------------------------------------------

class ModelProfileStore:
    """JSON-backed store of :class:`ModelProfile` records.

    File shape::

        {"models": {"ollama/llama3.1:8b": { ...profile fields... }}}

    A missing file is not an error — the store starts empty and is created
    on first save.  Saves are atomic (temp file + replace) so a crash
    mid-write cannot corrupt an existing cache.
    """

    def __init__(self, path: Path | str | None = None, *, persistent: bool = True):
        self.path = Path(path) if path is not None else _DEFAULT_PROFILE_PATH
        self.persistent = persistent
        self._profiles: dict[str, ModelProfile] = {}
        self._dirty = False
        self._loaded = False

    # -- loading -----------------------------------------------------------

    def load(self) -> None:
        """Read the store from disk.  Missing/unreadable file → empty store."""
        self._loaded = True
        if not self.persistent or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "[model_profiles] Could not read %s (%s) — starting empty.",
                self.path, exc,
            )
            return

        for key, data in (raw.get("models") or {}).items():
            if not isinstance(data, dict):
                continue
            provider, _, model = key.partition("/")
            if not model:
                logger.warning(
                    "[model_profiles] Ignoring malformed key %r (expected 'provider/model')",
                    key,
                )
                continue
            profile = ModelProfile.from_dict(provider, model, data)
            self._profiles[profile.key] = profile
        logger.info(
            "[model_profiles] Loaded %d cached profile(s) from %s",
            len(self._profiles), self.path,
        )

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    # -- accessors ---------------------------------------------------------

    def get(self, key: str) -> ModelProfile | None:
        """Return the cached profile for ``provider/model`` (or a bare model
        name), or ``None`` if it has not been probed yet."""
        self._ensure_loaded()
        if key in self._profiles:
            return self._profiles[key]
        # Allow lookup by bare model name for convenience (first match wins).
        bare = key.rpartition("/")[2] or key
        for profile in self._profiles.values():
            if profile.model == bare:
                return profile
        return None

    def set(self, profile: ModelProfile) -> None:
        """Store a profile in memory.  Call :meth:`save` to persist."""
        self._ensure_loaded()
        self._profiles[profile.key] = profile
        self._dirty = True

    def all(self) -> dict[str, ModelProfile]:
        self._ensure_loaded()
        return dict(self._profiles)

    @property
    def dirty(self) -> bool:
        return self._dirty

    # -- saving ------------------------------------------------------------

    def save(self) -> None:
        """Write the store to disk atomically.  No-op for a non-persistent
        store or when nothing changed."""
        if not self.persistent or not self._dirty:
            return
        payload = {
            "models": {k: v.to_dict() for k, v in sorted(self._profiles.items())}
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: temp file in the same directory, then replace.
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=".model_profiles-", suffix=".tmp"
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_name, self.path)
        except Exception:
            # Clean up the temp file if anything went wrong.
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._dirty = False
        logger.info(
            "[model_profiles] Wrote %d profile(s) to %s", len(self._profiles), self.path,
        )


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------

_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "No-op probe tool. Call it once.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}

# The two phases are probed with *different* prompts, because in the real
# system the two phases use different system prompts and a model can behave
# differently under each.  The routing prompt is constrained (pick from a
# catalog, emit only a tool call); the execution prompt is a plain assistant
# turn that may use tools.
_ROUTING_PROBE = (
    "You select exactly one capability for the user's request. "
    "Use the catalog to choose a matching one, then call ping. "
    "Do not answer the user's request yourself. "
    "Do not write explanatory text."
)
_EXECUTION_PROBE = (
    "You are a helpful assistant. When a tool is needed, call ping. "
    "Do not write explanatory text."
)


def _make_probe_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(
        base_url=base_url or None,
        api_key=api_key or "ollama",
        timeout=float(_PROBE_TIMEOUT),
        max_retries=0,
    )


def _parse_text_tool_call(content: str | None) -> tuple[str, dict[str, Any]] | None:
    """Strict envelope parser.  The *entire* content must be a JSON object
    with exactly the keys ``tool_name`` and ``arguments``."""
    if not content:
        return None
    try:
        call = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or set(call) != {"tool_name", "arguments"}:
        return None
    name, arguments = call["tool_name"], call["arguments"]
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


def _probe_phase(
    client: OpenAI,
    model: str,
    *,
    system: str,
    accept_envelope: bool,
) -> bool:
    """Issue one tool-enabled call and report whether it called a tool.

    Returns ``True`` if the model produced a usable tool call (native array,
    or — when *accept_envelope* is set — a text JSON envelope).  ``False``
    means the model produced neither, i.e. the call failed.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Please help with the request."},
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": [_PROBE_TOOL],
        "tool_choice": "auto",
        "temperature": 0.0,
    }
    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message

    if message.tool_calls:
        return True
    if accept_envelope and _parse_text_tool_call(message.content) is not None:
        return True
    return False


def _probe_thinking(client: OpenAI, model: str) -> bool:
    """Does the model *accept* ``think: false``?

    Acceptance is recorded, not semantics: a model that silently ignores
    the parameter still answers the call, so this measures "safe to send
    the toggle", which is exactly what the routing optimizer needs to keep
    a think-off contract on a substituted model.

    Cheapest possible call (one short prompt, no tools).  Any failure —
    rejected parameter, transport error — is ``False``: the safe answer for
    a profile that requires thinking off is "assume the toggle is not
    available" rather than "assume it worked".
    """
    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            temperature=0.0,
            extra_body={"think": False},
        )
        return True
    except Exception as exc:  # noqa: BLE001 — probe must never raise
        logger.debug(
            "[model_profiles] think:false not accepted by %s/%s: %s",
            getattr(client, "base_url", "?"), model, exc,
        )
        return False


def _facts_from_show(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the ``facts`` block from an ``/api/show`` response.

    Handles two Ollama response shapes: the legacy ``modelinfo`` dict with
    ``general.*`` keys, and the newer one that moved metadata to a top-level
    ``details`` dict (family / parameter_size / quantization_level) with the
    context length under ``<family>.context_length`` in ``model_info``.
    """
    info = payload.get("modelinfo") or {}
    model_info = payload.get("model_info") or {}
    details = payload.get("details") or {}
    caps = payload.get("capabilities") or []
    if isinstance(caps, str):
        caps = [caps]
    if not isinstance(caps, (list, tuple, set)):
        caps = []

    def _first(*keys: str) -> Any:
        for key in keys:
            value = info.get(key)
            if value:
                return value
        return None

    facts: dict[str, Any] = {}
    family = _first("general.family") or details.get("family")
    if family:
        facts["family"] = str(family)
    param_size = _first("general.parameter_size") or details.get("parameter_size")
    if param_size:
        facts["param_size"] = str(param_size)
    quant = _first("general.quantization_level") or details.get("quantization_level")
    if quant:
        facts["quant"] = str(quant)
    native_ctx = model_info.get("general.context_length")
    if not isinstance(native_ctx, (int, float)) and family:
        # Newer Ollama: llama.context_length / qwen2.context_length / ...
        native_ctx = model_info.get(f"{family}.context_length")
    if isinstance(native_ctx, (int, float)):
        facts["native_ctx"] = int(native_ctx)
    facts["embedding"] = "embedding" in caps
    # Additive (2026-10-12): full capability list for the model-metrics CSV
    # (completion/vision/tools/thinking/insert...). Old consumers ignore it.
    facts["capabilities"] = sorted(str(cap) for cap in caps)
    return facts


def fetch_show_facts(base_url: str, model: str) -> dict[str, Any]:
    """Best-effort ``facts`` block from Ollama's ``/api/show``.

    Returns ``{}`` when the endpoint does not exist (cloud providers) or
    the read fails — facts are metadata, never a probe failure.  The ``/v1``
    suffix of a compat base URL is stripped to reach the native API.
    """
    if not base_url:
        return {}
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/api/show"
    try:
        with httpx.Client(timeout=httpx.Timeout(10.0, connect=2.0)) as client:
            resp = client.post(url, json={"model": model})
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001 — best-effort metadata
        logger.debug("[model_profiles] No /api/show facts for %s: %s", model, exc)
        return {}
    if not isinstance(payload, dict):
        return {}
    return _facts_from_show(payload)


def detect_profile(
    provider: str,
    model: str,
    base_url: str,
    api_key: str = "",
) -> ModelProfile | None:
    """Probe a model and return its routing profile.

    Phase 1 probes the *routing* prompt for native tool calling.  If the
    model did not produce a native call, we retry the routing probe with
    envelope parsing enabled to distinguish "needs fallback" from "cannot
    call tools at all".  Only when the routing phase needs fallback do we run
    a second probe with the *execution* prompt, because a model can route
    natively yet fail to execute natively under a different prompt.

    On success the profile is enriched with the cheap additions (2026-10-09,
    plan Phase 2): the ``thinking`` capability and the ``facts`` block from
    ``/api/show``.  Ollama's reported capabilities are authoritative; other
    providers without that metadata use the think-toggle probe.  Enrichment
    is best-effort and never invalidates the routing profile itself.

    Returns ``None`` when the model could not be probed at all, so the
    caller can skip persistence (mirrors the reference testbed's guarantee
    that a failed probe never writes a profile).
    """
    if _env_bool(_SKIP_PROBE_ENV):
        logger.info(
            "[model_profiles] %s set — skipping routing probe for %s/%s",
            _SKIP_PROBE_ENV, provider, model,
        )
        return ModelProfile(provider=provider, model=model)

    try:
        client = _make_probe_client(base_url, api_key)
    except Exception as exc:
        logger.warning(
            "[model_profiles] Could not build probe client for %s/%s: %s",
            provider, model, exc,
        )
        return None

    # Phase 1 — routing, native only.
    try:
        native_routing = _probe_phase(
            client, model, system=_ROUTING_PROBE, accept_envelope=False
        )
    except Exception as exc:
        logger.warning(
            "[model_profiles] Routing probe failed for %s/%s: %s",
            provider, model, exc,
        )
        return None

    if native_routing:
        # Native routing — assume the execution phase behaves the same and
        # skip the second probe entirely.
        return _enrich(_stamp(ModelProfile(
            provider=provider, model=model,
            text_routing_fallback=False,
            text_execution_fallback=False,
        )), client=client, base_url=base_url)

    # Phase 1b — does routing fall back to a text envelope?
    try:
        envelope_routing = _probe_phase(
            client, model, system=_ROUTING_PROBE, accept_envelope=True
        )
    except Exception as exc:
        logger.warning(
            "[model_profiles] Envelope re-probe failed for %s/%s: %s",
            provider, model, exc,
        )
        return None

    if not envelope_routing:
        # No native call, no envelope — the model cannot drive tools here.
        logger.warning(
            "[model_profiles] %s/%s produced no usable tool call in either "
            "native or envelope form; not persisting a profile.",
            provider, model,
        )
        return None

    # Phase 2 — execution fallback, probed independently under the
    # execution prompt.
    try:
        native_execution = _probe_phase(
            client, model, system=_EXECUTION_PROBE, accept_envelope=False
        )
    except Exception as exc:
        logger.warning(
            "[model_profiles] Execution probe failed for %s/%s: %s",
            provider, model, exc,
        )
        return None

    return _enrich(_stamp(ModelProfile(
        provider=provider, model=model,
        text_routing_fallback=True,
        text_execution_fallback=not native_execution,
    )), client=client, base_url=base_url)


def _enrich(profile: ModelProfile, *, client: OpenAI, base_url: str) -> ModelProfile:
    """Attach thinking capability and show facts.

    Both are best-effort and must never turn a successful routing probe
    into a failure — the routing answer is what this function exists to
    produce; capability metadata and the toggle fallback are refinements.
    """
    facts = fetch_show_facts(base_url, profile.model)
    if profile.provider == "ollama":
        reported = facts.get("capabilities")
        thinking = "thinking" in reported if isinstance(reported, list) else False
    else:
        thinking = _probe_thinking(client, profile.model)
    caps = dict(profile.reported_capabilities)
    caps["thinking"] = thinking
    return replace(profile, reported_capabilities=caps, facts=facts)


def _stamp(profile: ModelProfile) -> ModelProfile:
    """Attach a UTC ``probed_at`` timestamp."""
    return replace(
        profile,
        probed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# ---------------------------------------------------------------------------
# Staleness — should this stored profile be re-probed?
# ---------------------------------------------------------------------------

def probe_is_stale(profile: Any, digest: str) -> bool:
    """True when *profile*'s routing probe can no longer be trusted.

    Three triggers:

    * **The model bytes changed.**  ``digest`` is the provider's content
      hash; a new value means ``ollama pull`` or a re-tag, so the model
      that was probed is not the model installed now.
    * **The probe has aged out.**  Older than :func:`max_age_days` (env
      ``CORA_PROFILE_MAX_AGE_DAYS``, default 30), which is what catches an
      Ollama upgrade that changed capability reporting without touching
      any digest.
    * **The last probe failed and enough time has passed.**  A failure is
      usually transient -- Ollama was not running yet, the model was still
      loading, the machine was asleep -- and treating it as a settled
      answer for the full 30 days means one bad startup permanently
      blinds capability-aware selection for that model.  ``probed_at`` is
      stamped on failure precisely so this retry can be measured, so a
      short backoff (``_FAILED_PROBE_RETRY_HOURS``) is used rather than
      the full age bound.

    A provider that reports no digest at all is treated as *unchanged* by
    the digest test, leaving the age bound as the only trigger -- the safe
    default, since re-probing every boot would cost ~14s for no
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
    return age.total_seconds() / 86400.0 > max_age_days()
