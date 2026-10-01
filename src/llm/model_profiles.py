"""Per-model routing profiles: native tool calls vs. text JSON envelope.

Why this exists
---------------
The startup capability probe in :mod:`src.llm.capability_resolver` reads
metadata from Ollama's ``/api/show``.  That tells us the model *claims*
tool support, but not *how* it emits tool calls.  Some local models return
a proper ``tool_calls`` array; others ignore the ``tools`` parameter and
reply with a strict JSON envelope in ordinary text content:

    {"tool_name": "load_skill", "arguments": {"name": "calculator"}}

The second form is handled by ``text_tool_calls`` in
:class:`src.llm.llmrequest.ChatAgent`.  This module detects which form a
given model uses and caches the answer.

The probe is *inference*, not metadata — it costs a real model call.  It
therefore runs **once per ``(provider, model)`` pair** and the result is
persisted to ``data/model_profiles.json``.  Unlike ``/api/show`` (which is
cheap), the probe is skipped on subsequent boots when a profile exists.

Two phases are detected independently, because a model can route natively
yet fail to execute natively:

- ``text_routing_fallback``   — the routing phase (selecting a skill).
- ``text_execution_fallback`` — the execution phase (calling a real tool).

The execution probe only runs when the routing probe already showed
fallback, so the common native case costs a single inference call.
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

from openai import OpenAI

logger = logging.getLogger(__name__)


_DEFAULT_PROFILE_PATH = Path("./data/model_profiles.json")
_PROBE_TIMEOUT = 120  # seconds — a cold local model can be slow to load

# Set CORA_SKIP_ROUTING_PROBE=1 to skip the inference probe entirely and
# treat every model as native (falls back to the cheap /api/show path only).
_SKIP_PROBE_ENV = "CORA_SKIP_ROUTING_PROBE"


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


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
    # Raw /api/show capabilities: vision / tools / audio / tts.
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
    # every single startup.  See CapabilityResolver._resolve_profile.
    probe_failed: bool = False

    @property
    def key(self) -> str:
        """Store key.  Includes the provider so two providers serving the
        same model name cannot collide (unlike the reference testbed, which
        keys on the bare model name)."""
        return f"{self.provider}/{self.model}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text_routing_fallback": self.text_routing_fallback,
            "text_execution_fallback": self.text_execution_fallback,
            "reported_capabilities": dict(self.reported_capabilities),
            "probed_at": self.probed_at,
            "digest": self.digest,
            "probe_failed": self.probe_failed,
        }

    @classmethod
    def from_dict(cls, provider: str, model: str, data: dict[str, Any]) -> "ModelProfile":
        caps = data.get("reported_capabilities") or {}
        return cls(
            provider=provider,
            model=model,
            text_routing_fallback=bool(data.get("text_routing_fallback", False)),
            text_execution_fallback=bool(data.get("text_execution_fallback", False)),
            reported_capabilities={k: bool(v) for k, v in caps.items()},
            probed_at=data.get("probed_at"),
            digest=str(data.get("digest", "") or ""),
            probe_failed=bool(data.get("probe_failed", False)),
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
        return _stamp(ModelProfile(
            provider=provider, model=model,
            text_routing_fallback=False,
            text_execution_fallback=False,
        ))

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

    return _stamp(ModelProfile(
        provider=provider, model=model,
        text_routing_fallback=True,
        text_execution_fallback=not native_execution,
    ))


def _stamp(profile: ModelProfile) -> ModelProfile:
    """Attach a UTC ``probed_at`` timestamp."""
    return replace(
        profile,
        probed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
