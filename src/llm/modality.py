from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, Mapping


class InteractionMode(str, Enum):
    CHAT = "chat"
    PROCESS = "process"
    VISION = "vision"
    SPEECH = "speech"
    VIDEO = "video"
    UNKNOWN = "unknown"


class InputModality(str, Enum):
    TEXT = "text"
    DOCUMENT = "document"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    UNKNOWN = "unknown"


class ProcessingTier(str, Enum):
    FAST = "fast"
    STANDARD = "standard"
    COMPLEX = "complex"


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    model: str
    tier: ProcessingTier = ProcessingTier.STANDARD
    # Capability overrides from YAML (None = not specified, True/False = override)
    vision: bool | None = None
    tools_enabled: bool | None = None
    # Explicit allow-list from YAML.  None = every tool is allowed
    # (subject to tools_enabled and tools_disallowed).  A ``"*"`` wildcard
    # entry is also accepted and means "every tool, including ones added in
    # the future"; :meth:`effective_tools` normalises it to None.
    tools_allowed: tuple[str, ...] | None = None
    tools_disallowed: tuple[str, ...] = field(default_factory=tuple)
    audio: bool | None = None
    tts: bool | None = None

    def effective_tools(self) -> tuple[str, ...] | None:
        """Resolve the allow-list against the deny-list.

        Semantics — **disallowed wins**, matching the existing
        "disabled wins" rule used for the boolean capability overrides:

        * ``tools_enabled is False``  -> the caller must treat tools as
          unavailable entirely (enforced by the capability resolver).
        * ``tools_allowed is None``   -> no allow-list; only the deny-list
          applies.
        * ``tools_allowed == ("*",)`` -> same as None: every tool is allowed
          (including tools added later), minus the deny-list.  This is the
          explicit spelling of "no allow-list" for configs that want to state
          the intent, and it costs no new code path because it collapses onto
          the existing deny-only branch.
        * ``tools_allowed == ()``     -> no tools at all.
        * both set                   -> the allow-list is narrowed by the
          deny-list, so a name present in *both* is **excluded**.

        Returns the allow-list to intersect with (None means "no
        allow-list"); the caller resolves it through the registry.
        """
        if self.tools_allowed is None:
            return None
        # A wildcard collapses onto the deny-only path so "disallowed wins"
        # still applies to it.
        if "*" in self.tools_allowed:
            return None
        if not self.tools_disallowed:
            return self.tools_allowed
        blocked = set(self.tools_disallowed)
        return tuple(name for name in self.tools_allowed if name not in blocked)


@dataclass(frozen=True)
class ModelCapabilities:
    """Resolved effective capabilities for a model after intersection of
    reported (from /api/show) and YAML overrides.

    The rule is: **disabled wins**.  If either the model doesn't report
    a capability or the YAML override disables it, the result is disabled.

    ``probed`` is the tri-state fix (Phase 4.4).  A boolean cannot tell
    *"the provider said no"* from *"we never found out"* — and those
    demand opposite responses.  An unreachable Ollama and a text-only
    model both produced ``vision=False``, so a misconfiguration was
    indistinguishable from a genuine limitation, and fallback decisions
    made on that data were wrong in ways that were hard to diagnose.

    ``probed`` holds the capability names whose value was actually
    observed.  A name absent from it is **unknown**, not false:

        * known and False -> a real limitation; substitute a different
          model rather than retrying.
        * unknown         -> the probe failed or never ran; warn, and keep
          failing closed, which is the safe default.
    """
    provider: str
    model: str
    vision: bool = False
    tools: bool = False
    # Allow-list already narrowed by the deny-list (see
    # ModelRoute.effective_tools).  None = no allow-list.
    tools_allowed: tuple[str, ...] | None = None
    tools_disallowed: tuple[str, ...] = field(default_factory=tuple)
    audio: bool = False
    tts: bool = False
    #: Capability names actually observed by a probe.  Empty means the
    #: probe failed or never ran, so every capability is UNKNOWN.
    probed: frozenset[str] = frozenset()

    def is_known(self, capability: str) -> bool:
        """True when *capability* was actually probed.

        ``False`` means unknown — which is not the same as the capability
        being absent.  See the class docstring.
        """
        return capability in self.probed

    def supports(self, capability: str) -> bool | None:
        """Tri-state support: True, False, or None for unknown.

        The single accessor callers should use.  Returning ``None`` for
        unknown is what stops an unreachable provider from being
        indistinguishable from a model that genuinely lacks the feature.
        """
        if capability not in self.probed:
            return None
        return bool(getattr(self, capability, False))

    @property
    def probe_failed(self) -> bool:
        """True when nothing was successfully probed."""
        return not self.probed


@dataclass(frozen=True)
class LLMPermissionRequest:
    """Request to call an LLM with specific capability requirements.

    The single entry point for LLM calls accepts this object and
    resolves the best model that satisfies the requirements.

    Parameters
    ----------
    model_category:
        The routing category (e.g. "analysis", "synthesis", "vision").
    vision:
        Whether the caller needs vision capability.
    tools:
        Whether the caller needs tool-calling capability at all.
    requested_tools:
        Specific tools the caller wants enabled (e.g.
        ["read_file", "write_file"]).  ``None`` or empty list means
        no tools are needed — tool schemas won't be included in the
        LLM context.
    disallowed:
        Caller-level restrictions applied on top of ``requested_tools``.
        This is where a plugin's ``tools.disallowed`` arrives; see
        ``PluginToolPolicy.to_permission_request``.
    audio:
        Whether the caller needs audio capability.
    tts:
        Whether the caller needs text-to-speech capability.
    skill_session:
        Per-conversation active-skill state.  ``None`` always routes.
        ``TTL`` comes from ``skill_docs.session_ttl`` in app.yaml.
    time_state:
        Per-conversation clock for the ``[now: ...]`` header.  ``None``
        emits a ``now``-only header with no fabricated elapsed value.
    time_awareness:
        ``TimeAwarenessConfig``; ``None`` falls back to enabled defaults.
    """
    model_category: str  # e.g. "analysis", "synthesis", "vision"
    vision: bool = False
    tools: bool = False
    requested_tools: list[str] | None = None
    disallowed: list[str] | None = None  # caller-level restrictions (e.g. from plugin config)
    audio: bool = False
    tts: bool = False
    # Per-conversation active-skill state.  When supplied, a skill that is
    # already loaded skips the routing phase.  ``None`` always routes.
    # The two-phase skill flow itself is triggered by requesting the
    # ``load_skill`` tool in ``requested_tools`` — no separate flag.
    skill_session: Any = None
    # Per-conversation time tracking for the [now: ...] header.  Owned by
    # the conversation layer like ``skill_session`` — never a module-level
    # singleton, or two concurrent conversations would share a last-turn
    # time.  ``None`` emits a ``now``-only header (no fabricated elapsed).
    time_state: Any = None
    # ``TimeAwarenessConfig``; ``None`` falls back to enabled defaults.
    time_awareness: Any = None
    # Workflow-instance key this call's token spend is attributed to, and a
    # free-form step label.  Both travel on the request — rather than being
    # read off a global — so a multi-step orchestrator can be asked what
    # *it* cost rather than only what the app has cost in total.  See
    # :mod:`src.llm.usage`.
    usage_scope: str = ""
    usage_label: str = ""


@dataclass(frozen=True)
class ExecutionPlan(Mapping[str, Any]):
    interaction_mode: InteractionMode = InteractionMode.UNKNOWN
    input_modality: InputModality = InputModality.TEXT
    processing_tier: ProcessingTier = ProcessingTier.FAST
    model_route: ModelRoute | None = None
    search_type: str = "document_search"
    reasoning: str = ""
    keywords_to_search: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.interaction_mode, InteractionMode):
            object.__setattr__(self, "interaction_mode", InteractionMode(self.interaction_mode))
        if not isinstance(self.input_modality, InputModality):
            object.__setattr__(self, "input_modality", InputModality(self.input_modality))
        if not isinstance(self.processing_tier, ProcessingTier):
            object.__setattr__(self, "processing_tier", ProcessingTier(self.processing_tier))
        if self.search_type not in {"document_search", "web_search", "hybrid", "none"}:
            raise ValueError(f"Unsupported search type: {self.search_type}")
        if not isinstance(self.keywords_to_search, tuple):
            object.__setattr__(self, "keywords_to_search", tuple(self.keywords_to_search))

    def __getitem__(self, key: str) -> Any:
        return {
            "interaction_mode": self.interaction_mode.value,
            "input_modality": self.input_modality.value,
            "processing_tier": self.processing_tier.value,
            "model_route": self.model_route,
            "search_type": self.search_type,
            "reasoning": self.reasoning,
            "keywords_to_search": list(self.keywords_to_search),
        }[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("interaction_mode", "input_modality", "processing_tier", "model_route", "search_type", "reasoning", "keywords_to_search"))

    def __len__(self) -> int:
        return 7

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], model_route: ModelRoute | None = None) -> "ExecutionPlan":
        return cls(
            interaction_mode=data.get("interaction_mode", InteractionMode.UNKNOWN),
            input_modality=data.get("input_modality", InputModality.TEXT),
            processing_tier=data.get("processing_tier", ProcessingTier.FAST),
            model_route=data.get("model_route", model_route),
            search_type=data.get("search_type", "document_search"),
            reasoning=data.get("reasoning", data.get("explanation", "")),
            keywords_to_search=tuple(data.get("keywords_to_search", ())),
        )