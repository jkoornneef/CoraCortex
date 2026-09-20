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
    tools_disallowed: tuple[str, ...] = field(default_factory=tuple)
    audio: bool | None = None
    tts: bool | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    """Resolved effective capabilities for a model after intersection of
    reported (from /api/show) and YAML overrides.

    The rule is: **disabled wins**.  If either the model doesn't report
    a capability or the YAML override disables it, the result is disabled.
    """
    provider: str
    model: str
    vision: bool = False
    tools: bool = False
    tools_disallowed: tuple[str, ...] = field(default_factory=tuple)
    audio: bool = False
    tts: bool = False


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
    audio:
        Whether the caller needs audio capability.
    tts:
        Whether the caller needs text-to-speech capability.
    """
    model_category: str  # e.g. "analysis", "synthesis", "vision"
    vision: bool = False
    tools: bool = False
    requested_tools: list[str] | None = None
    disallowed: list[str] | None = None  # caller-level restrictions (e.g. from plugin config)
    audio: bool = False
    tts: bool = False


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