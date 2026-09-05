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
        if self.search_type not in {"document_search", "web_search", "hybrid"}:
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