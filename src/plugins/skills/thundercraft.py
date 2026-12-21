"""Cora capability plugin for live ThunderCraft photo searches."""

from __future__ import annotations

import json
from typing import Any

from src.core.contracts import Evidence, EvidenceType, SkillCapability, SkillSchema
from src.plugins.skills.base import SkillPlugin
from src.thundercraft.client import ThunderCraftClient, ThunderCraftError


class ThunderCraftSearchSkill(SkillPlugin):
    """Search ThunderCraft's indexed photo database through its CLI."""

    def __init__(
        self,
        client: ThunderCraftClient,
        *,
        max_limit: int = 200,
    ) -> None:
        self._client = client
        self._max_limit = max_limit

    @property
    def name(self) -> str:
        return "thundercraft_search"

    @property
    def description(self) -> str:
        return (
            "Search the live ThunderCraft photo database for images by name, "
            "description, date, location, GPS, people, dimensions, quality, "
            "or file metadata. Returns exact photo paths without ingesting them."
        )

    def get_tool_schema(self) -> SkillSchema:
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Plain words or ThunderCraft filter words"},
                    "source": {"type": "string", "enum": ["database", "folder"], "default": "database"},
                    "folder": {"type": "string", "description": "Folder branch for database scope or folder-source search"},
                    "db": {"type": "string", "description": "Optional ThunderCraft photo_cache.db path"},
                    "recursive": {"type": "boolean", "default": False},
                    "taken_from": {"type": "string"},
                    "taken_to": {"type": "string"},
                    "modified_from": {"type": "string"},
                    "modified_to": {"type": "string"},
                    "extensions": {"type": "array", "items": {"type": "string"}},
                    "min_size": {"type": ["integer", "string"]},
                    "max_size": {"type": ["integer", "string"]},
                    "min_width": {"type": "integer"},
                    "max_width": {"type": "integer"},
                    "min_height": {"type": "integer"},
                    "max_height": {"type": "integer"},
                    "city": {"type": "string"},
                    "province": {"type": "string"},
                    "country": {"type": "string"},
                    "place": {"type": "string"},
                    "lat": {"type": "number"},
                    "lon": {"type": "number"},
                    "radius_km": {"type": "number"},
                    "has_gps": {"type": "boolean"},
                    "no_gps": {"type": "boolean"},
                    "has_description": {"type": "boolean"},
                    "no_description": {"type": "boolean"},
                    "people": {"type": ["string", "array"], "items": {"type": "string"}},
                    "blurry_min": {"type": "number"},
                    "subjectless_min": {"type": "number"},
                    "orientation": {"type": "string", "enum": ["portrait", "landscape", "square"]},
                    "sort": {
                        "type": "string",
                        "enum": ["name", "size", "type", "date", "taken", "width", "height", "dimensions", "location"],
                    },
                    "descending": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "minimum": 1, "maximum": self._max_limit, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
            },
        )

    def get_capabilities(self) -> SkillCapability:
        return SkillCapability(
            skill_name=self.name,
            provides_context=True,
            has_side_effects=False,
            context_description="Live photo metadata and image search results from ThunderCraft",
        )

    def execute(self, **kwargs: Any) -> dict[str, Any]:
        try:
            result = self._client.search(**kwargs)
            if "success" not in result:
                result["success"] = True
            return result
        except ThunderCraftError as exc:
            return {"success": False, "error": str(exc), "items": [], "count": 0, "total": 0}
        except Exception as exc:
            return {"success": False, "error": f"ThunderCraft search failed: {exc}", "items": [], "count": 0, "total": 0}

    def get_context(self, query: str) -> list[Evidence] | None:
        if not query.strip():
            return None
        result = self.execute(query=query, limit=10)
        if not result.get("success", True):
            return None
        items = result.get("items")
        if not isinstance(items, list) or not items:
            return None

        evidence: list[Evidence] = []
        for index, item in enumerate(items[:10], 1):
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or "")
            name = str(item.get("name") or (path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] if path else ""))
            item_json = json.dumps(item, ensure_ascii=False, sort_keys=True)
            evidence.append(
                Evidence(
                    evidence_id=f"thundercraft:{index}",
                    content=item_json,
                    source_path=path,
                    source_title=name,
                    evidence_type=EvidenceType.SKILL,
                    metadata={"source": "thundercraft", "index": index},
                )
            )
        return evidence or None
