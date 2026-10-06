"""
LLM-assisted shopping data extractor.

Uses the LLM to parse natural language into structured shopping fields, to
discover new attributes for a category, and to generate the follow-up question
that keeps the conversation moving.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from src.plugins.orchestrators.shopping.models import (
    Criticality,
    Requirement,
    RequirementStatus,
    ShoppingSession,
    _coerce_criticality,
    _safe_enum,
)
from src.plugins.orchestrators.shopping.prompts import (
    discover_attributes,
    extract_requirements,
    generate_followup,
    get_missing_fields,
    next_question,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ShoppingExtractor",
    "get_missing_fields",
    "_safe_enum",
    "_coerce_criticality",
]


class ShoppingExtractor:
    """Extracts structured shopping data from natural language via the LLM."""

    def extract(
        self,
        message: str,
        session: ShoppingSession | None,
        llm_call: Callable[..., str],
    ) -> dict[str, Any]:
        """Extract shopping details from a user message.

        Parameters
        ----------
        message:
            The user's current message.
        session:
            Existing session state (if resuming), or ``None`` for a new one.
        llm_call:
            Callable ``(prompt, system=...) -> str``.

        Returns
        -------
        A dict with extracted fields — partial, only what the LLM determined.
        """
        current_state = session.to_context_block() if session else ""
        prompt = extract_requirements(message, current_state)
        response = llm_call(
            prompt,
            system="Extract structured shopping data. Respond with JSON only.",
        )
        return self._parse_json(response)

    def extract_details(
        self,
        message: str,
        session: ShoppingSession | None,
        llm_call: Callable[..., str],
    ) -> dict[str, Any]:
        """Alias for :meth:`extract` — reads better at call sites."""
        return self.extract(message, session, llm_call)

    def discover_attributes(
        self,
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> dict[str, Any]:
        """Ask the LLM what else materially matters for this category."""
        prompt = discover_attributes(session)
        response = llm_call(
            prompt,
            system=(
                "Identify additional product attributes that affect suitability. "
                "Respond with JSON only."
            ),
        )
        return self._parse_json(response)

    def next_question(
        self,
        session: ShoppingSession,
        pending: list[Requirement],
        llm_call: Callable[..., str],
    ) -> str:
        """Generate a natural question about the outstanding requirements."""
        prompt = next_question(session, pending)
        return llm_call(
            prompt,
            system="Generate a natural, friendly follow-up question.",
        )

    def generate_followup(
        self,
        session: ShoppingSession,
        pending: list[Requirement],
        llm_call: Callable[..., str],
        intro: str = "",
    ) -> str:
        """Generate a natural follow-up reply for the current turn."""
        prompt = generate_followup(session, pending, intro=intro)
        return llm_call(
            prompt,
            system="Generate a natural, friendly reply.",
        )

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Best-effort JSON extraction from LLM output."""
        text = (text or "").strip()
        # Handle markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines[1:] if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Failed to parse LLM JSON response: %s", text[:200])
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def merge_into_session(
        session: ShoppingSession,
        extraction: dict[str, Any],
    ) -> ShoppingSession:
        """Fill blanks only.  Never overwrite a value the user already gave.

        This fill-blanks-only semantics is copied from
        ``TripExtractor.merge_into_trip`` exactly, because that is what makes
        multi-turn accumulation work.
        """
        scalar_map = {
            "item_name": "item_name",
            "category": "category",
            "use_case": "use_case",
            "currency": "currency",
            "selected_id": "selected_id",
        }
        for extract_key, attr in scalar_map.items():
            val = extraction.get(extract_key)
            if val is None:
                continue
            current = getattr(session, attr, None)
            # Treat an empty string as "not yet known" — a session created
            # before the item was identified must still accept the real value.
            if current is None or (isinstance(current, str) and not current.strip()):
                setattr(session, attr, val)

        # Numeric money fields — only fill, never raise an existing value
        for key in ("budget_min", "budget_max"):
            val = extraction.get(key)
            if val is not None and getattr(session, key, None) is None:
                try:
                    setattr(session, key, float(val))
                except (TypeError, ValueError):
                    pass

        # Requirements: merge by key, preserving question_asked and CONFIRMED
        raw_requirements = extraction.get("requirements", [])
        if isinstance(raw_requirements, list):
            for raw in raw_requirements:
                if not isinstance(raw, dict):
                    continue
                key = str(raw.get("key", "")).strip()
                if not key:
                    continue
                existing = session.find_requirement(key)
                status = _safe_enum(
                    RequirementStatus,
                    raw.get("status"),
                    RequirementStatus.STATED,
                )
                if existing is None:
                    session.requirements.append(
                        Requirement(
                            key=key,
                            label=str(raw.get("label") or key),
                            value=raw.get("value"),
                            status=status,
                            criticality=_coerce_criticality(raw.get("criticality")),
                            discovered_by="user",
                        )
                    )
                    # A preference volunteered after the shortlist was drawn
                    # ("I like cruiser motorcycle styling") makes that list
                    # stale — re-derive it so the new field narrows what is
                    # shown.  An already-chosen product outranks a preference
                    # discovered late.
                    if session.shortlist and session.selected_id is None:
                        session.shortlist = []
                elif (
                    existing.status is RequirementStatus.UNKNOWN
                    and status is RequirementStatus.STATED
                    and raw.get("value") is not None
                ):
                    # Only an UNKNOWN → STATED upgrade, and only for the value.
                    existing.value = raw.get("value")
                    existing.status = status
                    if raw.get("label"):
                        existing.label = str(raw["label"])
                elif existing.status is RequirementStatus.UNKNOWN:
                    # Allow a REJECTED answer to land on a template entry.
                    if status is RequirementStatus.REJECTED:
                        existing.status = RequirementStatus.REJECTED
                        existing.value = None

        additional = extraction.get("additional_info", {})
        if isinstance(additional, dict):
            session.model_extra.update(additional)
        return session

    @staticmethod
    def new_requirements_from(
        discovery: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Normalise the LLM's ``new_requirements`` list into safe dicts."""
        raw = discovery.get("new_requirements", [])
        if not isinstance(raw, list):
            return []
        results: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = str(item.get("key", "")).strip()
            if not key:
                continue
            results.append(
                {
                    "key": key,
                    "label": str(item.get("label") or key.replace("_", " ")),
                    "criticality": _coerce_criticality(item.get("criticality")),
                }
            )
        return results

    @staticmethod
    def record_answer(
        session: ShoppingSession,
        message: str,
        extraction: dict[str, Any],
    ) -> None:
        """Mark requirements the user was asked about as answered.

        ⚠️ The docstring used to say an unanswered requirement becomes
        ``REJECTED`` "otherwise the discovery loop re-asks forever".  That
        conflated two different things and corrupted the session record.
        ``REJECTED`` means *the user declined* — a stated preference that
        satisfies a HARD requirement.  Observed live 2026-10-05: every
        requirement the user actually answered came back as
        ``status=rejected, note="asked but not answered"``, while genuine
        answers sat alongside as ``stated``.  The record then claimed the user
        had rejected their own CPU.

        ``question_asked`` is what actually stops the re-ask (see
        ``ShoppingSession.get_unanswered``), so no status change is needed to
        break the loop.  An unanswered requirement is left exactly as it was.
        """
        answered_keys = {
            str(r.get("key", ""))
            for r in (extraction.get("requirements") or [])
            if isinstance(r, dict) and r.get("key")
        }
        for req in session.requirements:
            if not req.question_asked:
                continue
            if req.key not in answered_keys:
                continue
            # CONFIRMED is a stronger, distinct signal than STATED: it means
            # the user answered *this question*.  Only ``satisfies_candidate``
            # honours CONFIRMED, so a requirement that stays STATED would never
            # filter a candidate — guard on REJECTED alone (a user who declined
            # stays declined) rather than on ``is_satisfied()``, which is True
            # for STATED as of 2026-10-05.
            if req.status is not RequirementStatus.REJECTED:
                req.status = RequirementStatus.CONFIRMED
                req.note = ""
        _ = message  # reserved for future per-key extraction refinement


def coerce_hard_requirements(requirements: list[Requirement]) -> list[Requirement]:
    """Filter to HARD requirements — used by prompts that mention constraints."""
    return [r for r in requirements if r.criticality is Criticality.HARD]