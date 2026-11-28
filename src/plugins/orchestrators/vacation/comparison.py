"""Many-to-many travel-option comparison models.

This module scores only supplied evidence. It does not assume that a cruise
line, hotel brand, or category is good or bad for a traveler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable


@dataclass(frozen=True)
class ComparisonCandidate:
    candidate_id: str
    category: str
    name: str
    provider: str = ""
    price: float | None = None
    currency: str = ""
    rating: float | None = None
    review_source: str = ""
    review_url: str = ""
    source_url: str = ""
    detour_miles: float | None = None
    parking: str = ""
    breakfast: str = ""
    dinner_nearby: str = ""
    cancellation: str = ""
    notes: str = ""
    captured_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "category": self.category,
            "name": self.name,
            "provider": self.provider,
            "price": self.price,
            "currency": self.currency,
            "rating": self.rating,
            "review_source": self.review_source,
            "review_url": self.review_url,
            "source_url": self.source_url,
            "detour_miles": self.detour_miles,
            "parking": self.parking,
            "breakfast": self.breakfast,
            "dinner_nearby": self.dinner_nearby,
            "cancellation": self.cancellation,
            "notes": self.notes,
            "captured_at": self.captured_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ComparisonCandidate":
        def _float(key: str) -> float | None:
            value = data.get(key)
            if value in (None, ""):
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        return cls(
            candidate_id=str(data.get("candidate_id") or ""),
            category=str(data.get("category") or "other"),
            name=str(data.get("name") or ""),
            provider=str(data.get("provider") or ""),
            price=_float("price"),
            currency=str(data.get("currency") or ""),
            rating=_float("rating"),
            review_source=str(data.get("review_source") or ""),
            review_url=str(data.get("review_url") or ""),
            source_url=str(data.get("source_url") or ""),
            detour_miles=_float("detour_miles"),
            parking=str(data.get("parking") or ""),
            breakfast=str(data.get("breakfast") or ""),
            dinner_nearby=str(data.get("dinner_nearby") or ""),
            cancellation=str(data.get("cancellation") or ""),
            notes=str(data.get("notes") or ""),
            captured_at=str(data.get("captured_at") or ""),
        )


def rank_comparison_candidates(
    candidates: Iterable[ComparisonCandidate],
    *,
    priorities: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Rank supplied options by code-owned evidence and user priorities."""
    priority_terms = [
        str(priority).strip().casefold()
        for priority in priorities
        if str(priority).strip()
    ]
    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        score = 0.0
        evidence: list[str] = []

        if candidate.rating is not None:
            score += candidate.rating * 8
            evidence.append(f"rating {candidate.rating:g}")
        if candidate.price is not None:
            score += max(0.0, 20.0 - candidate.price / 50.0)
            evidence.append(f"price {candidate.currency} {candidate.price:g}")
        if candidate.detour_miles is not None:
            score += max(0.0, 15.0 - candidate.detour_miles)
            evidence.append(f"detour {candidate.detour_miles:g} mi")

        parking = candidate.parking.casefold()
        if "included" in parking or "free" in parking:
            score += 10
            evidence.append("parking included/free")
        elif parking:
            evidence.append("parking reported")

        for field_name, value in (
            ("breakfast", candidate.breakfast),
            ("dinner nearby", candidate.dinner_nearby),
            ("cancellation", candidate.cancellation),
            ("notes", candidate.notes),
        ):
            text = str(value or "").strip()
            if text:
                evidence.append(f"{field_name}: {text}")

        combined = " ".join((
            candidate.category,
            candidate.name,
            candidate.provider,
            candidate.notes,
            candidate.parking,
            candidate.breakfast,
            candidate.dinner_nearby,
        )).casefold()
        for term in priority_terms:
            if term and term in combined:
                score += 12
                evidence.append(f"matches priority '{term}'")

        ranked.append({
            "candidate": candidate.to_dict(),
            "score": round(score, 1),
            "evidence": evidence,
        })

    ranked.sort(
        key=lambda row: (
            -float(row["score"]),
            str(row["candidate"]["name"]).casefold(),
        )
    )
    return ranked


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_research_links(
    *,
    category: str,
    origin: str = "",
    destination: str = "",
) -> dict[str, str]:
    """Build provider-neutral external research search links."""
    from urllib.parse import quote_plus

    category_key = str(category or "").strip().casefold()
    destination_query = str(destination or "").strip()
    origin_query = str(origin or "").strip()
    if category_key in {"hotel", "lodging"}:
        query = f"{destination_query} hotels"
    elif category_key == "flight":
        query = f"{origin_query} to {destination_query} flights"
    elif category_key == "cruise":
        query = f"{destination_query} cruises"
    elif category_key in {"rental_car", "car"}:
        query = f"rental cars {destination_query}"
    elif category_key in {"excursion", "attraction"}:
        query = f"{destination_query} attractions and excursions"
    else:
        query = f"{origin_query} {destination_query}".strip()
    encoded = quote_plus(query)
    return {
        "google_search": f"https://www.google.com/search?q={encoded}",
        "google_maps": (
            f"https://www.google.com/maps/search/{encoded}"
            if destination_query
            else ""
        ),
    }
