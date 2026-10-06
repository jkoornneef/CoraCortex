"""
Data models for the Shopping Coordinator orchestrator.

These are deliberately *plain dataclasses* (matching the project convention
in ``src/core/contracts.py``) so the system stays dependency-free.

The distinguishing idea here is the live :class:`Requirement` set.  Unlike a
fixed questionnaire, the LLM may append new requirements at any turn.  Each
requirement remembers how it was discovered and whether it has already been
put to the user, which is what lets the discovery loop converge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_DISCOVERY_ROUNDS = 4
"""Cap on the attribute-discovery loop (see docs/ORCHESTRATOR-DESIGN.md §6.2)."""

MIN_CANDIDATES = 3
"""Minimum surviving candidates before a shortlist is worth presenting."""

MAX_FETCH_PER_TURN = 8
"""Page fetches per turn — latency guard."""

MAX_QUESTIONS_PER_TURN = 2
"""Questions asked in a single turn."""

DEFAULT_SHORTLIST_SIZE = 12
"""Items shown to the user in the shortlist.

Deliberately wide: the point of the orchestrator is to lay out what is out
there, not to pick one.  Fit verification (PSU, bay clearance, counter depth)
belongs to the user, who will reject several themselves.
"""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ShoppingPhase(str, Enum):
    """Workflow phases for the shopping coordinator.

    Phase is a *pure function of persisted data* — there is deliberately no
    ``advance_phase()`` method anywhere.  See
    ``docs/ORCHESTRATOR-DESIGN.md`` §6.2.
    """

    UNDERSTANDING = "understanding"
    """Identify the item and category."""

    COMPATIBILITY = "compatibility"
    """Will it physically/electrically fit the user's context."""

    BUDGET = "budget"
    """Establish the price range; research the market band."""

    PREFERENCES = "preferences"
    """Open-ended, LLM-driven attribute discovery."""

    CANDIDATE_DISCOVERY = "candidate_discovery"
    """Search, fetch, and extract real products."""

    ATTRIBUTE_RESOLUTION = "attribute_resolution"
    """Fill gaps the discovered candidates revealed."""

    SHORTLIST = "shortlist"
    """Present a numbered shortlist and take a pick."""

    RECOMMENDATION = "recommendation"
    """Advise between the chosen candidates."""

    SOURCING = "sourcing"
    """Find where to buy the selected candidate."""

    COMPLETED = "completed"
    """Terminal."""


class RequirementStatus(str, Enum):
    """How confident we are in a requirement's value."""

    UNKNOWN = "unknown"
    """Not yet asked about.  Default for a freshly seeded template entry."""

    STATED = "stated"
    """The user said this explicitly, e.g. 'under $1500'."""

    INFERRED = "inferred"
    """Deduced from context.  Never used for HARD requirements."""

    CONFIRMED = "confirmed"
    """The user was asked and answered.  The only status that satisfies a
    HARD requirement for filtering purposes."""

    REJECTED = "rejected"
    """The user explicitly does not care, or declined when asked.  Satisfies
    a HARD requirement — its absence is a stated preference."""


class Criticality(str, Enum):
    """Whether violating a requirement disqualifies a candidate."""

    HARD = "hard"
    """Violating this disqualifies a candidate.  Blocks phase advancement."""

    SOFT = "soft"
    """A tiebreaker only.  Used for ranking, never for filtering."""


def _safe_enum(enum_cls: type[Enum], value: Any, default: Enum) -> Any:
    """Coerce *value* into *enum_cls*, swallowing anything unrecognised.

    A malformed enum string from the LLM must never crash a turn, so this
    mirrors ``TripExtractor.merge_into_trip``'s tolerance of bad input.
    """
    if value is None:
        return default
    try:
        return enum_cls(value)
    except (ValueError, TypeError):
        raw = str(value).strip().lower()
        for member in enum_cls:
            if str(member.value).lower() == raw or member.name.lower() == raw:
                return member
        return default


def _coerce_criticality(value: Any) -> Criticality:
    """Coerce an LLM-supplied criticality into :class:`Criticality`."""
    return _safe_enum(Criticality, value, Criticality.SOFT)


# ---------------------------------------------------------------------------
# Requirement
# ---------------------------------------------------------------------------


@dataclass
class Requirement:
    """One thing that matters about the purchase.

    Requirements are created by three routes, distinguished by
    ``discovered_by``:

    * ``"template"`` — seeded from :data:`CATEGORY_TEMPLATES` when the
      category is identified.  E.g. ``psu_wattage`` for a graphics card.
    * ``"user"``     — the user stated it outright.  E.g. "CrossFire
      compatible".
    * ``"llm"``      — surfaced by ``discover_attributes`` from category
      knowledge.  E.g. ``ice_type`` (cubed vs crushed) for a refrigerator.

    ``question_asked`` is the mechanism that stops the loop re-asking.  Once
    a requirement has been put to the user it is never put again, even if the
    answer was empty — an empty answer becomes ``REJECTED``.
    """

    key: str
    label: str
    value: Any = None
    status: RequirementStatus = RequirementStatus.UNKNOWN
    criticality: Criticality = Criticality.SOFT
    question_asked: bool = False
    discovered_by: str = "user"
    note: str = ""

    def is_satisfied(self) -> bool:
        """True when this requirement should stop blocking progress.

        ⚠️ ``STATED`` belongs here.  It means *the user said it explicitly*
        ("under $600", "a 650 watt supply") — an answer, just volunteered
        rather than prompted.  Omitting it made a stated value look
        unanswered: live on 2026-10-05 ``psu_wattage`` held
        ``value=650, status=stated`` and was still re-asked every turn.

        ``INFERRED`` is deliberately absent: a deduction the model made is
        not something the user committed to, so it must not silence the
        question.
        """
        return self.status in (
            RequirementStatus.STATED,
            RequirementStatus.CONFIRMED,
            RequirementStatus.REJECTED,
        )

    def blocks(self) -> bool:
        """True when this requirement still gates phase advancement.

        A requirement that has already been put to the user never blocks,
        even if they chose not to answer it.  Blocking exists to *drive the
        question*; once asked, it has done its job.  Without this, an
        unanswered hard requirement pins the session in ``compatibility``
        forever: ``get_unanswered()`` stops offering it (asked) while
        ``blocks()`` stays true, so the phase gate and the question queue
        disagree and the workflow can never advance.

        Candidate *filtering* is unaffected — that path
        (:meth:`satisfies_candidate`) only honours ``CONFIRMED``.
        """
        if self.question_asked:
            return False
        return self.criticality is Criticality.HARD and not self.is_satisfied()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "value": self.value,
            "status": self.status.value,
            "criticality": self.criticality.value,
            "question_asked": self.question_asked,
            "discovered_by": self.discovered_by,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Requirement":
        return cls(
            key=str(data.get("key", "")),
            label=str(data.get("label", "")),
            value=data.get("value"),
            status=_safe_enum(
                RequirementStatus, data.get("status"), RequirementStatus.UNKNOWN
            ),
            criticality=_safe_enum(
                Criticality, data.get("criticality"), Criticality.SOFT
            ),
            question_asked=bool(data.get("question_asked", False)),
            discovered_by=str(data.get("discovered_by", "user")),
            note=str(data.get("note", "")),
        )


# ---------------------------------------------------------------------------
# Products and offers
# ---------------------------------------------------------------------------


@dataclass
class ProductCandidate:
    """A real, discovered product.  Not a requirement."""

    candidate_id: str
    title: str
    url: str
    brand: str = ""
    model: str = ""
    source_domain: str = ""
    price: float | None = None
    currency: str = "USD"
    availability: str = ""  # "in_stock" | "out_of_stock" | "unknown"
    rating: float | None = None
    review_count: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    pros: list[str] = field(default_factory=list)
    cons: list[str] = field(default_factory=list)
    excerpt: str = ""  # trimmed source text, for the LLM to re-read
    scanned_at: str = ""
    price_verified: bool = False
    """False when the page did not expose a price.  Never let the LLM invent
    one — the renderer says "not verified" instead."""

    def passes_hard_requirements(self, session: "ShoppingSession") -> bool:
        """Convenience alias for :meth:`ShoppingSession.candidate_passes`."""
        return session.candidate_passes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "title": self.title,
            "url": self.url,
            "brand": self.brand,
            "model": self.model,
            "source_domain": self.source_domain,
            "price": self.price,
            "currency": self.currency,
            "availability": self.availability,
            "rating": self.rating,
            "review_count": self.review_count,
            "attributes": self.attributes,
            "pros": self.pros,
            "cons": self.cons,
            "excerpt": self.excerpt,
            "scanned_at": self.scanned_at,
            "price_verified": self.price_verified,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProductCandidate":
        return cls(
            candidate_id=str(data.get("candidate_id", "")),
            title=str(data.get("title", "")),
            url=str(data.get("url", "")),
            brand=str(data.get("brand", "") or ""),
            model=str(data.get("model", "") or ""),
            source_domain=str(data.get("source_domain", "") or ""),
            price=data.get("price"),
            currency=str(data.get("currency", "USD") or "USD"),
            availability=str(data.get("availability", "") or ""),
            rating=data.get("rating"),
            review_count=data.get("review_count"),
            attributes=dict(data.get("attributes", {}) or {}),
            pros=list(data.get("pros", []) or []),
            cons=list(data.get("cons", []) or []),
            excerpt=str(data.get("excerpt", "") or ""),
            scanned_at=str(data.get("scanned_at", "") or ""),
            price_verified=bool(data.get("price_verified", False)),
        )


@dataclass
class PriceOffer:
    """Where to buy a specific candidate."""

    offer_id: str
    candidate_id: str
    retailer: str
    url: str
    price: float | None = None
    currency: str = "USD"
    shipping: float | None = None
    in_stock: bool | None = None
    is_store_only: bool = False
    store_name: str = ""
    checked_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "candidate_id": self.candidate_id,
            "retailer": self.retailer,
            "url": self.url,
            "price": self.price,
            "currency": self.currency,
            "shipping": self.shipping,
            "in_stock": self.in_stock,
            "is_store_only": self.is_store_only,
            "store_name": self.store_name,
            "checked_at": self.checked_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PriceOffer":
        in_stock = data.get("in_stock")
        return cls(
            offer_id=str(data.get("offer_id", "")),
            candidate_id=str(data.get("candidate_id", "")),
            retailer=str(data.get("retailer", "")),
            url=str(data.get("url", "")),
            price=data.get("price"),
            currency=str(data.get("currency", "USD") or "USD"),
            shipping=data.get("shipping"),
            in_stock=None if in_stock is None else bool(in_stock),
            is_store_only=bool(data.get("is_store_only", False)),
            store_name=str(data.get("store_name", "") or ""),
            checked_at=str(data.get("checked_at", "") or ""),
        )


# ---------------------------------------------------------------------------
# Attribute matching
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _to_number(value: Any) -> float | None:
    """Best-effort numeric coercion — ``"16 GB"`` → ``16.0``."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUM_RE.search(str(value).replace(",", ""))
    if match:
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


def _truthy(value: Any) -> bool | None:
    """Normalise a yes/no-ish value.  ``None`` when unrecognised."""
    text = str(value).strip().lower()
    if text in ("yes", "true", "y", "1", "supported", "required"):
        return True
    if text in ("no", "false", "n", "0", "unsupported", "not supported"):
        return False
    return None


def _attribute_matches(req: Requirement, actual: Any) -> bool:
    """Does *actual* (from a product page) satisfy *req*?

    Biases toward permissive: an incomparable pair returns ``True`` because a
    false negative here silently eliminates a good product.
    """
    expected = req.value
    if expected is None:
        return True

    # Booleans / yes-no
    exp_bool = _truthy(expected)
    act_bool = _truthy(actual)
    if exp_bool is not None and act_bool is not None:
        return exp_bool == act_bool

    # Numeric comparison, e.g. "450 watt" PSU vs a 500W card
    exp_num = _to_number(expected)
    act_num = _to_number(actual)
    if exp_num is not None and act_num is not None:
        key = req.key.lower()
        # A ceiling-style key ("psu_wattage", "budget_max") requires the
        # actual value to fit *under* the stated limit.
        if any(hint in key for hint in ("wattage", "watt", "max", "budget",
                                         "length", "width", "height", "size",
                                         "weight", "capacity")):
            return act_num <= exp_num
        return abs(act_num - exp_num) < 1e-9

    # Fall back to normalised string containment
    exp_text = str(expected).strip().lower().replace(" ", "")
    act_text = str(actual).strip().lower().replace(" ", "")
    if not exp_text or not act_text:
        return True
    if exp_text == act_text:
        return True
    return exp_text in act_text or act_text in exp_text


# ---------------------------------------------------------------------------
# ShoppingSession — the aggregate root
# ---------------------------------------------------------------------------


@dataclass
class ShoppingSession:
    """The live state of one shopping conversation.

    The analogue of ``Trip``.  Persisted as a JSON blob plus a few indexed
    columns (see ``store.py``).
    """

    session_id: str
    item_name: str

    # -- identification (UNDERSTANDING) -----------------------------------
    category: str | None = None
    use_case: str | None = None

    # -- money (BUDGET) ----------------------------------------------------
    budget_min: float | None = None
    budget_max: float | None = None
    currency: str = "USD"
    price_band_low: float | None = None
    price_band_high: float | None = None
    price_band_researched: bool = False

    # -- the live requirement set ------------------------------------------
    requirements: list[Requirement] = field(default_factory=list)

    # -- discovered products -----------------------------------------------
    candidates: list[ProductCandidate] = field(default_factory=list)
    offers: list[PriceOffer] = field(default_factory=list)

    # -- user choices ------------------------------------------------------
    shortlist: list[str] = field(default_factory=list)  # ordered candidate_ids
    selected_id: str | None = None

    # -- control -----------------------------------------------------------
    discovery_rounds: int = 0
    ask_more: bool = True
    search_history: list[str] = field(default_factory=list)
    rejected_candidates: list[str] = field(default_factory=list)

    # -- metadata ----------------------------------------------------------
    phase: str = ShoppingPhase.UNDERSTANDING.value
    status: str = "active"
    created_at: str = ""
    updated_at: str = ""

    # -- extensible --------------------------------------------------------
    model_extra: dict[str, Any] = field(default_factory=dict)
    # Bookkeeping keys used by the coordinator: "abandoned",
    # "template_seeded", "candidate_fetch_count", "price_band_sources".

    # -- lookup ------------------------------------------------------------

    def find_requirement(self, key: str) -> Requirement | None:
        return next((r for r in self.requirements if r.key == key), None)

    def find_candidate(self, candidate_id: str) -> ProductCandidate | None:
        return next(
            (c for c in self.candidates if c.candidate_id == candidate_id), None
        )

    def get_candidate_by_position(self, position: int) -> ProductCandidate | None:
        """Resolve ``1`` / ``3`` → candidate.  1-based, clamped to the shortlist."""
        if not self.shortlist:
            return None
        idx = max(1, min(position, len(self.shortlist))) - 1
        return self.find_candidate(self.shortlist[idx])

    def get_hard_requirements(self) -> list[Requirement]:
        return [r for r in self.requirements if r.criticality is Criticality.HARD]

    def get_blocking_requirements(self) -> list[Requirement]:
        """Hard requirements still gating the phase.

        ⚠️ Honours ``model_extra['stop_asking']`` — the user saying "just get
        on with it".  Without it that request could only ever set
        ``ask_more = False``, which does *not* release ``blocks()``: the
        session would keep demanding requirements the user had explicitly
        declined to give, and the phase gate would never open.  Observed live
        2026-10-05, where "can you just list what's available from what you
        have" was answered with another question.

        This is a durable intent, not a one-shot: once set, later
        requirements are discovered but never gate on it.  The user is still
        free to volunteer a value, and a satisfied requirement is satisfied
        regardless of this flag.
        """
        if self.model_extra.get("stop_asking"):
            return []
        return [r for r in self.requirements if r.blocks()]

    def get_unanswered(
        self, limit: int = MAX_QUESTIONS_PER_TURN
    ) -> list[Requirement]:
        """Requirements to ask about, never re-asking one already put to the user."""
        return [
            r for r in self.requirements
            if not r.question_asked and not r.is_satisfied()
        ][:limit]

    def add_requirement(
        self,
        *,
        key: str,
        label: str,
        criticality: Criticality = Criticality.SOFT,
        discovered_by: str = "llm",
        value: Any = None,
    ) -> Requirement | None:
        """Append a requirement unless *key* already exists.

        Returns the new :class:`Requirement`, or ``None`` when it was a
        duplicate.
        """
        key = key.strip()
        if not key or self.find_requirement(key) is not None:
            return None
        req = Requirement(
            key=key,
            label=label.strip() or key.replace("_", " ").capitalize(),
            value=value,
            status=RequirementStatus.STATED if value is not None
            else RequirementStatus.UNKNOWN,
            criticality=criticality,
            discovered_by=discovered_by,
        )
        self.requirements.append(req)
        return req

    # -- filtering ---------------------------------------------------------

    def candidate_passes(self, candidate: ProductCandidate) -> bool:
        """Does *candidate* satisfy every HARD requirement the user stated?

        STATED counts as well as CONFIRMED.  A preference volunteered
        unprompted ("I like cruiser motorcycle styling") never passes through
        ``record_answer``, which is the only thing that promotes to
        CONFIRMED — so restricting this to CONFIRMED recorded it and then
        quietly narrowed nothing by it.  They did not have to say it, so
        saying it counts.

        A HARD requirement the user REJECTED is skipped, as is one still
        UNKNOWN — the latter blocks phase advancement instead, which is what
        ATTRIBUTE_RESOLUTION exists to resolve.  An attribute absent from the
        candidate never eliminates it: absence is not a mismatch.
        """
        for req in self.get_hard_requirements():
            if req.status not in (
                RequirementStatus.STATED,
                RequirementStatus.CONFIRMED,
            ):
                continue
            actual = candidate.attributes.get(req.key)
            if actual is None:
                continue  # unknown on this candidate — do not eliminate
            if not _attribute_matches(req, actual):
                return False
        return True

    def surviving_candidates(self) -> list[ProductCandidate]:
        return [
            c for c in self.candidates
            if c.candidate_id not in self.rejected_candidates
            and self.candidate_passes(c)
        ]

    # -- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "item_name": self.item_name,
            "category": self.category,
            "use_case": self.use_case,
            "budget_min": self.budget_min,
            "budget_max": self.budget_max,
            "currency": self.currency,
            "price_band_low": self.price_band_low,
            "price_band_high": self.price_band_high,
            "price_band_researched": self.price_band_researched,
            "requirements": [r.to_dict() for r in self.requirements],
            "candidates": [c.to_dict() for c in self.candidates],
            "offers": [o.to_dict() for o in self.offers],
            "shortlist": self.shortlist,
            "selected_id": self.selected_id,
            "discovery_rounds": self.discovery_rounds,
            "ask_more": self.ask_more,
            "search_history": self.search_history,
            "rejected_candidates": self.rejected_candidates,
            "phase": self.phase,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model_extra": self.model_extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShoppingSession":
        return cls(
            session_id=str(data.get("session_id", "")),
            item_name=str(data.get("item_name", "") or ""),
            category=data.get("category"),
            use_case=data.get("use_case"),
            budget_min=data.get("budget_min"),
            budget_max=data.get("budget_max"),
            currency=str(data.get("currency", "USD") or "USD"),
            price_band_low=data.get("price_band_low"),
            price_band_high=data.get("price_band_high"),
            price_band_researched=bool(data.get("price_band_researched", False)),
            requirements=[
                Requirement.from_dict(r) for r in data.get("requirements", []) or []
            ],
            candidates=[
                ProductCandidate.from_dict(c) for c in data.get("candidates", []) or []
            ],
            offers=[PriceOffer.from_dict(o) for o in data.get("offers", []) or []],
            shortlist=list(data.get("shortlist", []) or []),
            selected_id=data.get("selected_id"),
            discovery_rounds=int(data.get("discovery_rounds", 0) or 0),
            ask_more=bool(data.get("ask_more", True)),
            search_history=list(data.get("search_history", []) or []),
            rejected_candidates=list(data.get("rejected_candidates", []) or []),
            phase=str(data.get("phase", ShoppingPhase.UNDERSTANDING.value)),
            status=str(data.get("status", "active") or "active"),
            created_at=str(data.get("created_at", "") or ""),
            updated_at=str(data.get("updated_at", "") or ""),
            model_extra=dict(data.get("model_extra", {}) or {}),
        )

    def to_context_block(self) -> str:
        """Human-readable summary for LLM context injection."""
        parts = [f"Shopping for: {self.item_name}"]
        if self.category:
            parts.append(f"Category: {self.category}")
        if self.use_case:
            parts.append(f"Use case: {self.use_case}")
        if self.budget_max is not None:
            band = ""
            if self.price_band_low is not None and self.price_band_high is not None:
                band = (
                    f" (researched market range "
                    f"{self.price_band_low:g}-{self.price_band_high:g})"
                )
            parts.append(
                f"Budget: up to {self.budget_max:g} {self.currency}{band}"
            )
        reqs = [
            f"{r.label}={r.value}" for r in self.requirements
            if r.status is RequirementStatus.CONFIRMED
        ]
        if reqs:
            parts.append(f"Confirmed requirements: {'; '.join(reqs)}")
        if self.shortlist:
            parts.append(f"Shortlisted: {', '.join(self.shortlist)}")
        if self.selected_id:
            parts.append(f"Selected: {self.selected_id}")
        # State-machine flags stay out of the prompt, same as the trip
        # planner's itinerary_confirmed / bookings_complete exclusion.
        for k, v in self.model_extra.items():
            if v and k not in ("abandoned", "candidate_fetch_count",
                               "price_band_sources"):
                parts.append(f"{k}: {v}")
        parts.append(f"Phase: {self.phase}")
        return "\n".join(parts)


@dataclass
class ShoppingCheckIn:
    """A scheduled check-in for a shopping session.

    Declared for symmetry with ``TripCheckIn``.  MVP does not schedule these —
    the scope is research and recommend only.
    """

    checkin_id: str
    session_id: str
    scheduled_at: str
    purpose: str = "scheduled_review"
    completed: bool = False
    notes: str = ""


# ---------------------------------------------------------------------------
# Category templates
# ---------------------------------------------------------------------------

CATEGORY_TEMPLATES: dict[str, list[Requirement]] = {
    "graphics_card": [
        Requirement("psu_wattage", "Power supply wattage", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("form_factor", "Case form factor", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("length_mm", "Maximum card length", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("cpu_model", "CPU model", criticality=Criticality.SOFT,
                    discovered_by="template"),
    ],
    "refrigerator": [
        Requirement("width_in", "Available width", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("height_in", "Available height", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("ice_type", "Ice type", criticality=Criticality.SOFT,
                    discovered_by="template"),
        Requirement("water_dispense", "Water dispenser type",
                    criticality=Criticality.SOFT, discovered_by="template"),
    ],
    "laptop": [
        Requirement("screen_size", "Preferred screen size",
                    criticality=Criticality.SOFT, discovered_by="template"),
        Requirement("ram_gb", "Required RAM", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("gpu_class", "Graphics performance needed",
                    criticality=Criticality.SOFT, discovered_by="template"),
        Requirement("os", "Operating system", criticality=Criticality.HARD,
                    discovered_by="template"),
    ],
    "monitor": [
        Requirement("panel_size", "Preferred screen size",
                    criticality=Criticality.SOFT, discovered_by="template"),
        Requirement("resolution", "Required resolution", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("refresh_hz", "Minimum refresh rate",
                    criticality=Criticality.SOFT, discovered_by="template"),
        Requirement("gpu_output", "Graphics card outputs available",
                    criticality=Criticality.HARD, discovered_by="template"),
    ],
    "vacuum": [
        Requirement("floor_type", "Floor type", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("pet_hair", "Pet hair pickup", criticality=Criticality.SOFT,
                    discovered_by="template"),
        Requirement("storage", "Self-storage or dock",
                    criticality=Criticality.SOFT, discovered_by="template"),
    ],
    "mattress": [
        Requirement("size", "Mattress size", criticality=Criticality.HARD,
                    discovered_by="template"),
        Requirement("firmness", "Preferred firmness", criticality=Criticality.SOFT,
                    discovered_by="template"),
        Requirement("sleep_position", "Sleep position",
                    criticality=Criticality.SOFT, discovered_by="template"),
    ],
    "default": [],
}
"""A seed, not a ceiling — ``discover_attributes`` adds to whatever is here.

A category with no template yields an empty list, so COMPATIBILITY is skipped
entirely.  That is the correct behaviour for "I need a new towel".
"""


def template_for(category: str | None) -> list[Requirement]:
    """Return a *copy* of the template for *category* (never ``default``'s list)."""
    if not category:
        return []
    return list(CATEGORY_TEMPLATES.get(str(category).strip().lower(), []))


def seed_category_template(session: ShoppingSession) -> list[Requirement]:
    """Seed template requirements into *session*, skipping ones it already has.

    Returns the requirements that were actually added.
    """
    added: list[Requirement] = []
    for template_req in template_for(session.category):
        if session.find_requirement(template_req.key) is not None:
            continue
        req = Requirement.from_dict(template_req.to_dict())
        req.question_asked = False
        session.requirements.append(req)
        added.append(req)
    return added