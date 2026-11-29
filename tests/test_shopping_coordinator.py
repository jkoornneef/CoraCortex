"""Tests for the Shopping Coordinator models, store, extractor, and coordinator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.plugins.orchestrators.config import ShoppingConfig, load_configs
from src.plugins.orchestrators.shopping.coordinator import (
    ShoppingCoordinator,
    _looks_like_abandonment,
    _parse_picks,
)
from src.plugins.orchestrators.shopping.discovery import (
    CandidateDiscovery,
    dedupe_key,
    is_product_url,
)
from src.plugins.orchestrators.shopping.extractor import ShoppingExtractor
from src.plugins.orchestrators.shopping.models import (
    CATEGORY_TEMPLATES,
    Criticality,
    PriceOffer,
    ProductCandidate,
    Requirement,
    RequirementStatus,
    ShoppingCheckIn,
    ShoppingPhase,
    ShoppingSession,
    seed_category_template,
    template_for,
)
from src.plugins.orchestrators.shopping.prompts import (
    build_shortlist,
    discover_attributes,
    extract_requirements,
    find_retailers,
    get_missing_fields,
    next_question,
    recommend_single,
    research_price_band,
)
from src.plugins.orchestrators.shopping.retailers import (
    RETAILER_PROFILES,
    BotHostility,
    profiles_for,
)
from src.plugins.orchestrators.shopping.store import ShoppingStore


# ---------------------------------------------------------------------------
# Test doubles (mirroring tests/test_vacation_planner.py)
# ---------------------------------------------------------------------------


class MockSkill:
    """Minimal skill mock that records execute() calls."""

    def __init__(self, name: str, result: dict | None = None):
        self.name = name
        self._result = result or {"success": True, "output": "ok", "data": None}
        self.calls: list[tuple] = []

    def execute(self, **kwargs) -> dict:
        self.calls.append((kwargs,))
        return self._result


class MockSkillRegistry:
    """Minimal skill registry for testing orchestrator skill delegation."""

    def __init__(self, skills: dict[str, MockSkill] | None = None):
        self._skills = skills or {}

    def get(self, name: str):
        return self._skills.get(name)


class MockDiscovery:
    """Candidate-discovery double: returns a fixed URL list, records queries."""

    def __init__(self, urls: list[str] | None = None):
        self._urls = urls if urls is not None else []
        self.calls: list[dict] = []

    def find_urls(self, *, queries, profiles, max_results=20):
        self.calls.append(
            {"queries": list(queries), "max_results": max_results}
        )
        return list(self._urls)[:max_results]


class MockFetcher:
    """Page-fetcher double returning a fixed page, or raising."""

    def __init__(self, pages: dict[str, object] | None = None, raise_on: set | None = None):
        self._pages = pages or {}
        self._raise_on = raise_on or set()
        self.fetched: list[str] = []

    def fetch(self, url: str, **kwargs):
        self.fetched.append(url)
        if url in self._raise_on:
            raise RuntimeError(f"fetch failed: {url}")
        return self._pages.get(url)


class FakePage:
    """Minimal FetchedPage stand-in."""

    def __init__(self, url: str, text: str = "page text " * 200, title: str = "T"):
        self.url = url
        self.final_url = url
        self.title = title
        self.text = text
        self.status = 200
        self.method = "httpx"
        self.fetched_at = "2026-10-01T12:00:00"
        self.error = ""
        self.profile_notes = ""


def make_llm(routes: dict[str, object], default: str = "{}"):
    """Build a mock ``llm_call`` that inspects the prompt for a route key.

    *routes* maps a lowercase substring to either a JSON string or a callable
    taking the prompt.  Exposes ``.calls`` so a test can assert which prompts
    fired.
    """
    calls: list[str] = []

    def mock_llm(prompt: str, system: str = "") -> str:
        calls.append(prompt)
        low = (prompt or "").lower()
        for key, value in routes.items():
            if key in low:
                return value(prompt) if callable(value) else value
        return default

    mock_llm.calls = calls  # type: ignore[attr-defined]
    return mock_llm


def rag_empty(query: str, *args, **kwargs):
    return []


NOW = "2026-10-01T12:00:00"


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """Guarantee no test can launch Chromium.

    Escalating to Playwright opens a browser window on the operator's desktop
    and triggers a visible permission prompt.  That must never be a side
    effect of running the suite.
    """
    monkeypatch.delenv(
        "CORA_SHOPPING_ENABLE_BROWSER", raising=False
    )
    import src.plugins.orchestrators.shopping.fetch as fetch_mod

    monkeypatch.setattr(fetch_mod, "_browser_opt_in", lambda: False)


@pytest.fixture
def store():
    return ShoppingStore(Path(tempfile.mkdtemp()) / "shopping.db")


@pytest.fixture
def coord(store):
    return ShoppingCoordinator(store=store)


def drive(coord, message, llm, reg=None, now=NOW):
    """Push one message through ``handle_message`` with harmless doubles."""
    return coord.handle_message(
        message,
        [],
        llm_call=llm,
        rag_search=rag_empty,
        skill_registry=reg or MockSkillRegistry(),
        now_iso=now,
    )


def make_session(**kwargs) -> ShoppingSession:
    defaults = {"session_id": "s1", "item_name": "graphics card"}
    defaults.update(kwargs)
    return ShoppingSession(**defaults)


def _three_candidates() -> list[ProductCandidate]:
    """A pool that satisfies :data:`MIN_CANDIDATES`, so discovery is skipped.

    Used by the preference-phase tests: with no candidates the chain would
    enter candidate discovery, and an unmocked discovery means real web
    searches from the test suite.
    """
    return [
        ProductCandidate(
            candidate_id=f"c{i}", title=f"Card {i}",
            url=f"http://retailer.test/p/{i}", price=100.0 + i,
            price_verified=True,
        )
        for i in range(1, 4)
    ]


# ---------------------------------------------------------------------------
# Requirement
# ---------------------------------------------------------------------------


class TestRequirement:
    def test_defaults(self):
        req = Requirement(key="k", label="K")
        assert req.value is None
        assert req.status is RequirementStatus.UNKNOWN
        assert req.criticality is Criticality.SOFT
        assert req.question_asked is False
        assert req.discovered_by == "user"

    def test_is_satisfied_includes_stated(self):
        """STATED is an answer — the user said it, we just did not prompt.

        Excluded until 2026-10-05, which left a requirement holding a real
        value (``psu_wattage=650, status=stated``) still counting as
        unanswered, so it was re-asked every turn.

        INFERRED stays unsatisfied: a model deduction is not a user
        commitment and must not silence the question.
        """
        req = Requirement(key="k", label="K")
        for status, expected in (
            (RequirementStatus.UNKNOWN, False),
            (RequirementStatus.STATED, True),
            (RequirementStatus.INFERRED, False),
            (RequirementStatus.CONFIRMED, True),
            (RequirementStatus.REJECTED, True),
        ):
            req.status = status
            assert req.is_satisfied() is expected, status

    def test_asked_requirement_never_blocks(self):
        """Blocking exists to drive the question; once asked, it is spent.

        Without this, an unanswered HARD requirement pins the session in
        ``compatibility``: ``get_unanswered()`` stops offering it while
        ``blocks()`` stays true, and the workflow cannot advance.
        """
        req = Requirement(
            key="form_factor", label="Case form factor",
            criticality=Criticality.HARD,
            status=RequirementStatus.UNKNOWN,
            question_asked=True,
        )
        assert not req.blocks()

        unasked = Requirement(
            key="length_mm", label="Max length",
            criticality=Criticality.HARD,
            status=RequirementStatus.UNKNOWN,
            question_asked=False,
        )
        assert unasked.blocks()

    def test_rejected_satisfies_and_unblocks(self):
        req = Requirement(
            key="length_mm", label="Max length", criticality=Criticality.HARD,
            status=RequirementStatus.REJECTED,
        )
        assert req.is_satisfied()
        assert not req.blocks()

    def test_blocks_only_hard_and_unsatisfied(self):
        hard = Requirement(key="k", label="K", criticality=Criticality.HARD)
        soft = Requirement(key="s", label="S", criticality=Criticality.SOFT)
        assert hard.blocks() is True
        assert soft.blocks() is False

    def test_roundtrip(self):
        req = Requirement(
            key="psu_wattage", label="PSU wattage", value=450,
            status=RequirementStatus.CONFIRMED, criticality=Criticality.HARD,
            question_asked=True, discovered_by="user", note="n",
        )
        restored = Requirement.from_dict(req.to_dict())
        assert restored.key == "psu_wattage"
        assert restored.value == 450
        assert restored.status is RequirementStatus.CONFIRMED
        assert restored.criticality is Criticality.HARD
        assert restored.question_asked is True

    def test_bad_enum_strings_tolerated(self):
        req = Requirement.from_dict(
            {"key": "k", "label": "L", "status": "bogus", "criticality": "nope"}
        )
        assert req.status is RequirementStatus.UNKNOWN
        assert req.criticality is Criticality.SOFT


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


class TestShoppingPhase:
    def test_all_documented_phases_exist(self):
        expected = {
            "understanding", "compatibility", "budget", "preferences",
            "candidate_discovery", "attribute_resolution", "shortlist",
            "recommendation", "sourcing", "completed",
        }
        assert {p.value for p in ShoppingPhase} == expected

    def test_serialises_to_plain_string(self):
        assert ShoppingPhase.SHORTLIST == "shortlist"
        assert ShoppingPhase("completed") is ShoppingPhase.COMPLETED


# ---------------------------------------------------------------------------
# ShoppingSession
# ---------------------------------------------------------------------------


class TestShoppingSession:
    def test_defaults(self):
        s = make_session()
        assert s.category is None
        assert s.budget_max is None
        assert s.currency == "USD"
        assert s.requirements == []
        assert s.candidates == []
        assert s.shortlist == []
        assert s.selected_id is None
        assert s.discovery_rounds == 0
        assert s.ask_more is True
        assert s.phase == ShoppingPhase.UNDERSTANDING.value
        assert s.status == "active"

    def test_roundtrip(self):
        s = make_session(
            category="graphics_card", budget_max=1500.0, currency="USD",
            price_band_low=400.0, price_band_high=1400.0,
            price_band_researched=True, selected_id="c1",
            shortlist=["c1", "c2"], discovery_rounds=2, ask_more=False,
            search_history=["q1"], rejected_candidates=["c9"],
            model_extra={"abandoned": False},
        )
        s.requirements.append(
            Requirement(key="psu_wattage", label="PSU", value=450,
                        status=RequirementStatus.CONFIRMED)
        )
        s.candidates.append(
            ProductCandidate(candidate_id="c1", title="Card", url="http://x/1",
                             price=999.0, price_verified=True, model="M",
                             review_count=42, attributes={"vram_gb": 8})
        )
        s.offers.append(
            PriceOffer(offer_id="o1", candidate_id="c1", retailer="Costco",
                       url="http://c/1", price=949.0, in_stock=True,
                       is_store_only=True, store_name="S1", shipping=0.0)
        )
        restored = ShoppingSession.from_dict(s.to_dict())
        assert restored.category == "graphics_card"
        assert restored.budget_max == 1500.0
        assert restored.price_band_low == 400.0
        assert restored.price_band_researched is True
        assert restored.shortlist == ["c1", "c2"]
        assert restored.selected_id == "c1"
        assert restored.discovery_rounds == 2
        assert restored.ask_more is False
        assert restored.search_history == ["q1"]
        assert len(restored.requirements) == 1
        assert restored.candidates[0].model == "M"
        assert restored.candidates[0].review_count == 42
        assert restored.candidates[0].attributes == {"vram_gb": 8}
        assert restored.offers[0].store_name == "S1"
        assert restored.offers[0].shipping == 0.0

    def test_to_context_block_excludes_state_flags(self):
        s = make_session(category="graphics_card")
        s.requirements.append(
            Requirement(key="psu_wattage", label="PSU wattage", value=450,
                        status=RequirementStatus.CONFIRMED)
        )
        s.model_extra["abandoned"] = True
        s.model_extra["candidate_fetch_count"] = 8
        block = s.to_context_block()
        assert "Shopping for: graphics card" in block
        assert "PSU wattage=450" in block
        assert "abandoned" not in block
        assert "candidate_fetch_count" not in block

    def test_get_candidate_by_position_clamps(self):
        c1 = ProductCandidate(candidate_id="c1", title="A", url="http://x/1")
        c2 = ProductCandidate(candidate_id="c2", title="B", url="http://x/2")
        s = make_session(candidates=[c1, c2], shortlist=["c1", "c2"])
        assert s.get_candidate_by_position(1).candidate_id == "c1"
        assert s.get_candidate_by_position(2).candidate_id == "c2"
        assert s.get_candidate_by_position(0).candidate_id == "c1"
        assert s.get_candidate_by_position(99).candidate_id == "c2"
        assert s.get_candidate_by_position(-5).candidate_id == "c1"

    def test_get_candidate_by_position_without_shortlist(self):
        s = make_session(
            candidates=[ProductCandidate(candidate_id="c1", title="A", url="u")]
        )
        assert s.get_candidate_by_position(1) is None

    def test_candidate_passes_skips_rejected_and_unknown(self):
        s = make_session()
        confirmed = Requirement(key="psu_wattage", label="PSU", value=450,
                                status=RequirementStatus.CONFIRMED,
                                criticality=Criticality.HARD)
        rejected = Requirement(key="form_factor", label="Form factor",
                               status=RequirementStatus.REJECTED,
                               criticality=Criticality.HARD)
        unknown = Requirement(key="length_mm", label="Length",
                              status=RequirementStatus.UNKNOWN,
                              criticality=Criticality.HARD)
        s.requirements.extend([confirmed, rejected, unknown])
        over = ProductCandidate(candidate_id="c1", title="Over", url="u",
                                attributes={"psu_wattage": 500})
        under = ProductCandidate(candidate_id="c2", title="Under", url="u",
                                 attributes={"psu_wattage": 250})
        assert s.candidate_passes(under)
        assert not s.candidate_passes(over)

    def test_candidate_passes_tolerates_missing_attribute(self):
        s = make_session()
        s.requirements.append(
            Requirement(key="psu_wattage", label="PSU", value=450,
                        status=RequirementStatus.CONFIRMED,
                        criticality=Criticality.HARD)
        )
        silent = ProductCandidate(candidate_id="c1", title="No attrs", url="u")
        assert s.candidate_passes(silent), "unknown attribute must not eliminate"

    def test_surviving_candidates_excludes_rejected_ids(self):
        a = ProductCandidate(candidate_id="c1", title="A", url="u")
        b = ProductCandidate(candidate_id="c2", title="B", url="u")
        s = make_session(candidates=[a, b], rejected_candidates=["c2"])
        assert [c.candidate_id for c in s.surviving_candidates()] == ["c1"]

    def test_add_requirement_ignores_duplicates_and_blank_keys(self):
        s = make_session()
        first = s.add_requirement(key="ice_type", label="Ice type",
                                  criticality=Criticality.SOFT)
        assert first is not None
        assert s.add_requirement(key="ice_type", label="Dupe") is None
        assert s.add_requirement(key="   ", label="Blank") is None
        assert len(s.requirements) == 1

    def test_get_unanswered_never_reasks(self):
        s = make_session()
        asked = Requirement(key="a", label="A", question_asked=True)
        answered = Requirement(key="b", label="B",
                               status=RequirementStatus.CONFIRMED)
        fresh = Requirement(key="c", label="C")
        s.requirements.extend([asked, answered, fresh])
        keys = [r.key for r in s.get_unanswered()]
        assert keys == ["c"]


# ---------------------------------------------------------------------------
# Category templates
# ---------------------------------------------------------------------------


class TestCategoryTemplates:
    def test_seed_adds_template_requirements_once(self):
        s = make_session(category="graphics_card")
        added = seed_category_template(s)
        assert {r.key for r in added} == {
            "psu_wattage", "form_factor", "length_mm", "cpu_model"
        }
        assert all(r.discovered_by == "template" for r in s.requirements)
        # Seeding twice adds nothing.
        assert seed_category_template(s) == []
        assert len(s.requirements) == 4

    def test_seed_preserves_user_values(self):
        s = make_session(category="graphics_card")
        s.requirements.append(
            Requirement(key="psu_wattage", label="PSU", value=450,
                        status=RequirementStatus.CONFIRMED)
        )
        seed_category_template(s)
        assert s.find_requirement("psu_wattage").value == 450

    def test_untemplated_category_yields_empty_template(self):
        s = make_session(category="towel")
        assert seed_category_template(s) == []
        assert template_for("towel") == []

    def test_known_categories_have_hard_requirements(self):
        for category, template in CATEGORY_TEMPLATES.items():
            if category == "default":
                continue
            assert template, category
            assert any(r.criticality is Criticality.HARD for r in template), category


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class TestShoppingStore:
    def test_save_and_get(self, store):
        s = make_session(category="graphics_card")
        store.save_session(s)
        loaded = store.get_session("s1")
        assert loaded is not None
        assert loaded.item_name == "graphics card"
        assert loaded.category == "graphics_card"

    def test_get_active_session_returns_most_recent(self, store):
        store.save_session(make_session(session_id="s1", item_name="first"))
        store.save_session(make_session(session_id="s2", item_name="second"))
        active = store.get_active_session()
        assert active is not None
        assert active.session_id == "s2"

    def test_get_active_session_breaks_timestamp_ties(self, store):
        """Regression: identical ``updated_at`` must still order deterministically.

        Two sessions saved in the same clock tick share a timestamp; without a
        tiebreaker "most recent" became non-deterministic.
        """
        store.save_session(make_session(session_id="s1", item_name="first"))
        store.save_session(make_session(session_id="s2", item_name="second"))
        # Force the exact collision the tiebreaker has to survive.
        store.conn.execute("UPDATE shopping_sessions SET updated_at = 'same'")
        store.conn.commit()
        active = store.get_active_session()
        assert active is not None
        assert active.session_id == "s2"
        assert [s.session_id for s in store.list_sessions()][0] == "s2"

    def test_get_active_session_ignores_non_active(self, store):
        s = make_session()
        s.status = "cancelled"
        store.save_session(s)
        assert store.get_active_session() is None

    def test_get_missing_session_returns_none(self, store):
        assert store.get_session("nope") is None

    def test_list_sessions_filtered_by_status(self, store):
        active = make_session(session_id="s1")
        done = make_session(session_id="s2")
        done.status = "completed"
        store.save_session(active)
        store.save_session(done)
        assert len(store.list_sessions()) == 2
        completed = store.list_sessions(status="completed")
        assert len(completed) == 1
        assert completed[0].session_id == "s2"

    def test_touch_updates_timestamp(self, store):
        s = make_session()
        store.save_session(s)
        before = store.conn.execute(
            "SELECT updated_at FROM shopping_sessions WHERE session_id = 's1'"
        ).fetchone()[0]
        store.touch(s)
        after = store.conn.execute(
            "SELECT updated_at FROM shopping_sessions WHERE session_id = 's1'"
        ).fetchone()[0]
        assert after >= before

    def test_candidate_roundtrip_preserves_all_fields(self, store):
        store.save_session(make_session())
        candidate = ProductCandidate(
            candidate_id="c1", title="Card A", url="http://x/1",
            brand="Acme", model="A1", source_domain="x", price=799.99,
            currency="USD", availability="in_stock", rating=4.5,
            review_count=120, attributes={"psu_wattage": 250, "vram_gb": 8},
            pros=["cheap"], cons=["loud"], excerpt="text", price_verified=True,
        )
        store.upsert_candidate(candidate, session=store.get_active_session())
        loaded = store.get_candidate("c1")
        assert loaded is not None
        assert loaded.title == "Card A"
        assert loaded.brand == "Acme"
        assert loaded.model == "A1"
        assert loaded.price == 799.99
        assert loaded.rating == 4.5
        assert loaded.review_count == 120
        assert loaded.attributes == {"psu_wattage": 250, "vram_gb": 8}
        assert loaded.pros == ["cheap"]
        assert loaded.cons == ["loud"]
        assert loaded.excerpt == "text"
        assert loaded.price_verified is True

    def test_replace_candidates_does_not_duplicate_urls(self, store):
        s = make_session()
        store.save_session(s)
        a = ProductCandidate(candidate_id="c1", title="A", url="http://x/1")
        store.replace_candidates("s1", [a], session=s)
        # Re-discovery finds the same URL under a different id.
        b = ProductCandidate(candidate_id="c2", title="A again", url="http://x/1")
        store.replace_candidates("s1", [b], session=s)
        rows = store.list_candidates("s1")
        assert len(rows) == 1
        assert rows[0].candidate_id == "c2"

    def test_replace_candidates_preserves_unsaved_session_state(self, store):
        """Regression: the store must not roll back in-memory requirements."""
        s = make_session(category="graphics_card")
        store.save_session(s)
        # Mutated but deliberately NOT saved first.
        s.requirements.append(
            Requirement(key="psu_wattage", label="PSU", value=450,
                        status=RequirementStatus.CONFIRMED)
        )
        s.budget_max = 1500.0
        candidate = ProductCandidate(candidate_id="c1", title="A", url="http://x/1")
        store.replace_candidates("s1", [candidate], session=s)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.budget_max == 1500.0
        assert reloaded.find_requirement("psu_wattage").value == 450

    def test_offer_roundtrip(self, store):
        s = make_session()
        store.save_session(s)
        store.replace_candidates(
            "s1", [ProductCandidate(candidate_id="c1", title="A", url="u")],
            session=s,
        )
        store.upsert_offer(
            PriceOffer(offer_id="o1", candidate_id="c1", retailer="Costco",
                       url="http://c/1", price=1249.0, currency="USD",
                       shipping=0.0, in_stock=True, is_store_only=True,
                       store_name="Costco #123")
        )
        offers = store.list_offers_for_candidate("c1")
        assert len(offers) == 1
        offer = offers[0]
        assert offer.retailer == "Costco"
        assert offer.price == 1249.0
        assert offer.shipping == 0.0
        assert offer.in_stock is True
        assert offer.is_store_only is True
        assert offer.store_name == "Costco #123"

    def test_offer_in_stock_none_roundtrips(self, store):
        s = make_session()
        store.save_session(s)
        store.replace_candidates(
            "s1", [ProductCandidate(candidate_id="c1", title="A", url="u")],
            session=s,
        )
        store.upsert_offer(
            PriceOffer(offer_id="o1", candidate_id="c1", retailer="X",
                       url="http://x/1", in_stock=None)
        )
        assert store.list_offers_for_candidate("c1")[0].in_stock is None

    def test_delete_session_cascades(self, store):
        s = make_session()
        store.save_session(s)
        store.replace_candidates(
            "s1", [ProductCandidate(candidate_id="c1", title="A", url="u")],
            session=s,
        )
        store.upsert_offer(
            PriceOffer(offer_id="o1", candidate_id="c1", retailer="X", url="http://x/1")
        )
        store.log_research("s1", "search", query="gpu", result="3 hits")
        assert store.delete_session("s1") is True
        assert store.list_candidates("s1") == []
        assert store.list_offers("s1") == []
        assert store.recent_research("s1") == []
        assert store.get_active_session() is None

    def test_delete_missing_session_returns_false(self, store):
        assert store.delete_session("nope") is False

    def test_archive_session_preserves_data_and_hides_it_from_active(self, store):
        s = make_session()
        store.save_session(s)
        store.replace_candidates(
            "s1", [ProductCandidate(candidate_id="c1", title="A", url="u")],
            session=s,
        )
        archived = store.archive_session("s1")
        assert archived is not None
        assert archived.status == "completed"
        assert archived.model_extra["archived"] is True
        assert store.get_active_session() is None
        assert len(store.list_candidates("s1")) == 1
        assert store.get_session("s1") is not None

    def test_research_log_roundtrip(self, store):
        store.save_session(make_session())
        store.log_research("s1", "search", query="gpu", result="3")
        store.log_research("s1", "fetch", url="http://x/1")
        entries = store.recent_research("s1")
        assert len(entries) == 2
        assert entries[0]["kind"] == "fetch"
        assert entries[1]["query"] == "gpu"

    def test_recent_research_respects_limit(self, store):
        store.save_session(make_session())
        for i in range(5):
            store.log_research("s1", "search", query=f"q{i}")
        assert len(store.recent_research("s1", limit=2)) == 2


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class TestShoppingExtractor:
    def test_parse_json_plain(self):
        assert ShoppingExtractor._parse_json('{"a": 1}') == {"a": 1}

    def test_parse_json_fenced(self):
        fenced = '```json\n{"a": 1}\n```'
        assert ShoppingExtractor._parse_json(fenced) == {"a": 1}

    def test_parse_json_malformed_returns_empty(self):
        assert ShoppingExtractor._parse_json("not json at all") == {}

    def test_parse_json_non_dict_returns_empty(self):
        assert ShoppingExtractor._parse_json("[1, 2, 3]") == {}

    def test_merge_fills_blanks_only(self):
        s = make_session(category="graphics_card", budget_max=1000.0)
        ShoppingExtractor.merge_into_session(
            s,
            {
                "item_name": "gpu",
                "category": "laptop",
                "budget_max": 5000.0,
                "use_case": "gaming",
            },
        )
        assert s.category == "graphics_card", "existing value must not be overwritten"
        assert s.budget_max == 1000.0, "existing budget must not be overwritten"
        assert s.use_case == "gaming"

    def test_merge_creates_requirement(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(
            s,
            {"requirements": [{"key": "multi_gpu", "label": "Multi-GPU",
                               "value": "CrossFire", "criticality": "hard",
                               "status": "stated"}]},
        )
        req = s.find_requirement("multi_gpu")
        assert req is not None
        assert req.value == "CrossFire"
        assert req.criticality is Criticality.HARD
        assert req.status is RequirementStatus.STATED
        assert req.discovered_by == "user"

    def test_merge_ignores_invalid_enum_strings(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(
            s,
            {"requirements": [{"key": "k", "label": "K", "value": 1,
                               "criticality": "banana", "status": "apple"}]},
        )
        req = s.find_requirement("k")
        assert req.criticality is Criticality.SOFT
        assert req.status is RequirementStatus.STATED, "falls back to STATED"

    def test_merge_upgrades_unknown_to_stated_only(self):
        s = make_session()
        existing = Requirement(key="psu_wattage", label="PSU",
                               status=RequirementStatus.UNKNOWN)
        s.requirements.append(existing)
        ShoppingExtractor.merge_into_session(
            s,
            {"requirements": [{"key": "psu_wattage", "label": "PSU Wattage",
                               "value": 450, "status": "stated"}]},
        )
        assert existing.status is RequirementStatus.STATED
        assert existing.value == 450
        assert existing.label == "PSU Wattage"

    def test_merge_does_not_overwrite_confirmed(self):
        s = make_session()
        existing = Requirement(key="psu_wattage", label="PSU", value=450,
                               status=RequirementStatus.CONFIRMED)
        s.requirements.append(existing)
        ShoppingExtractor.merge_into_session(
            s,
            {"requirements": [{"key": "psu_wattage", "value": 999,
                               "status": "stated"}]},
        )
        assert existing.value == 450
        assert existing.status is RequirementStatus.CONFIRMED

    def test_merge_preserves_question_asked(self):
        s = make_session()
        existing = Requirement(key="k", label="K", question_asked=True)
        s.requirements.append(existing)
        ShoppingExtractor.merge_into_session(
            s, {"requirements": [{"key": "k", "value": "v", "status": "stated"}]}
        )
        assert existing.question_asked is True

    def test_merge_applies_rejected_to_template_entry(self):
        s = make_session()
        existing = Requirement(key="k", label="K",
                               status=RequirementStatus.UNKNOWN)
        s.requirements.append(existing)
        ShoppingExtractor.merge_into_session(
            s, {"requirements": [{"key": "k", "value": None,
                                  "status": "rejected"}]}
        )
        assert existing.status is RequirementStatus.REJECTED

    def test_merge_coerces_money_to_float(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(s, {"budget_max": "1500"})
        assert isinstance(s.budget_max, float)
        assert s.budget_max == 1500.0

    def test_merge_ignores_bad_money(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(s, {"budget_min": "abc"})
        assert s.budget_min is None

    def test_merge_blind_updates_model_extra(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(
            s, {"additional_info": {"template_seeded": True}}
        )
        assert s.model_extra["template_seeded"] is True

    def test_merge_tolerates_malformed_requirement_entries(self):
        s = make_session()
        ShoppingExtractor.merge_into_session(
            s, {"requirements": ["not a dict", {"label": "no key"}, {"key": "  "}]}
        )
        assert s.requirements == []

    def test_record_answer_leaves_unanswered_untouched(self):
        """An unanswered requirement is NOT the user declining it.

        This asserted ``REJECTED`` until 2026-10-05, which was wrong.
        ``REJECTED`` means "the user explicitly does not care" — a stated
        preference that SATISFIES a hard requirement.  Live, every requirement
        the user actually answered came back as ``rejected /
        "asked but not answered"``, so the record claimed the user had
        rejected their own CPU.

        Nothing needs to change here: ``question_asked`` already prevents a
        re-ask (``ShoppingSession.get_unanswered`` filters on it), so the
        status rewrite was both wrong and unnecessary.
        """
        s = make_session()
        asked = Requirement(key="k", label="K", question_asked=True)
        s.requirements.append(asked)
        ShoppingExtractor.record_answer(s, "sure whatever", {})
        assert asked.status is RequirementStatus.UNKNOWN
        assert asked.note == ""
        # The re-ask guard is question_asked, not the status.
        assert asked not in s.get_unanswered()

    def test_record_answer_never_marks_a_real_answer_rejected(self):
        """The live symptom, pinned: answers must not read as rejections."""
        s = make_session()
        cpu = Requirement(key="cpu_model", label="CPU model",
                          question_asked=True)
        s.requirements.append(cpu)
        ShoppingExtractor.record_answer(
            s, "My cpu is i7-11700K",
            {"requirements": [{"key": "cpu_model", "value": "i7-11700K"}]},
        )
        assert cpu.status is RequirementStatus.CONFIRMED
        assert cpu.note == ""

    def test_record_answer_confirms_matched_key(self):
        s = make_session()
        asked = Requirement(key="psu_wattage", label="PSU", question_asked=True)
        s.requirements.append(asked)
        ShoppingExtractor.record_answer(
            s, "450 watts", {"requirements": [{"key": "psu_wattage", "value": 450}]}
        )
        assert asked.status is RequirementStatus.CONFIRMED

    def test_new_requirements_from_normalises(self):
        result = ShoppingExtractor.new_requirements_from(
            {"new_requirements": [
                {"key": "ice_type", "criticality": "hard"},
                {"key": "", "label": "blank"},
                "garbage",
            ]}
        )
        assert len(result) == 1
        assert result[0]["key"] == "ice_type"
        assert result[0]["criticality"] is Criticality.HARD

    def test_new_requirements_from_bad_payload(self):
        assert ShoppingExtractor.new_requirements_from({}) == []
        assert ShoppingExtractor.new_requirements_from(
            {"new_requirements": "nope"}
        ) == []


# ---------------------------------------------------------------------------
# get_missing_fields
# ---------------------------------------------------------------------------


class TestGetMissingFields:
    def test_understanding_requires_item_and_category(self):
        s = make_session(item_name="", category=None)
        s.phase = ShoppingPhase.UNDERSTANDING.value
        assert get_missing_fields(s) == ["item_name", "category"]

    def test_understanding_empty_string_counts_as_missing(self):
        """An empty ``item_name`` is missing, not merely falsy-but-present."""
        s = make_session(item_name="", category="graphics_card")
        s.phase = ShoppingPhase.UNDERSTANDING.value
        assert get_missing_fields(s) == ["item_name"]

    def test_budget_requires_ceiling(self):
        s = make_session(category="graphics_card")
        s.phase = ShoppingPhase.BUDGET.value
        assert get_missing_fields(s) == ["budget_max"]
        s.budget_max = 1500.0
        assert get_missing_fields(s) == []

    def test_other_phases_have_no_required_fields(self):
        s = make_session()
        for phase in (
            ShoppingPhase.COMPATIBILITY,
            ShoppingPhase.PREFERENCES,
            ShoppingPhase.SHORTLIST,
            ShoppingPhase.COMPLETED,
        ):
            s.phase = phase.value
            assert get_missing_fields(s) == []

    def test_unknown_phase_string_does_not_raise(self):
        """An unrecognised phase falls back to UNDERSTANDING, not a crash."""
        s = make_session(category=None)
        s.phase = "not-a-phase"
        assert get_missing_fields(s) == ["category"]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def _session_with_confirmed() -> ShoppingSession:
    s = make_session(category="graphics_card", budget_max=1500.0)
    s.requirements.append(
        Requirement(key="psu_wattage", label="Power supply wattage", value=450,
                    status=RequirementStatus.CONFIRMED,
                    criticality=Criticality.HARD)
    )
    return s


class TestPrompts:
    def test_every_prompt_includes_session_context(self):
        s = _session_with_confirmed()
        candidate = ProductCandidate(
            candidate_id="c1", title="Card A", url="http://x/1",
            price=799.0, price_verified=True,
        )
        for prompt in (
            discover_attributes(s),
            next_question(s, s.requirements),
            research_price_band(s),
            build_shortlist(s, [candidate]),
            recommend_single(s, [candidate]),
            find_retailers(s, candidate),
        ):
            assert "Shopping for: graphics card" in prompt

    def test_extract_requirements_ends_with_json_instruction(self):
        prompt = extract_requirements("I want a gpu", "")
        assert prompt.rstrip().endswith("Return JSON only.")

    def test_structured_prompts_say_return_json_only(self):
        """Only the extraction prompts carry the JSON contract.

        ``recommend_single`` is a prose-generation prompt, so it must *not*
        ask for JSON.
        """
        s = _session_with_confirmed()
        candidate = ProductCandidate(candidate_id="c1", title="A", url="http://x/1")
        for prompt in (
            discover_attributes(s),
            research_price_band(s),
            find_retailers(s, candidate),
        ):
            assert "Return JSON only." in prompt
        assert "Return JSON only." not in recommend_single(s, [candidate])

    def test_json_braces_are_not_escaped_in_output(self):
        prompt = extract_requirements("I want a gpu", "")
        assert '"item_name"' in prompt
        assert "{{" not in prompt, "f-string escapes leaked into the prompt"

    def test_extraction_prompt_lists_all_fields(self):
        prompt = extract_requirements("I want a gpu", "")
        for field in (
            "item_name", "category", "use_case", "budget_min", "budget_max",
            "requirements", "clarification",
        ):
            assert field in prompt

    def test_build_shortlist_numbers_candidates_in_order(self):
        s = _session_with_confirmed()
        candidates = [
            ProductCandidate(candidate_id="c1", title="Card One", url="http://x/1",
                             price=799.0, price_verified=True),
            ProductCandidate(candidate_id="c2", title="Card Two", url="http://x/2",
                             price=999.0, price_verified=True),
        ]
        prompt = build_shortlist(s, candidates)
        assert "[1] Card One" in prompt
        assert "[2] Card Two" in prompt
        assert prompt.index("[1] Card One") < prompt.index("[2] Card Two")

    def test_build_shortlist_says_not_verified_for_unpriced(self):
        s = _session_with_confirmed()
        candidate = ProductCandidate(candidate_id="c1", title="Card",
                                     url="http://x/1", price_verified=False)
        assert "not verified" in build_shortlist(s, [candidate])


# ---------------------------------------------------------------------------
# Phase inference — one test per boundary
# ---------------------------------------------------------------------------


class TestPhaseInference:
    def test_phase_understanding_without_item(self, coord):
        coord._session = make_session(item_name="")
        assert coord._determine_phase() is ShoppingPhase.UNDERSTANDING

    def test_phase_understanding_without_category(self, coord):
        coord._session = make_session(category=None)
        assert coord._determine_phase() is ShoppingPhase.UNDERSTANDING

    def test_phase_compatibility_when_template_unanswered(self, coord):
        s = make_session(category="graphics_card")
        seed_category_template(s)
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.COMPATIBILITY

    def test_phase_compatibility_skipped_for_untemplated_category(self, coord):
        """No template for the category → COMPATIBILITY is skipped entirely."""
        s = make_session(category="towel")
        seed_category_template(s)
        assert s.requirements == []
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.BUDGET

    def test_phase_budget_without_ceiling(self, coord):
        s = make_session(category="towel")
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.BUDGET

    def test_phase_preferences_within_round_cap(self, coord):
        s = _ready_for_preferences()
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.PREFERENCES

    def test_phase_candidate_discovery_when_too_few_survive(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Only one", url="http://x/1")
        ]
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.CANDIDATE_DISCOVERY

    def test_phase_shortlist_when_three_survive(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.requirements = []
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"C{i}", url=f"http://x/{i}")
            for i in range(3)
        ]
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.SHORTLIST

    def test_phase_recommendation_after_shortlist_pick(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.requirements = []
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"C{i}", url=f"http://x/{i}")
            for i in range(3)
        ]
        s.shortlist = ["c1", "c2"]
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.RECOMMENDATION

    def test_phase_sourcing_after_single_selection(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.requirements = []
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"C{i}", url=f"http://x/{i}")
            for i in range(3)
        ]
        s.shortlist = ["c1"]
        s.selected_id = "c1"
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.SOURCING

    def test_phase_completed_when_offers_exist(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.requirements = []
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"C{i}", url=f"http://x/{i}")
            for i in range(3)
        ]
        s.shortlist = ["c1"]
        s.selected_id = "c1"
        s.offers = [PriceOffer(offer_id="o1", candidate_id="c1",
                               retailer="X", url="http://x/o")]
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.COMPLETED

    def test_phase_completed_when_abandoned(self, coord):
        s = make_session(category="graphics_card")
        s.model_extra["abandoned"] = True
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.COMPLETED

    def test_phase_attribute_resolution_when_hard_attr_missing(self, coord):
        s = _ready_for_preferences()
        s.discovery_rounds = 99
        s.ask_more = False
        s.requirements = [
            Requirement(key="psu_wattage", label="PSU", value=450,
                        status=RequirementStatus.CONFIRMED,
                        criticality=Criticality.HARD)
        ]
        # Candidates exist in sufficient numbers but none state psu_wattage.
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"C{i}", url=f"http://x/{i}")
            for i in range(3)
        ]
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.ATTRIBUTE_RESOLUTION

    def test_phase_understanding_when_no_session(self, coord):
        coord._session = None
        assert coord._determine_phase() is ShoppingPhase.UNDERSTANDING


def _ready_for_preferences() -> ShoppingSession:
    """A session that has cleared compatibility and budget.

    ``category`` is set, no HARD requirement blocks, a ceiling exists, and the
    discovery loop still has rounds left.
    """
    s = make_session(category="towel")
    s.budget_max = 100.0
    s.phase = ShoppingPhase.PREFERENCES.value
    return s


# ---------------------------------------------------------------------------
# Pick resolution
# ---------------------------------------------------------------------------


class TestPickResolution:
    def _session(self):
        s = make_session()
        s.shortlist = ["c1", "c2", "c3"]
        for cid, title in (("c1", "A"), ("c2", "B"), ("c3", "C")):
            s.candidates.append(
                ProductCandidate(candidate_id=cid, title=title, url=f"http://x/{cid}")
            )
        return s

    def test_parses_numbers_with_and(self):
        s = self._session()
        picks = _parse_picks("I like 1 and 3", s)
        assert [c.candidate_id for c in picks] == ["c1", "c3"]

    def test_parses_comma_list(self):
        s = self._session()
        picks = _parse_picks("1, 2 and 3", s)
        assert [c.candidate_id for c in picks] == ["c1", "c2", "c3"]

    def test_parses_ordinal_words(self):
        s = self._session()
        picks = _parse_picks("the first one", s)
        assert [c.candidate_id for c in picks] == ["c1"]

    def test_parses_both_as_first_two(self):
        s = self._session()
        picks = _parse_picks("both look good", s)
        assert [c.candidate_id for c in picks] == ["c1", "c2"]

    def test_clamps_out_of_range(self):
        s = self._session()
        picks = _parse_picks("number 99", s)
        assert [c.candidate_id for c in picks] == ["c3"]

    def test_no_pick_returns_empty(self):
        s = self._session()
        assert _parse_picks("I am not sure yet", s) == []

    def test_no_shortlist_returns_empty(self):
        s = make_session()
        assert _parse_picks("1 and 3", s) == []

    def test_deduplicates_repeated_picks(self):
        s = self._session()
        picks = _parse_picks("1 and 1", s)
        assert [c.candidate_id for c in picks] == ["c1"]


class TestAbandonmentDetection:
    @pytest.mark.parametrize("message", [
        "never mind",
        "Never mind, forget it",
        "cancel this",
        "start over",
        "I'm not interested anymore",
    ])
    def test_detects_abandonment(self, message):
        assert _looks_like_abandonment(message) is True

    @pytest.mark.parametrize("message", [
        "I want a graphics card",
        "under $1500",
        "1 and 3",
    ])
    def test_ignores_normal_messages(self, message):
        assert _looks_like_abandonment(message) is False

    def test_handles_empty(self):
        assert _looks_like_abandonment("") is False


# ---------------------------------------------------------------------------
# Coordinator flow
# ---------------------------------------------------------------------------


class TestCoordinatorBasics:
    def test_identity_properties(self, coord):
        assert coord.name == "shopping_coordinator"
        assert "buy" in coord.description.lower()
        assert "shop" in coord.description.lower()
        assert coord.phase == "uninitialized"
        assert coord.get_context() is None

    def test_can_handle_false_without_session(self, coord):
        assert coord.can_handle("hello", []) is False

    def test_can_handle_true_with_active_session(self, coord, store):
        store.save_session(make_session())
        assert coord.can_handle("1 and 3", []) is True

    def test_can_handle_false_when_cancelled(self, coord, store):
        s = make_session()
        s.status = "cancelled"
        store.save_session(s)
        assert coord.can_handle("hi", []) is False

    def test_status_falls_back_to_active_on_bad_value(self, coord):
        coord._session = make_session()
        coord._session.status = "not-a-status"
        assert coord.status.value == "active"

    def test_get_context_after_session(self, coord):
        coord._session = make_session(category="graphics_card")
        context = coord.get_context()
        assert context is not None
        assert context[0]["source"] == "shopping_coordinator"
        assert "graphics card" in context[0]["content"]


class TestUnderstandingPhase:
    def test_first_message_creates_session_and_seeds_template(self, coord, store):
        llm = make_llm({
            "extract shopping details": json_dumps({
                "item_name": "graphics card",
                "category": "graphics_card",
                "requirements": [],
            }),
            "follow-up": "A couple of quick questions first: what is your PSU wattage?",
        })
        response = drive(coord, "I need to buy a new graphics card", llm)
        assert response.needs_input is True
        assert response.message
        session = store.get_active_session()
        assert session is not None
        assert session.item_name == "graphics card"
        assert session.category == "graphics_card"
        assert {r.key for r in session.requirements} >= {"psu_wattage"}
        assert session.model_extra["template_seeded"] is True

    def test_persists_across_turns(self, coord, store):
        llm = make_llm({
            "extract shopping details": json_dumps({
                "item_name": "graphics card", "category": "graphics_card",
            }),
            "follow-up": "What is your power supply wattage?",
        })
        drive(coord, "I need a graphics card", llm)
        drive(coord, "450 watts", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.item_name == "graphics card"


class TestAbandonment:
    def test_abandonment_closes_session(self, coord, store):
        store.save_session(make_session())
        llm = make_llm({})
        response = drive(coord, "never mind", llm)
        assert "closed out" in response.message
        assert store.get_active_session() is None
        assert store.list_sessions(status="cancelled")

    def test_abandonment_then_resume(self, coord, store):
        store.save_session(make_session())
        drive(coord, "never mind", make_llm({}))
        # A new request clears the abandonment.
        llm = make_llm({
            "extract shopping details": json_dumps({
                "item_name": "monitor", "category": "monitor",
            }),
            "follow-up": "What size do you need?",
        })
        drive(coord, "actually, I need a monitor", llm)
        session = store.get_active_session()
        assert session is not None
        assert session.model_extra.get("abandoned") is not True


class TestBudgetPhase:
    def test_budget_researches_price_band(self, coord, store):
        llm = make_llm({
            "market price range": json_dumps({
                "low": 400, "high": 1400, "currency": "USD",
                "confidence": "medium", "note": "",
            }),
            "extract shopping details": json_dumps({"budget_max": 1500}),
            "follow-up": "Under $1500 works. Anything to avoid?",
        })
        s = make_session(category="towel", item_name="towel",
                         phase=ShoppingPhase.BUDGET.value)
        store.save_session(s)
        coord._session = None
        drive(coord, "under $1500", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.budget_max == 1500.0
        assert reloaded.price_band_low == 400.0
        assert reloaded.price_band_high == 1400.0
        assert reloaded.price_band_researched is True


class TestDiscoveryLoop:
    def test_discovers_new_requirement(self, coord, store):
        llm = make_llm({
            "other attributes materially affect": json_dumps({
                "new_requirements": [
                    {"key": "ice_type", "label": "Ice type", "criticality": "soft"}
                ],
                "ask_more": True,
            }),
            "extract shopping details": json_dumps({"requirements": []}),
            "ask the user about these outstanding": "Cubed or crushed ice?",
        })
        s = make_session(category="refrigerator", item_name="refrigerator",
                         phase=ShoppingPhase.PREFERENCES.value,
                         budget_max=2000.0)
        store.save_session(s)
        coord._session = None
        drive(coord, "a fridge with ice", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.find_requirement("ice_type") is not None
        assert reloaded.discovery_rounds == 1

    def test_ask_more_false_converges(self, coord, store):
        # Never let this reach the network: the coordinator now chains
        # preferences -> discovery in one turn, so an unmocked discovery
        # would issue real web searches from the test suite.
        coord.set_discovery(MockDiscovery([]))
        coord.set_fetcher(MockFetcher({}))

        llm = make_llm({
            "other attributes materially affect": json_dumps({
                "new_requirements": [], "ask_more": False,
            }),
            "extract shopping details": json_dumps({"requirements": []}),
        })
        s = make_session(category="refrigerator", item_name="refrigerator",
                         phase=ShoppingPhase.PREFERENCES.value,
                         budget_max=2000.0)
        s.requirements = []
        s.candidates = _three_candidates()
        store.save_session(s)
        store.replace_candidates("s1", s.candidates, session=s)
        coord._session = None

        response = drive(coord, "that's all I can think of", llm)

        # The convergence itself: the attribute loop stopped.
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.ask_more is False
        # ...and the turn did NOT die on the promise to research. It chained
        # on to the next phase, which is the bug fixed 2026-10-05: the reply
        # used to say "let me research now" and then simply stop.
        assert reloaded.phase != ShoppingPhase.PREFERENCES.value

    def test_user_saying_enough_stops_the_loop(self, coord, store):
        # See above — discovery must be offline here.
        coord.set_discovery(MockDiscovery([]))
        coord.set_fetcher(MockFetcher({}))

        llm = make_llm({"extract shopping details": json_dumps({"requirements": []})})
        s = make_session(category="refrigerator", item_name="refrigerator",
                         phase=ShoppingPhase.PREFERENCES.value,
                         budget_max=2000.0)
        s.requirements = []
        s.candidates = _three_candidates()
        store.save_session(s)
        store.replace_candidates("s1", s.candidates, session=s)
        coord._session = None
        drive(coord, "that's enough", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.ask_more is False
        assert reloaded.phase != ShoppingPhase.PREFERENCES.value

    def test_question_asked_prevents_reask(self, coord, store):
        llm = make_llm({
            "other attributes materially affect": json_dumps({
                "new_requirements": [
                    {"key": "ice_type", "label": "Ice type", "criticality": "soft"}
                ],
                "ask_more": True,
            }),
            "extract shopping details": json_dumps({"requirements": []}),
            "ask the user about these outstanding": "Cubed or crushed?",
        })
        s = make_session(category="refrigerator", item_name="refrigerator",
                         phase=ShoppingPhase.PREFERENCES.value,
                         budget_max=2000.0)
        store.save_session(s)
        coord._session = None
        drive(coord, "a fridge", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        ice = reloaded.find_requirement("ice_type")
        assert ice is not None
        assert ice.question_asked is True
        assert "ice_type" not in [r.key for r in reloaded.get_unanswered()]

    def test_round_cap_stops_discovery(self, coord, store):
        from src.plugins.orchestrators.shopping.models import MAX_DISCOVERY_ROUNDS

        s = make_session(category="towel", item_name="towel",
                         phase=ShoppingPhase.PREFERENCES.value,
                         budget_max=50.0, discovery_rounds=MAX_DISCOVERY_ROUNDS)
        store.save_session(s)
        coord._session = None
        assert coord._determine_phase() is not ShoppingPhase.PREFERENCES


class TestCandidateDiscoveryPhase:
    def test_discovers_and_stores_candidates(self, coord, store):
        page = FakePage("http://retailer.test/product/1")
        discovery = MockDiscovery(["http://retailer.test/product/1"])
        fetcher = MockFetcher({"http://retailer.test/product/1": page})
        coord.set_discovery(discovery)
        coord.set_fetcher(fetcher)

        products_json = json_dumps({
            "products": [{
                "title": "Card A", "brand": "Acme", "model": "A1",
                "price": 799, "currency": "USD", "availability": "in_stock",
                "attributes": {"psu_wattage": 250},
                "url": "http://retailer.test/product/1",
            }]
        })
        llm = make_llm({
            '"products"': products_json,
            "web search queries": json_dumps({"queries": ["gpu"]}),
        })
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.CANDIDATE_DISCOVERY.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99)
        store.save_session(s)
        coord._session = None
        drive(coord, "find me some", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.candidates, "candidate should have been stored"
        assert reloaded.candidates[0].title == "Card A"

    def test_price_not_on_page_is_not_verified(self, coord, store):
        # Page text contains no price, so the extracted price must be rejected.
        page = FakePage("http://retailer.test/product/1", text="no prices here")
        coord.set_discovery(MockDiscovery(["http://retailer.test/product/1"]))
        coord.set_fetcher(MockFetcher({"http://retailer.test/product/1": page}))
        llm = make_llm({
            '"products"': json_dumps({
                "products": [{
                    "title": "Card A", "price": 799,
                    "url": "http://retailer.test/product/1",
                }]
            }),
            "web search queries": json_dumps({"queries": ["gpu"]}),
        })
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.CANDIDATE_DISCOVERY.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99)
        store.save_session(s)
        coord._session = None
        drive(coord, "find me some", llm)
        reloaded = store.get_active_session()
        assert reloaded is not None
        if reloaded.candidates:
            candidate = reloaded.candidates[0]
            assert candidate.price_verified is False
            assert candidate.price is None


class TestSourcingPhase:
    def test_renders_offers(self, coord, store):
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.SOURCING.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99,
                         selected_id="c1", shortlist=["c1"])
        s.requirements = []
        # Two pages discovery actually retrieved. A third offer pointing at a
        # page we never saw must be stripped before it reaches the user.
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Card A",
                             url="http://costco/1", price=999.0,
                             price_verified=True),
            ProductCandidate(candidate_id="c2", title="Card A elsewhere",
                             url="http://walmart/1"),
        ]
        store.save_session(s)
        store.replace_candidates("s1", s.candidates, session=s)
        coord._session = None

        llm = make_llm({
            "find where the user can buy": json_dumps({
                "offers": [
                    {"retailer": "Costco", "url": "http://costco/1",
                     "price": 1249, "currency": "USD", "in_stock": True,
                     "is_store_only": False, "store_name": None, "note": None},
                    {"retailer": "Walmart", "url": "http://walmart/1",
                     "price": 1279, "currency": "USD", "in_stock": True,
                     "is_store_only": True, "store_name": "Local store",
                     "note": None},
                    {"retailer": "Best Buy", "url": "http://bestbuy/madeup",
                     "price": 1199, "currency": "USD", "in_stock": True,
                     "is_store_only": False, "store_name": None, "note": None},
                ],
                "recommendation": "Costco is cheaper.",
            })
        })
        response = drive(coord, "where can I buy it?", llm)
        assert "Costco" in response.message
        assert "Walmart" in response.message
        retrieved, also = response.message.split("Also stocks this:")
        # Retrieved pages keep their links ...
        assert "costco/1" in retrieved
        assert "walmart/1" in retrieved
        # ... an unretreived one keeps the retailer but loses the link and
        # every other claim about a page we never opened.
        assert "bestbuy/madeup" not in response.message
        assert "Best Buy" in also
        # Our verified price wins over the model's figure.
        assert "$999" in retrieved
        assert "1,249" not in response.message and "1249" not in response.message
        assert response.needs_input is False

    def test_no_offers_returns_source_link(self, coord, store):
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.SOURCING.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99,
                         selected_id="c1", shortlist=["c1"])
        s.requirements = []
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Card A", url="http://x/1")
        ]
        store.save_session(s)
        store.replace_candidates("s1", s.candidates, session=s)
        coord._session = None
        llm = make_llm({
            "find where the user can buy": json_dumps({"offers": []})
        })
        response = drive(coord, "where can I buy it?", llm)
        assert "http://x/1" in response.message


class TestDegradation:
    def test_graceful_when_llm_raises(self, coord, store):
        def boom(prompt, system=""):
            raise RuntimeError("model unavailable")

        response = coord.handle_message(
            "I need a graphics card", [],
            llm_call=boom, rag_search=rag_empty,
            skill_registry=MockSkillRegistry(), now_iso=NOW,
        )
        assert response.message
        assert isinstance(response.needs_input, bool)

    def test_graceful_when_discovery_raises(self, coord, store):
        class Boom:
            def find_urls(self, **kwargs):
                raise RuntimeError("search down")

        coord.set_discovery(Boom())
        llm = make_llm({"web search queries": json_dumps({"queries": ["gpu"]})})
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.CANDIDATE_DISCOVERY.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99)
        store.save_session(s)
        coord._session = None
        response = drive(coord, "find some", llm)
        assert response.message

    def test_graceful_when_fetch_raises(self, coord, store):
        coord.set_discovery(MockDiscovery(["http://retailer.test/p/1"]))
        coord.set_fetcher(MockFetcher(raise_on={"http://retailer.test/p/1"}))
        llm = make_llm({"web search queries": json_dumps({"queries": ["gpu"]})})
        s = make_session(category="towel", item_name="gpu",
                         phase=ShoppingPhase.CANDIDATE_DISCOVERY.value,
                         budget_max=1500.0, ask_more=False, discovery_rounds=99)
        store.save_session(s)
        coord._session = None
        response = drive(coord, "find some", llm)
        assert response.message

    def test_handler_exception_does_not_kill_session(self, coord, store):
        store.save_session(make_session())
        coord._session = None

        def explode(*args, **kwargs):
            raise RuntimeError("kaboom")

        coord._extractor.extract_details = explode  # type: ignore[assignment]
        response = drive(coord, "I want a graphics card", make_llm({}))
        assert response.message
        assert store.get_active_session() is not None


class TestCheckIn:
    def test_returns_none_without_session(self, coord, store):
        assert coord.check_in(
            llm_call=make_llm({}), rag_search=rag_empty,
            skill_registry=MockSkillRegistry(), now_iso=NOW,
        ) is None

    def test_returns_none_without_track_price(self, coord, store):
        store.save_session(make_session())
        coord._session = None
        assert coord.check_in(
            llm_call=make_llm({}), rag_search=rag_empty,
            skill_registry=MockSkillRegistry(), now_iso=NOW,
        ) is None

    def test_returns_none_with_track_price_in_mvp(self, coord, store):
        s = make_session()
        s.model_extra["track_price"] = True
        store.save_session(s)
        coord._session = None
        assert coord.check_in(
            llm_call=make_llm({}), rag_search=rag_empty,
            skill_registry=MockSkillRegistry(), now_iso=NOW,
        ) is None


# ---------------------------------------------------------------------------
# URL filtering / discovery
# ---------------------------------------------------------------------------


class TestUrlFiltering:
    @pytest.mark.parametrize("url", [
        "https://retailer.test/product/12345",
        "https://retailer.test/p/dp/xyz",
        "http://shop.test/item",
    ])
    def test_accepts_product_urls(self, url):
        assert is_product_url(url) is True

    @pytest.mark.parametrize("url", [
        "https://retailer.test/",
        "https://retailer.test",
        "https://retailer.test/search?q=gpu",
        "https://retailer.test/s?k=gpu",
        "https://retailer.test/category/gpus",
        "https://retailer.test/browse/gpus",
        "https://retailer.test/store-locator/12345",
        "ftp://retailer.test/file",
        "not a url",
        "",
    ])
    def test_rejects_non_product_urls(self, url):
        assert is_product_url(url) is False

    def test_dedupe_key_ignores_query_and_case(self):
        a = dedupe_key("https://Retailer.Test/Product/1?utm_source=x")
        b = dedupe_key("https://retailer.test/Product/1")
        assert a == b

    def test_dedupe_key_keeps_distinct_paths(self):
        assert dedupe_key("https://x.test/a") != dedupe_key("https://x.test/b")


class TestCandidateDiscoveryUrls:
    def test_dedupes_across_queries(self):
        discovery = CandidateDiscovery()
        urls = discovery.find_urls(
            queries=["gpu"], profiles=[], max_results=20
        )
        assert urls == []

    def test_orders_retailers_by_hostility(self):
        profiles = profiles_for("graphics_card")
        assert profiles
        ranks = [
            {"low": 0, "medium": 1, "high": 2}[p.bot_hostility.value]
            for p in profiles
        ]
        assert ranks == sorted(ranks), "retailers must be sorted best-behaved first"

    def test_unknown_category_returns_low_hostility_first(self):
        profiles = profiles_for("underwater-basket-weaving")
        assert profiles
        assert profiles[0].bot_hostility is BotHostility.LOW

    # -- market routing (added 2026-10-05: a Canadian shopper was shown US
    # retailers, whose prices and stock are meaningless to them) --

    def test_canadian_market_returns_only_canadian_retailers(self):
        profiles = profiles_for("graphics_card", "CA")
        assert profiles, "a Canadian market must have retailers"
        for p in profiles:
            assert p.country == "CA", f"{p.domain} is not a Canadian retailer"
        domains = {p.domain for p in profiles}
        assert "newegg.ca" in domains
        assert not any(d.endswith(".com") for d in domains), (
            "US domains leaked into the Canadian result"
        )

    def test_us_market_is_the_default(self):
        """The default must not change for existing callers."""
        profiles = profiles_for("graphics_card")
        assert profiles
        assert all(p.country == "US" for p in profiles)

    def test_empty_country_falls_back_to_us(self):
        assert [p.domain for p in profiles_for("graphics_card", "")] == [
            p.domain for p in profiles_for("graphics_card")
        ]

    def test_unknown_canadian_category_uses_canadian_defaults(self):
        """A category with no CA hint table must not borrow the US list."""
        profiles = profiles_for("underwater-basket-weaving", "CA")
        assert profiles
        assert all(p.country == "CA" for p in profiles)

    def test_country_guard_wins_over_a_hint_table_typo(self):
        """The filter is applied after the table, so a bad entry cannot leak."""
        from src.plugins.orchestrators.shopping import retailers as R

        poisoned = dict(R._CATEGORY_HINTS)
        poisoned["poisoned"] = ("target.com", "newegg.ca")
        original = R._CATEGORY_HINTS_CA
        R._CATEGORY_HINTS_CA = {**original, "poisoned": poisoned["poisoned"]}
        try:
            profiles = R.profiles_for("poisoned", "CA")
        finally:
            R._CATEGORY_HINTS_CA = original
        assert profiles
        assert all(p.country == "CA" for p in profiles), (
            "the cross-market guard must survive a bad hint table"
        )

    def test_canadian_profiles_have_verified_search_urls(self):
        """Every CA template was fetched before being written.

        A search URL that 404s yields zero candidates and reads as "this
        retailer doesn't stock it" — so an unverified template must not be
        shipped.  The live check lives in the docstring of retailers.py.
        """
        from src.plugins.orchestrators.shopping.retailers import RETAILER_PROFILES
        ca = [p for p in RETAILER_PROFILES if p.country == "CA"]
        assert ca, "expected Canadian profiles"
        for p in ca:
            assert p.search_url_template, f"{p.domain} has no search template"
            assert p.notes, f"{p.domain} needs notes for the extraction prompt"
            # Template must be renderable, not a bare placeholder.
            url = p.search_url("rtx 3060")
            assert url.startswith("https://")
            assert "rtx" in url

    def test_notes_for_known_domain(self):
        notes = CandidateDiscovery.notes_for("https://www.amazon.com/dp/B01")
        assert "Amazon" in notes

    def test_notes_for_unknown_domain_is_empty(self):
        assert CandidateDiscovery.notes_for("https://unknown.test/p/1") == ""

    def test_web_search_urls_extracted(self):
        class Result:
            url = "https://retailer.test/product/9"

        class Response:
            results = [Result()]

        class Skill:
            def execute(self, query):
                return Response()

        discovery = CandidateDiscovery(web_search_skill=Skill())
        assert discovery._web_search_urls("gpu") == [
            "https://retailer.test/product/9"
        ]

    def test_web_search_failure_returns_empty(self):
        class Skill:
            def execute(self, query):
                raise RuntimeError("down")

        assert CandidateDiscovery(web_search_skill=Skill())._web_search_urls("x") == []


class TestRetailers:
    def test_search_url_percent_encodes(self):
        profile = next(p for p in RETAILER_PROFILES if p.name == "Newegg")
        url = profile.search_url("crossfire gpu 1500")
        assert " " not in url
        assert "%20" in url or "+" in url

    def test_high_hostility_sites_are_marked(self):
        high = [p for p in RETAILER_PROFILES if p.bot_hostility is BotHostility.HIGH]
        assert {p.name for p in high} >= {"Amazon", "Costco", "Walmart"}
        assert all(p.notes for p in high), "high-hostility notes must be filled"


# ---------------------------------------------------------------------------
# Registry interaction
# ---------------------------------------------------------------------------


class TestOrchestratorConfig:
    """Config loading for ``config/orchestrator_plugins.json``."""

    def test_defaults_when_file_missing(self, tmp_path):
        cfg = load_configs(tmp_path / "absent.json")
        assert cfg.shopping.enabled is True
        # The browser is OFF by default — it must never be implied.
        assert cfg.shopping.browser_enabled is False
        assert cfg.shopping.resolve_browser() is False
        assert cfg.shopping.browser_idle_timeout == 120.0
        assert cfg.shopping.fetch_timeout == 20.0

    def test_reads_the_real_config_file(self):
        cfg = load_configs(
            Path(__file__).resolve().parents[1]
            / "config"
            / "orchestrator_plugins.json"
        )
        assert cfg.shopping.enabled is True
        assert cfg.shopping.browser_enabled is False

    def test_shipped_sample_is_valid_json_and_safe(self):
        """The shipped sample must parse and must not enable the browser."""
        sample = (
            Path(__file__).resolve().parents[1]
            / "config"
            / "orchestrator_plugins.json.sample"
        )
        assert sample.exists(), "orchestrator_plugins.json.sample is missing"
        import json as _json

        raw = _json.loads(sample.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        assert raw["shopping_coordinator"]["browser_enabled"] is False

    def test_malformed_file_degrades_to_defaults(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not valid json", encoding="utf-8")
        cfg = load_configs(bad)
        assert cfg.shopping.enabled is True
        assert cfg.shopping.resolve_browser() is False

    def test_non_object_file_degrades_to_defaults(self, tmp_path):
        listy = tmp_path / "list.json"
        listy.write_text("[]", encoding="utf-8")
        cfg = load_configs(listy)
        assert cfg.shopping.enabled is True

    def test_enabled_false_is_honoured(self):
        cfg = ShoppingConfig.from_dict({"enabled": False})
        assert cfg.enabled is False

    def test_browser_defaults_false_when_key_absent(self):
        assert ShoppingConfig.from_dict({}).browser_enabled is False

    def test_browser_env_var_can_enable(self, monkeypatch):
        monkeypatch.setenv("CORA_SHOPPING_ENABLE_BROWSER", "1")
        cfg = ShoppingConfig.from_dict({"browser_enabled": False})
        assert cfg.resolve_browser() is True

    def test_browser_env_var_false_cannot_override_file_true(
        self, monkeypatch
    ):
        monkeypatch.setenv("CORA_SHOPPING_ENABLE_BROWSER", "0")
        cfg = ShoppingConfig.from_dict({"browser_enabled": True})
        # The env var only ever adds capability, never removes it.
        assert cfg.resolve_browser() is True

    def test_string_booleans_are_coerced(self):
        cfg = ShoppingConfig.from_dict(
            {"enabled": "false", "browser_enabled": "yes"}
        )
        assert cfg.enabled is False
        assert cfg.browser_enabled is True

    def test_numeric_settings_are_coerced(self):
        cfg = ShoppingConfig.from_dict(
            {"browser_idle_timeout": "45", "fetch_timeout": 9}
        )
        assert cfg.browser_idle_timeout == 45.0
        assert cfg.fetch_timeout == 9.0

    def test_junk_numeric_settings_fall_back(self):
        cfg = ShoppingConfig.from_dict(
            {"browser_idle_timeout": "soon", "fetch_timeout": None}
        )
        assert cfg.browser_idle_timeout == 120.0
        assert cfg.fetch_timeout == 20.0

    def test_unknown_orchestrators_default_to_enabled(self):
        cfg = load_configs(Path("/nonexistent/orchestrator_plugins.json"))
        assert cfg.is_enabled("vacation_planner") is True


class TestConfigReachesCoordinator:
    """The loaded settings must actually reach the page fetcher."""

    def test_coordinator_passes_settings_to_fetcher(self, store):
        coord = ShoppingCoordinator(
            store=store,
            browser_enabled=False,
            fetch_timeout=7.5,
            browser_idle_timeout=45.0,
        )
        assert coord.browser_enabled is False
        fetcher = coord._get_fetcher()
        assert fetcher.browser_enabled is False
        assert fetcher._timeout == 7.5
        assert fetcher._browser_idle_timeout == 45.0

    def test_coordinator_default_never_enables_browser(self, store):
        """Regression: a bare constructor must not opt into Chromium."""
        coord = ShoppingCoordinator(store=store)
        assert coord.browser_enabled is False
        assert coord._get_fetcher().browser_enabled is False


class TestRegistryInteraction:
    def test_registers_with_the_real_registry(self, store):
        from src.plugins.orchestrators.registry import OrchestratorRegistry

        registry = OrchestratorRegistry()
        coordinator = ShoppingCoordinator(store=store)
        registry.register(coordinator)
        assert coordinator.name in registry.names
        assert coordinator.name in registry
        assert registry.has("shopping_coordinator")
        assert coordinator in registry.list_all()

    def test_only_one_orchestrator_active_at_a_time(self, store):
        from src.plugins.orchestrators.registry import OrchestratorRegistry
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )
        from src.plugins.orchestrators.vacation.store import TripStore

        registry = OrchestratorRegistry()
        shopping = ShoppingCoordinator(store=store)
        vacation = VacationPlannerOrchestrator(
            trip_store=TripStore(Path(tempfile.mkdtemp()) / "trips.db")
        )
        registry.register(shopping)
        registry.register(vacation)
        registry.activate("shopping_coordinator")
        assert registry.get_active().name == "shopping_coordinator"
        registry.activate("vacation_planner")
        assert registry.get_active().name == "vacation_planner"


# ---------------------------------------------------------------------------
# End-to-end scenario (network-free)
# ---------------------------------------------------------------------------


class TestFullConversation:
    def test_gpu_shopping_conversation(self, store):
        """Walk the reference transcript with discovery stubbed out."""
        coordinator = ShoppingCoordinator(store=store)
        coordinator.set_discovery(MockDiscovery([]))
        coordinator.set_fetcher(MockFetcher({}))

        extraction = {
            "item_name": "graphics card", "category": "graphics_card",
            "requirements": [],
        }
        budget = {
            "item_name": None, "category": None, "budget_max": 1500,
            "requirements": [],
        }
        psu_answer = {
            "item_name": None, "category": None,
            "requirements": [
                {"key": "psu_wattage", "label": "Power supply wattage",
                 "value": 450, "criticality": "hard", "status": "stated"},
                {"key": "form_factor", "label": "Case form factor",
                 "value": "ATX", "criticality": "hard", "status": "stated"},
                {"key": "length_mm", "label": "Maximum card length",
                 "value": 300, "criticality": "hard", "status": "stated"},
            ],
        }
        crossfire = {
            "item_name": None, "category": None,
            "requirements": [
                {"key": "multi_gpu", "label": "Multi-GPU support",
                 "value": "CrossFire", "criticality": "hard", "status": "stated"}
            ],
        }

        def route(prompt: str) -> str:
            # Match on the *user's quoted message*, not the whole prompt: the
            # extraction template contains its own worked examples that include
            # the phrases "under $1500" and "450 watt".
            low = prompt.lower()
            quoted = _quoted_message(prompt)
            if "market price range" in low:
                return json_dumps({
                    "low": 400, "high": 1400, "currency": "USD",
                    "confidence": "medium", "note": "",
                })
            if "other attributes materially affect" in low:
                return json_dumps({"new_requirements": [], "ask_more": False})
            if "extract shopping details" in low:
                if "under $1500" in quoted:
                    return json_dumps(budget)
                if "450 watt" in quoted:
                    return json_dumps(psu_answer)
                if "crossfire" in quoted:
                    return json_dumps(crossfire)
                return json_dumps(extraction)
            return "A couple of quick questions first: what is your PSU wattage?"

        llm = make_llm({
            "extract shopping details": route,
            "market price range": json_dumps({
                "low": 400, "high": 1400, "currency": "USD",
                "confidence": "medium", "note": "",
            }),
            "other attributes materially affect": json_dumps({
                "new_requirements": [], "ask_more": False,
            }),
        }, default="A couple of quick questions first: what is your PSU wattage?")

        # 1. Opening request — identifies the item and seeds the template.
        r1 = drive(coordinator, "I need to buy a new graphics card", llm)
        assert r1.needs_input is True
        first = store.get_active_session()
        assert first is not None
        assert first.item_name == "graphics card"
        assert first.category == "graphics_card"
        assert first.find_requirement("psu_wattage") is not None
        assert first.model_extra["template_seeded"] is True

        # 2. Compatibility answer.
        drive(coordinator, "windows 11, i7, 450 watt", llm)
        after_psu = store.get_active_session()
        assert after_psu is not None
        assert after_psu.find_requirement("psu_wattage").value == 450

        # 3. Budget — triggers price-band research.
        drive(coordinator, "under $1500", llm)
        after_budget = store.get_active_session()
        assert after_budget is not None
        assert after_budget.budget_max == 1500.0
        assert after_budget.price_band_researched is True
        assert after_budget.price_band_low == 400.0
        assert after_budget.price_band_high == 1400.0

        # 4. A hard preference stated outright.
        drive(coordinator, "Crossfire compatible", llm)
        after_pref = store.get_active_session()
        assert after_pref is not None
        assert after_pref.find_requirement("multi_gpu") is not None

        # State persisted across every turn.
        reloaded = store.get_active_session()
        assert reloaded is not None
        assert reloaded.budget_max == 1500.0
        assert reloaded.find_requirement("multi_gpu").value == "CrossFire"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def json_dumps(payload: dict) -> str:
    """Serialise *payload* to a JSON string for use as a mock LLM route."""
    import json

    return json.dumps(payload)


def _quoted_message(prompt: str) -> str:
    """Extract the ``User message: "..."`` span from an extraction prompt.

    Test routes must key off this rather than the whole prompt, because the
    prompt template embeds worked examples containing phrases like
    ``"under $1500"`` that also appear in real user turns.
    """
    import re

    match = re.search(r'User message:\s*"([^"]*)"', prompt)
    return match.group(1).lower() if match else ""