"""Regression tests for two misrouting bugs found live on 2026-10-05.

Bug 1 — the action classifier never activated an orchestrator.
    ``ActionClassifier.classify`` reads ``activate_orchestrator`` off the
    model's JSON, but the prompt never made orchestrating part of the task.
    Two things were wrong: the "Respond with JSON only" block omitted the
    field entirely (a field that is parsed but never offered is
    indistinguishable from one that does not exist), and — the structural
    cause — the numbered "Determine:" checklist the model reasons through
    asked five questions, none of them about workflows.  The model worked the
    list and never considered activating anything; the prose rules naming the
    right answer were skimmed and ignored.  Both are fixed by putting
    orchestrators *in the checklist*, and by instructing the model to decide
    from each orchestrator's description rather than from keywords.

    ⚠️ A hard-coded product-noun cue list was tried first and reverted.  It
    worked, and it was wrong: it re-encoded the classifier's job in Python,
    would miss every product not enumerated, and had to be edited in the
    generic registry to teach one orchestrator about its own domain.  The LLM
    is the right owner of this generalisation.  See the git history for that
    revert.

Bug 2 — the wiki search matched on substrings and weak qualifiers.
    Two independent defects, both of which retrieved a Baltimore→Raleigh
    itinerary for "I need to buy a new graphics card under $600":

    a) substring matching, so "to" matched inside "Balti**to**re";
    b) "new" (and similar qualifiers) were absent from the stop-word list,
       so it matched "New Haven" / "new hotel".

    Also fixed: trip pages carry origin/destination outside the title, so a
    place query found nothing until those keys counted as topic evidence.

These tests pin the *fixes*, and — just as importantly — pin that the trip
planning behaviour that was working before still works.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.query.action_classifier import ActionClassifier
from src.wiki.store import WikiStore


# ── Bug 1: the classifier prompt ─────────────────────────────────────────

def _classifier_prompt_text(source: str) -> str:
    """The prompt is assembled inside classify(); assert on the module text.

    Reading the source keeps this test independent of the LLM and of how the
    prompt is assembled, so it cannot pass just because a stub changed.
    """
    return source


@pytest.fixture
def classifier_source() -> str:
    return Path("src/query/action_classifier.py").read_text(encoding="utf-8")


def test_response_schema_advertises_activate_orchestrator(classifier_source):
    """The JSON block must contain the field, not just the prose rules.

    A field that is parsed but never offered is indistinguishable from a
    field that does not exist.
    """
    schema_start = classifier_source.index("Respond with JSON only:")
    schema_end = classifier_source.index("action_params: For Tier 1 skills")
    schema = classifier_source[schema_start:schema_end]
    assert '"activate_orchestrator"' in schema


def test_schema_marks_the_field_nullable(classifier_source):
    """It must be offerable as null, or the model must invent a value."""
    schema_start = classifier_source.index("Respond with JSON only:")
    schema_end = classifier_source.index("action_params: For Tier 1 skills")
    schema = classifier_source[schema_start:schema_end]
    assert "or null" in schema.split('"activate_orchestrator"')[1][:80]


def test_prompt_lists_orchestration_in_the_reasoning_checklist(classifier_source):
    """The "Determine:" list must ASK about orchestrators.

    This is the structural bug found on 2026-10-05.  The prompt explained
    orchestrators in prose and listed the field in the JSON schema, but the
    numbered checklist the model actually reasons through asked five
    questions and none of them was "does this start a workflow?".  A model
    works the list and answers it; the prose is skimmed.  So orchestration
    was structurally optional, and mistral skipped it every time.
    """
    determine_start = classifier_source.index("Determine:")
    determine_end = classifier_source.index("Respond with JSON only:")
    checklist = classifier_source[determine_start:determine_end]
    assert "orchestrator" in checklist.lower()
    # It must be asked before the skill/search questions, so a workflow
    # short-circuits the rest rather than competing with them.
    orchestrator_pos = checklist.lower().index("orchestrator")
    skills_pos = checklist.index("Which skills")
    assert orchestrator_pos < skills_pos


def test_prompt_says_decide_from_description_not_keywords(classifier_source):
    """Generalisation must be instructed, not merely hoped for.

    The orchestrator's own description is what carries its domain.  A model
    told to match "keywords" will match only the products it can name, which
    is the hard-coded-list failure mode moved from Python into the prompt.
    """
    assert "do NOT match on keywords" in classifier_source
    assert "DESCRIPTION" in classifier_source


def test_prompt_warns_against_putting_orchestrator_in_skills(classifier_source):
    """The field mix-up must be named, or the model repeats it.

    Live: asked for a refrigerator, the model emitted
    ``"relevant_skills": ["shopping_coordinator"]`` with
    ``"activate_orchestrator": null`` while its reasoning named the
    orchestrator correctly.
    """
    flat = classifier_source.replace("\n", " ")
    assert "never in relevant_skills" in flat
    assert "discarded" in flat


def test_prompt_distinguishes_buying_from_being_reminded(classifier_source):
    """The live misreading: "buy X" was classified as "create a todo"."""
    assert "help deciding" in classifier_source
    assert "relevant_skills=[\"todo_ops\"]" in classifier_source


def test_prompt_still_protects_single_lookups(classifier_source):
    """The narrow case must survive, or every question starts a workflow."""
    assert "what time is the sunset" in classifier_source


def test_prompt_keeps_trip_planning_rule(classifier_source):
    """Fixing shopping must not erode the vacation route."""
    assert "activate the trip" in classifier_source


def test_prompt_separates_planning_from_asking_about_past_trips(classifier_source):
    """"When did we visit Aruba?" is a search, not a workflow start.

    Adding the shopping rule pushed the model the other way: on 2026-10-05
    "When did we visit Aruba?" and "What should I pack for Aruba?" started
    activating vacation_planner, which would have broken the documented
    behaviour that personal trip questions are answered from documents.
    """
    flat = classifier_source.replace("\n", " ")
    assert "when did we visit Aruba?" in flat
    assert "do NOT" in flat and "activate; these are questions" in flat


class TestOrchestratorRouting:
    """Parsing side: a returned orchestrator must survive into the plan."""

    def test_travel_request_does_not_fall_into_shopping(self):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        registry = _FakeRegistry(["shopping_coordinator"])
        fake = FakeModel(json.dumps({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": "shopping_coordinator",
        }))
        clf = ActionClassifier(_router_with_fake(fake),
                               orchestrator_registry=registry)

        plan = clf.classify("Let's plan a road trip", [])

        assert plan.activate_orchestrator is None

    @pytest.mark.parametrize("query", ["Hi", "Hey there", "How are you today"])
    def test_social_openers_are_greetings(self, query):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake
        from src.core.contracts import IntentType

        registry = _FakeRegistry(["shopping_coordinator"])
        fake = FakeModel(json.dumps({
            "intent": "question",
            "search_type": "document_search",
            "relevant_skills": ["shopping_coordinator"],
            "context_sources": [],
            "activate_orchestrator": "shopping_coordinator",
        }))
        clf = ActionClassifier(_router_with_fake(fake),
                               orchestrator_registry=registry)

        plan = clf.classify(query, [])

        assert plan.intent is IntentType.GREETING
        assert plan.search_type == "none"
        assert plan.relevant_skills == ()
        assert plan.activate_orchestrator is None

    def test_orchestrator_is_carried_into_the_plan(self, tmp_path):
        from tests.test_phase_b_integration import (  # noqa: PLC0415
            FakeModel, _router_with_fake,
        )
        from src.core.contracts import SkillCapability  # noqa: PLC0415

        registry = _FakeRegistry(["shopping_coordinator", "vacation_planner"])
        fake = FakeModel(json.dumps({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": "shopping_coordinator",
            "reasoning": "user wants to buy a product",
        }))
        clf = ActionClassifier(_router_with_fake(fake),
                              orchestrator_registry=registry)
        caps = [SkillCapability(skill_name="todo_ops",
                                context_description="todos")]
        plan = clf.classify("I need to buy a new graphics card under $600", caps)
        assert plan.activate_orchestrator == "shopping_coordinator"

    @pytest.mark.parametrize("response", [
        json.dumps({
            "intent": "question",
            "search_type": "document_search",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": None,
            "reasoning": "historical question",
        }),
        "not valid JSON",
    ])
    def test_historical_trip_question_does_not_auto_match_orchestrator(self, response):
        from tests.test_phase_b_integration import (  # noqa: PLC0415
            FakeModel, _router_with_fake,
        )

        registry = _FakeRegistry(["vacation_planner"])
        fake = FakeModel(response)
        clf = ActionClassifier(_router_with_fake(fake),
                              orchestrator_registry=registry)
        plan = clf.classify("When did we visit Aruba?", [])

        assert plan.search_type == "document_search"
        assert plan.activate_orchestrator is None

    def test_unknown_orchestrator_is_rejected(self):
        """A hallucinated name must not reach activate()."""
        from tests.test_phase_b_integration import (  # noqa: PLC0415
            FakeModel, _router_with_fake,
        )

        registry = _FakeRegistry(["shopping_coordinator"])
        fake = FakeModel(json.dumps({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": "amazon_buyer",
            "reasoning": "made up",
        }))
        clf = ActionClassifier(_router_with_fake(fake),
                              orchestrator_registry=registry)
        assert clf.classify("buy a toaster", []).activate_orchestrator is None

    def test_personal_future_trip_lookup_stays_on_document_search(self):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        registry = _FakeRegistry(["vacation_planner"])
        fake = FakeModel(json.dumps({
            "intent": "question",
            "search_type": "document_search",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": None,
            "reasoning": "next cruise details are personal stored knowledge",
        }))
        clf = ActionClassifier(
            _router_with_fake(fake),
            orchestrator_registry=registry,
        )

        plan = clf.classify(
            "What islands are we going to on my next cruise?",
            [],
            allow_orchestrator_activation=False,
        )

        assert plan.search_type == "document_search"
        assert plan.activate_orchestrator is None
        assert plan.suggest_expert is None

    def test_cora_classification_can_disable_orchestrator_activation(self):
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        registry = _FakeRegistry(["shopping_coordinator"])
        fake = FakeModel(json.dumps({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": "shopping_coordinator",
            "reasoning": "model suggested Expert workflow",
        }))
        clf = ActionClassifier(
            _router_with_fake(fake),
            orchestrator_registry=registry,
        )

        plan = clf.classify(
            "I need to buy a laptop",
            [],
            allow_orchestrator_activation=False,
        )

        assert plan.activate_orchestrator is None
        assert plan.suggest_expert == "shopping_coordinator"

    def test_orchestrators_supply_their_own_activation_markers(self):
        """The classifier should query orchestrators for their own domain markers."""
        from tests.test_phase_b_integration import FakeModel, _router_with_fake

        class MarkerOrchestrator:
            name = "marker_orchestrator"
            description = "Product choice workflow for buying and comparing items."

            def get_activation_markers(self):
                return ("buy", "purchase", "compare")

            def matches_query(self, query):
                return any(marker in query.lower() for marker in self.get_activation_markers())

        class MarkerRegistry:
            def __init__(self, orch):
                self._orch = orch

            def list_all(self):
                return [self._orch]

            def get(self, name):
                return self._orch if name == self._orch.name else None

            def has(self, name):
                return name == self._orch.name

        registry = MarkerRegistry(MarkerOrchestrator())
        fake = FakeModel(json.dumps({
            "intent": "action",
            "search_type": "none",
            "relevant_skills": [],
            "context_sources": [],
            "activate_orchestrator": "marker_orchestrator",
        }))
        clf = ActionClassifier(_router_with_fake(fake), orchestrator_registry=registry)

        assert clf.classify("buy a new monitor", []).activate_orchestrator == "marker_orchestrator"
        assert clf.classify("plan a road trip", []).activate_orchestrator is None


class _FakeRegistry:
    def __init__(self, names: list[str]) -> None:
        self._names = set(names)
        self._orchestrators = {name: _FakeOrchestrator(name) for name in names}

    def list_all(self):  # pragma: no cover - not used by these tests
        return list(self._orchestrators.values())

    def get(self, name: str):
        return self._orchestrators.get(name)

    def has(self, name: str) -> bool:
        return name in self._names


class _FakeOrchestrator:
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"{name} workflow"

    def matches_query(self, query: str) -> bool:
        text = query.lower()
        if self.name == "shopping_coordinator":
            return any(marker in text for marker in (
                "buy", "purchase", "product", "shop", "compare",
                "graphics card", "laptop", "monitor", "toaster", "fridge",
            ))
        if self.name == "vacation_planner":
            return any(marker in text for marker in (
                "trip", "vacation", "travel", "road trip", "cruise",
                "itinerary", "hotel", "destination", "visit",
            ))
        return False




# ── Bug 2: the wiki search ──────────────────────────────────────────────

_TRIP_PAGE = """---
scope: "trip"
plan_id: "abc123"
origin: "Baltimore MD"
destination: "Raleigh NC"
distance_miles: 300.2
title: "Baltimore MD to Raleigh NC Road Trip"
type: "travel"
created: "2026-10-05"
updated: "2026-10-05"
tags: ["road-trip", "trip-detail"]
---

# Baltimore MD to Raleigh NC

Home2 Suites by Hilton East Haven New Haven - 0.3 mi off the ramp.
Arrive 14:30, check into your hotel, then dinner.
"""


@pytest.fixture
def wiki(tmp_path: Path) -> WikiStore:
    root = tmp_path / "wiki"
    (root / "travel").mkdir(parents=True)
    (root / "travel" / "trip-abc123.md").write_text(
        _TRIP_PAGE, encoding="utf-8"
    )
    return WikiStore(root)


class TestWikiSearchLeak:
    def test_graphics_card_does_not_retrieve_a_trip_page(self, wiki):
        """The live failure: 4 trip pages for a product question.

        Matched on "new" (New Haven) and on "to" inside "Baltimore".
        """
        pages = wiki.search("I need to buy a new graphics card under $600")
        assert pages == []

    @pytest.mark.parametrize("query", [
        "a new laptop",
        "new headphones",
        "I want a new phone",
        "best new monitor under 300",
    ])
    def test_no_product_query_ever_matches_a_trip_page(self, wiki, query):
        assert wiki.search(query) == []

    def test_substring_is_not_a_match(self, wiki):
        """"to" must not match inside "Baltimore"/"Raleigh"."""
        assert wiki.search("to") == []

    def test_short_fragment_does_not_match_inside_a_word(self, wiki):
        assert wiki.search("ral") == []


class TestWikiSearchStillWorks:
    """Everything below worked before the fix and must keep working."""

    def test_destination_in_topic_metadata_is_found(self, wiki):
        """origin/destination live outside the title but state the subject."""
        pages = wiki.search("Where should I stay in Raleigh?")
        assert len(pages) == 1

    @pytest.mark.parametrize("query", [
        "Where should I stay in Raleigh?",
        "Raleigh?",
        "Raleigh, please",
        "Raleigh.",
        "(Raleigh)",
        "Raleigh!",
    ])
    def test_trailing_punctuation_does_not_break_matching(self, wiki, query):
        """A question mark must not become part of the term.

        Word-boundary matching introduced this hazard: boundary assertions
        treat "?" as a word character, so "raleigh?" could never match
        "raleigh".  Tokenising must strip punctuation.
        """
        assert len(wiki.search(query)) == 1

    def test_origin_is_found(self, wiki):
        assert len(wiki.search("trip leaving Baltimore")) == 1

    def test_title_terms_are_found(self, wiki):
        assert len(wiki.search("road trip")) == 1

    def test_body_terms_are_found_at_lower_rank(self, wiki):
        """A prose-only mention still retrieves, rather than being dropped."""
        assert len(wiki.search("Hilton")) == 1

    def test_body_match_ranks_below_topic_match(self, wiki):
        """'dinner' is body-only; 'Raleigh' is in the title and topic keys."""
        by_topic = wiki.search("Raleigh")
        by_body = wiki.search("dinner")
        assert by_topic[0].relative_path == by_body[0].relative_path

    def test_plan_scope_still_isolates_trips(self, wiki):
        """The trip-scoping behaviour from 2026-10-04 must survive."""
        assert wiki.search("Raleigh", plan_id="abc123")
        assert wiki.search("Raleigh", plan_id="other-plan") == []

    def test_empty_query_returns_nothing(self, wiki):
        assert wiki.search("") == []
        assert wiki.search("   ") == []

    def test_stopword_only_query_returns_nothing(self, wiki):
        """Every word filtered as a stop word -> no terms -> no results."""
        assert wiki.search("what is the") == []

    def test_hyphenated_tag_still_matches_its_word(self, wiki):
        """"road-trip" must still match the term "trip"."""
        assert len(wiki.search("trip")) == 1
