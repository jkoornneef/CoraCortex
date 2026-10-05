"""
Shopping Coordinator Orchestrator — multi-phase product research and advice.

The distinguishing idea is a **live requirement set**.  Unlike a fixed
questionnaire, the LLM may surface a new attribute nobody mentioned at any
turn; the coordinator stores it, asks about it once, and remembers that it
asked.  The loop converges when the LLM returns ``ask_more: false``, when a
round cap is hit, or when the user says "enough".

Phase is a pure function of persisted data (see
``docs/ORCHESTRATOR-DESIGN.md`` §6.2) — there is deliberately **no**
``advance_phase()`` method.

See ``docs/SHOPPING-COORDINATOR.md`` for the full design.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Callable

from src.plugins.orchestrators.base import (
    OrchestratorPlugin,
    OrchestratorResponse,
    OrchestratorStatus,
)
from src.plugins.orchestrators.shopping.extractor import ShoppingExtractor
from src.plugins.orchestrators.shopping.models import (
    DEFAULT_SHORTLIST_SIZE,
    MAX_DISCOVERY_ROUNDS,
    MAX_FETCH_PER_TURN,
    MAX_QUESTIONS_PER_TURN,
    MIN_CANDIDATES,
    Criticality,
    PriceOffer,
    ProductCandidate,
    Requirement,
    RequirementStatus,
    ShoppingCheckIn,
    ShoppingPhase,
    ShoppingSession,
    seed_category_template,
)
from src.plugins.orchestrators.shopping.prompts import (
    build_shortlist,
    confirm_selection,
    find_retailers,
    handle_research_failure,
    rank_candidates,
    recommend_single,
    research_price_band,
)
from src.plugins.orchestrators.shopping.retailers import profiles_for
from src.plugins.orchestrators.shopping.store import ShoppingStore
from src.plugins.skills.base import message_ends_plugin_mode

logger = logging.getLogger(__name__)


# Phrases that mean the user wants to stop.  Abandonment is an *intent check*,
# not a phase.
#
# ⚠️ The general list now lives in ``src.plugins.skills.base`` because plugin
# mode needs the same vocabulary: a user who says "never mind" to a trip planner
# means exactly what they mean when they say it to a shopping session.  These
# two extra patterns are shopping-specific and stay here.
_SHOPPING_ABANDON_PATTERNS = (
    r"\bstop\s+shopping\b",
    r"\bi\s+(?:give|am\s+giving)\s+up\b",
)

# Retained under the old name so existing imports and tests keep working.
_ABANDON_PATTERNS = _SHOPPING_ABANDON_PATTERNS

# How many phases one user turn may walk through before stopping.
#
# A handler returns ``needs_input=False`` to say "I need nothing from the
# user; the next phase can run", and ``handle_message`` follows that chain
# (see step 5).  The bound exists because a phase whose own action does not
# move ``_determine_phase`` would otherwise re-dispatch forever: the guard is
# that every hop must both finish without asking AND change the phase.
#
# The real chain is short — preferences -> candidate discovery -> shortlist,
# with a failure branch that sets ``ask_more`` and returns to preferences.
# 4 covers it with room to spare while making an accidental cycle cheap.
_MAX_PHASE_CHAIN = 4

# "1 and 3", "the first one", "both", "1, 3 and 4"
_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}


def _looks_like_abandonment(message: str) -> bool:
    """Does *message* mean the user wants to abandon this session?

    Delegates to the shared helper (:func:`message_ends_plugin_mode`) so the
    vocabulary matches what plugin mode treats as "stop", then adds the two
    shopping-specific phrasings.  Both halves are needed: the shared list knows
    *"never mind"* and *"start over"*, this one knows *"stop shopping"*.
    """
    if not message:
        return False
    low = message.strip().lower()
    if message_ends_plugin_mode(message):
        return True
    return any(re.search(pattern, low) for pattern in _SHOPPING_ABANDON_PATTERNS)


class ShoppingCoordinator(OrchestratorPlugin):
    """Multi-phase shopping research and purchase advice.

    Parameters
    ----------
    store:
        Persistence layer for sessions, candidates, and offers.
    """

    def __init__(
        self,
        store: ShoppingStore,
        *,
        browser_enabled: bool = False,
        fetch_timeout: float = 20.0,
        browser_idle_timeout: float = 120.0,
        country: str = "",
    ) -> None:
        self._store = store
        self._extractor = ShoppingExtractor()
        self._session: ShoppingSession | None = None
        # ISO market, normally config.locale.country.  Drives which retailers
        # are searched: without it a shopper in Canada was routed to US stores
        # whose prices and stock are meaningless to them (observed 2026-10-05).
        # Empty falls back to the US list in profiles_for.
        self._country = (country or "").strip().upper()
        # Network settings, normally supplied from
        # config/orchestrator_plugins.json.  ``browser_enabled`` defaults to
        # False: launching a real browser is a visible, side-effecting action.
        self._browser_enabled = browser_enabled
        self._fetch_timeout = fetch_timeout
        self._browser_idle_timeout = browser_idle_timeout
        # Collaborators are constructed lazily and cached, because the
        # Playwright import is expensive and must not fire at main.py import
        # time.
        self._discovery: Any = None
        self._fetcher: Any = None
        self._products: Any = None

    @property
    def browser_enabled(self) -> bool:
        """Will thin pages be escalated to a real browser?"""
        return self._browser_enabled

    # -- OrchestratorPlugin interface ---------------------------------------

    @property
    def name(self) -> str:
        return "shopping_coordinator"

    @property
    def description(self) -> str:
        return (
            "Long-running product research and purchase advice. Gathers what "
            "the user needs, researches real products, reviews, and where to "
            "buy, then recommends a shortlist. Activate when the user wants "
            "to buy, shop for, compare, recommend, choose, or find a product "
            "or where to get it — including when they ask for help deciding "
            "between options (\"help me choose a bicycle\", \"what laptop "
            "should I get\", \"looking for a good headset\") and even when "
            "they do not use the word buy."
        )

    @property
    def phase(self) -> str:
        if self._session:
            return self._session.phase
        return "uninitialized"

    @property
    def status(self) -> OrchestratorStatus:
        # Derived purely from the persisted row — never from suspend()/resume().
        if self._session:
            try:
                return OrchestratorStatus(self._session.status)
            except ValueError:
                return OrchestratorStatus.ACTIVE
        return OrchestratorStatus.ACTIVE

    def get_context(self) -> list[dict[str, Any]] | None:
        if not self._session:
            return None
        return [
            {
                "source": "shopping_coordinator",
                "content": self._session.to_context_block(),
            }
        ]

    def can_handle(self, message: str, history: list[dict[str, str]]) -> bool:
        """Own the conversation only while a session is genuinely open.

        The base default returns ``True`` whenever status is ACTIVE, which is
        always for a session-less instance — that would hijack every message.
        """
        # Reload lazily: in a fresh process the session lives only in SQLite,
        # and main.py routes on can_handle() before handle_message() runs.
        if self._session is None:
            self._session = self._store.get_active_session()
        if self._session is None:
            return False
        if self._session.status != "active":
            return False
        return not self._session.model_extra.get("abandoned")

    # -- main entry point --------------------------------------------------

    def handle_message(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        # 1. Lazy reload — the only place session state crosses a process
        #    boundary.
        if self._session is None:
            self._session = self._store.get_active_session()

        # 2. Undo any previous abandonment, so a user who says "never mind" can
        #    come back rather than being permanently locked out.
        if self._session and self._session.model_extra.get("abandoned"):
            self._session.model_extra.pop("abandoned", None)
            self._session.status = "active"

        # 3. Abandonment is an intent check, not a phase.
        if _looks_like_abandonment(message):
            if self._session is not None:
                self._session.model_extra["abandoned"] = True
                self._session.status = "cancelled"
                self._store.save_session(self._session)
            return OrchestratorResponse(
                message=(
                    "No problem — I've closed out this shopping session. "
                    "Just say what you're after whenever you're ready."
                ),
            )

        # 4. Determine phase from data completeness.
        phase = self._determine_phase()

        # 5. Dispatch.
        handlers = {
            ShoppingPhase.UNDERSTANDING: self._handle_understanding,
            ShoppingPhase.COMPATIBILITY: self._handle_compatibility,
            ShoppingPhase.BUDGET: self._handle_budget,
            ShoppingPhase.PREFERENCES: self._handle_preferences,
            ShoppingPhase.CANDIDATE_DISCOVERY: self._handle_candidate_discovery,
            ShoppingPhase.ATTRIBUTE_RESOLUTION: self._handle_attribute_resolution,
            ShoppingPhase.SHORTLIST: self._handle_shortlist,
            ShoppingPhase.RECOMMENDATION: self._handle_recommendation,
            ShoppingPhase.SOURCING: self._handle_sourcing,
            ShoppingPhase.COMPLETED: self._handle_completed,
        }

        # ⚠️ Chain only when a handler *announces* it will continue.
        #
        # A handler may declare work it is about to do ("Let me research some
        # options now.") and return ``continue_chain=True``.  Nothing else in
        # the system picks that up: ``main.py`` reads ``needs_input`` only to
        # decide whether to park the badge on ASKING, so the promise was
        # delivered and the turn ended with the orchestrator still active —
        # waiting for a message the user had no reason to send.  Observed
        # live 2026-10-05: every requirement was answered, the reply said
        # research would start, and the conversation just stopped.
        #
        # The chain is opt-in rather than keyed on ``needs_input``, because
        # ``needs_input=False`` is also what a *deliverable* returns.  Chaining
        # on it alone appended "That's handled…" to a perfectly good list of
        # offers — the answer got overwritten by the next phase's greeting.
        #
        # Bounded so a phase that oscillates cannot spin: each hop must both
        # announce continuation AND move the phase.
        response: OrchestratorResponse | None = None
        for _ in range(_MAX_PHASE_CHAIN):
            handler = handlers.get(phase, self._handle_completed)
            try:
                response = handler(
                    message, llm_call, rag_search, skill_registry, now_iso
                )
            except Exception as exc:
                # A phase handler must never take the session down with it.
                logger.exception("Shopping phase handler failed: %s", exc)
                response = OrchestratorResponse(
                    message=(
                        "Something went wrong on my side handling that. I've kept "
                        "everything you'd told me — could you try that again?"
                    ),
                    needs_input=True,
                )
                break

            if not response.continue_chain:
                break

            following = self._determine_phase()
            if following == phase:
                # Nothing advanced — running the same handler again would only
                # repeat its message, and would loop if it re-announces.
                logger.debug(
                    "Shopping chain wanted to continue but %s is unchanged",
                    phase.value,
                )
                response.continue_chain = False
                break
            logger.info(
                "Shopping phase chained: %s -> %s",
                phase.value, following.value,
            )
            phase = following

        # 6. Persist before returning — every handler must be durable. The
        #    phase is recomputed because the handler mutated state.
        if self._session:
            self._session.phase = self._determine_phase().value
            self._session.updated_at = now_iso
            self._store.save_session(self._session)
        # The loop body always runs at least once, so ``response`` is set; the
        # fallback keeps the return type honest for static checkers.
        return response or OrchestratorResponse(
            message="What would you like to look at?", needs_input=True
        )

    def check_in(
        self,
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
        checkin_purpose: str = "scheduled_review",
    ) -> OrchestratorResponse | None:
        """Scheduled check-in.

        MVP does not schedule price monitoring — the scope is research and
        recommend only.  Returns ``None`` unless the user has explicitly opted
        into tracking by setting ``model_extra['track_price']``.
        """
        if self._session is None:
            self._session = self._store.get_active_session()
        if self._session is None or self._session.status != "active":
            return None
        if not self._session.model_extra.get("track_price"):
            return None
        # Future: re-verify offers for selected_id and report a drop.
        _ = (llm_call, rag_search, skill_registry, now_iso, checkin_purpose)
        return None

    # -- phase inference ---------------------------------------------------

    def _determine_phase(self) -> ShoppingPhase:
        """Infer the current phase from data completeness.

        Order matters — this is the state machine.  See
        ``docs/ORCHESTRATOR-DESIGN.md`` §6.2.
        """
        s = self._session
        if s is None:
            return ShoppingPhase.UNDERSTANDING

        # Gating flags first, mirroring trip.model_extra flags.
        if s.model_extra.get("abandoned"):
            return ShoppingPhase.COMPLETED
        if s.selected_id and s.offers:
            return ShoppingPhase.COMPLETED

        # 1. Do we know what the item is?
        if not s.item_name or not s.category:
            return ShoppingPhase.UNDERSTANDING

        # 2. Compatibility — driven purely by the category template, so an
        #    untemplated category skips this phase entirely.
        #    (Do not consult get_missing_fields here: that reads the *persisted*
        #    phase, which is stale by definition at this point and would drag
        #    the session backwards.)
        if s.get_blocking_requirements():
            return ShoppingPhase.COMPATIBILITY

        # 3. Budget.
        if s.budget_max is None:
            return ShoppingPhase.BUDGET

        # 4. Open-ended preference discovery, bounded.
        if s.discovery_rounds < MAX_DISCOVERY_ROUNDS and s.ask_more:
            return ShoppingPhase.PREFERENCES

        # 4b. The user has already committed to a product. Do not drag them back
        #     into discovery just because the candidate pool no longer meets
        #     MIN_CANDIDATES — their choice outranks our thresholds.
        if s.selected_id:
            return ShoppingPhase.SOURCING

        # 5. Do we have real, valid candidates?
        surviving = s.surviving_candidates()
        if len(surviving) < MIN_CANDIDATES:
            return ShoppingPhase.CANDIDATE_DISCOVERY

        # 6. Do the survivors still have unresolved hard attributes?
        if _unresolved_attributes(s, surviving):
            return ShoppingPhase.ATTRIBUTE_RESOLUTION

        # 7. Has the user picked from the shortlist?
        if not s.shortlist:
            return ShoppingPhase.SHORTLIST

        # 8. Have they narrowed to one?
        if not s.selected_id:
            return ShoppingPhase.RECOMMENDATION

        # 9. Do we know where to buy it?
        return ShoppingPhase.SOURCING

    # -- phase handlers ----------------------------------------------------

    def _handle_understanding(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Identify the item and seed the category template."""
        _ = (rag_search, skill_registry)
        actions: list[str] = []

        try:
            extraction = self._extractor.extract_details(
                message, self._session, llm_call
            )
        except Exception as exc:
            logger.debug("Extraction failed during understanding: %s", exc)
            extraction = {}

        if self._session is None:
            self._session = ShoppingSession(
                session_id=str(uuid.uuid4())[:12],
                # Empty until the extraction fills it in — a placeholder here
                # would block the fill-blanks-only merge from ever setting the
                # real item name.
                item_name=str(extraction.get("item_name") or ""),
                created_at=now_iso,
                updated_at=now_iso,
            )
        elif not self._session.item_name:
            # Recover a session that was created without an item name.
            name = extraction.get("item_name")
            if name:
                self._session.item_name = str(name)
        self._session = ShoppingExtractor.merge_into_session(
            self._session, extraction
        )

        # Seed the category template exactly once.
        if (
            self._session.category
            and not self._session.model_extra.get("template_seeded")
        ):
            seeded = seed_category_template(self._session)
            if seeded:
                actions.append(
                    f"Added {len(seeded)} baseline requirement(s) for "
                    f"{self._session.category}"
                )
            self._session.model_extra["template_seeded"] = True

        if self._session.item_name and self._session.category:
            # Ask about the freshly seeded template requirements.
            # _safe_followup marks what it asks about — do not mark here, or
            # the two lists disagree and the same questions repeat forever.
            pending = self._session.get_unanswered(limit=MAX_QUESTIONS_PER_TURN)
            followup = self._safe_followup(self._session, llm_call, pending)
            return OrchestratorResponse(
                message=followup,
                actions_taken=actions,
                needs_input=True,
            )

        clarification = str(extraction.get("clarification") or "").strip()
        return OrchestratorResponse(
            message=clarification or "What exactly are you looking to buy?",
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_compatibility(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Answer compatibility questions until the hard template set is done."""
        _ = (rag_search, skill_registry, now_iso)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        try:
            extraction = self._extractor.extract_details(message, session, llm_call)
            session = ShoppingExtractor.merge_into_session(session, extraction)
            self._session = session
        except Exception as exc:
            logger.debug("Extraction failed during compatibility: %s", exc)

        # Anything we asked about and did not get an answer for is declined, so
        # it stops blocking.
        self._extractor.record_answer(session, message, extraction)

        # The user may have volunteered a budget in the same breath as the
        # compatibility answers. Research the band now, because clearing the
        # last blocking requirement can advance us past BUDGET this very turn
        # and _handle_budget would never run.
        actions.extend(self._maybe_research_price_band(session, llm_call))

        blocking = session.get_blocking_requirements()
        if blocking:
            labels = ", ".join(r.label for r in blocking[:MAX_QUESTIONS_PER_TURN])
            actions.append(f"Still needed for compatibility: {labels}")

        # Reporting only.  The questions are derived AND marked inside
        # _safe_followup — marking ``blocking[:N]`` here used to mark a
        # different list than the one actually asked about (blocking is
        # HARD-only; get_unanswered also returns SOFT), which is how the same
        # pair of questions kept coming back.
        followup = self._safe_followup(session, llm_call)
        return OrchestratorResponse(
            message=followup,
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_budget(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Establish the budget and research the market price band."""
        _ = (rag_search, skill_registry, now_iso)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        try:
            extraction = self._extractor.extract_details(message, session, llm_call)
            session = ShoppingExtractor.merge_into_session(session, extraction)
            self._session = session
        except Exception as exc:
            logger.debug("Extraction failed during budget: %s", exc)

        # Research the market band once — the source of the "I see $400-$1400"
        # line. This is the first real research step of the conversation.
        actions.extend(self._maybe_research_price_band(session, llm_call))

        if session.budget_max is None:
            return OrchestratorResponse(
                message="What price range are you targeting?",
                needs_input=True,
            )

        followup = self._safe_followup(session, llm_call)
        return OrchestratorResponse(
            message=followup,
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_preferences(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Open-ended attribute discovery.  The LLM may add new requirements."""
        _ = (rag_search, skill_registry, now_iso)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        # 1. Record whatever the user volunteered this turn.
        extraction: dict[str, Any] = {}
        try:
            extraction = self._extractor.extract_details(message, session, llm_call)
            session = ShoppingExtractor.merge_into_session(session, extraction)
            self._session = session
        except Exception as exc:
            logger.debug("Extraction failed during preferences: %s", exc)
        self._extractor.record_answer(session, message, extraction)

        # 2. Ask whether any further attributes matter for this category.
        discovery: dict[str, Any] = {}
        try:
            discovery = self._extractor.discover_attributes(session, llm_call)
            for raw in ShoppingExtractor.new_requirements_from(discovery):
                added = session.add_requirement(
                    key=raw["key"],
                    label=raw["label"],
                    criticality=raw["criticality"],
                    discovered_by="llm",
                )
                if added is not None:
                    actions.append(f"Noted a new consideration: {added.label}")
            session.ask_more = bool(discovery.get("ask_more", False))
        except Exception as exc:
            logger.debug("Attribute discovery failed: %s", exc)

        # 3. "Enough" short-circuits the loop.
        if _looks_like_enough(message):
            session.ask_more = False

        if not session.ask_more:
            return OrchestratorResponse(
                message=(
                    "Got it — that's everything I need. Let me research "
                    "some options now."
                ),
                actions_taken=actions,
                needs_input=False,
                # The message promises research; honour it in this same turn
                # rather than waiting for a message the user has no reason to
                # send.  Without this the conversation stalled right here.
                continue_chain=True,
            )

        # 4. Otherwise ask about at most MAX_QUESTIONS_PER_TURN new attributes.
        pending = session.get_unanswered(limit=MAX_QUESTIONS_PER_TURN)
        if not pending:
            session.ask_more = False
            return OrchestratorResponse(
                message="I think I have what I need — researching now.",
                actions_taken=actions,
                needs_input=False,
                # Same promise, same turn.
                continue_chain=True,
            )

        question = self._safe_next_question(session, pending, llm_call)
        for req in pending:
            req.question_asked = True  # never ask the same thing twice
        session.discovery_rounds += 1
        return OrchestratorResponse(
            message=question,
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_candidate_discovery(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Find real products and fill the candidate set."""
        _ = (rag_search, skill_registry)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        # 1. Let the LLM author search queries from what we now know.
        queries: list[str] = []
        try:
            queries = self._author_search_queries(session, llm_call)
            for q in queries:
                session.search_history.append(q)
        except Exception as exc:
            logger.debug("Query authoring failed: %s", exc)
        if not queries:
            queries = [session.item_name]

        # 2. Resolve queries to candidate URLs.
        urls: list[str] = []
        try:
            urls = self._get_discovery().find_urls(
                queries=queries,
                profiles=profiles_for(session.category, self._country),
                max_results=MAX_FETCH_PER_TURN * 2,
            )
            actions.append(f"Found {len(urls)} product pages to check")
        except Exception as exc:
            logger.warning("Candidate discovery failed: %s", exc)

        # 3. Fetch and extract.
        candidates: list[ProductCandidate] = []
        pages = []
        if urls:
            try:
                fetcher = self._get_fetcher()
                for url in urls[:MAX_FETCH_PER_TURN]:
                    try:
                        page = fetcher.fetch(url)
                        if page is not None and page.text:
                            pages.append(page)
                    except Exception as exc:
                        logger.debug("Fetch failed for %s: %s", url, exc)
                actions.append(f"Checked {len(pages)} page(s)")
            except Exception as exc:
                logger.debug("Fetcher unavailable: %s", exc)

        if pages:
            try:
                candidates = self._get_products().extract_candidates(
                    pages, session, llm_call
                )
                actions.append(
                    f"Extracted {len(candidates)} product(s) from "
                    f"{len(pages)} page(s)"
                )
            except Exception as exc:
                logger.debug("Product extraction failed: %s", exc)

        # 4. Persist, replacing rather than appending (dedupe by URL).
        if candidates:
            merged: dict[str, ProductCandidate] = {}
            for existing_candidate in session.candidates:
                merged[existing_candidate.url] = existing_candidate
            for new_candidate in candidates:
                merged.setdefault(new_candidate.url, new_candidate)
            session.candidates = list(merged.values())
            try:
                self._store.replace_candidates(
                    session.session_id, session.candidates, session=session
                )
            except Exception as exc:
                logger.debug("Persisting candidates failed: %s", exc)

        surviving = session.surviving_candidates()

        if len(surviving) < MIN_CANDIDATES:
            # Too few — we do not yet understand what matters.  Go back and
            # discover more attributes rather than showing a thin shortlist.
            session.discovery_rounds += 1
            session.ask_more = True

            if not candidates and not urls:
                # Nothing reachable at all: fall back to the research-failure
                # copy, which carries its own question.
                message_out = self._safe_llm_or(
                    handle_research_failure(session),
                    "I couldn't reach any retailer pages that time. Want to try "
                    "again, or would you rather tell me a bit more about what "
                    "you need so I can aim the search better?",
                    llm_call,
                )
            else:
                # We reached pages but too few survived filtering.  ⚠️ The old
                # copy said "Let me ask a couple more questions to widen the
                # search." and then asked nothing — ``needs_input=True`` with
                # a message that ended in a promise.  The user replied to a
                # question that was never posed (observed live 2026-10-05).
                # State the shortfall and then ACTUALLY ask.
                n = len(surviving)
                message_out = self._safe_followup(
                    session, llm_call,
                    intro=(
                        f"I only found {n} option(s) matching everything so "
                        f"far — let's narrow it down so I can find more."
                    ),
                )
            return OrchestratorResponse(
                message=message_out,
                actions_taken=actions,
                needs_input=True,
            )

        # 5. Enrich the survivors with review sentiment.
        self._enrich(pages, surviving[:MAX_FETCH_PER_TURN], session, llm_call)

        # 6. Cap the shortlist and persist it so "1 and 3" resolves.
        shortlist = surviving[:DEFAULT_SHORTLIST_SIZE]
        session.shortlist = [c.candidate_id for c in shortlist]

        return OrchestratorResponse(
            message=self._safe_followup(session, llm_call),
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_attribute_resolution(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Fill gaps the discovered candidates revealed."""
        _ = (rag_search, skill_registry, now_iso)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        extraction: dict[str, Any] = {}
        try:
            extraction = self._extractor.extract_details(message, session, llm_call)
            session = ShoppingExtractor.merge_into_session(session, extraction)
            self._session = session
        except Exception as exc:
            logger.debug("Extraction failed during attribute resolution: %s", exc)
        self._extractor.record_answer(session, message, extraction)

        surviving = session.surviving_candidates()
        if len(surviving) < MIN_CANDIDATES:
            # Filtering removed too many; back off and widen the search.
            session.discovery_rounds += 1
            session.ask_more = True
            return OrchestratorResponse(
                message=(
                    f"That rules out most of what I found — only "
                    f"{len(surviving)} option(s) still fit. Let me widen the "
                    f"search a little."
                ),
                actions_taken=actions,
                needs_input=True,
            )

        if not session.shortlist:
            session.shortlist = [
                c.candidate_id for c in surviving[:DEFAULT_SHORTLIST_SIZE]
            ]

        return OrchestratorResponse(
            message=self._safe_followup(session, llm_call),
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_shortlist(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Present the numbered shortlist, or take a pick if one was given."""
        _ = (rag_search, skill_registry, now_iso)
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        surviving = session.surviving_candidates()
        if not session.shortlist and surviving:
            session.shortlist = [
                c.candidate_id for c in surviving[:DEFAULT_SHORTLIST_SIZE]
            ]

        # The user may already have picked in this message.
        picks = _parse_picks(message, session)
        if picks:
            chosen = [c for c in picks if c is not None]
            if chosen:
                session.shortlist = [c.candidate_id for c in chosen]
                if len(chosen) == 1:
                    session.selected_id = chosen[0].candidate_id
                return OrchestratorResponse(
                    message=self._safe_recommend(session, chosen, llm_call),
                    actions_taken=[
                        f"Selected {len(chosen)} option(s): "
                        + ", ".join(c.title for c in chosen)
                    ],
                    needs_input=True,
                )

        shortlist = [
            c for c in (session.find_candidate(cid) for cid in session.shortlist)
            if c is not None
        ]
        if not shortlist:
            return self._handle_candidate_discovery(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        text = self._safe_llm_or(
            "", "", llm_call, prompt=build_shortlist(session, shortlist)
        )
        if not text.strip():
            text = _render_shortlist_fallback(session, shortlist)
        return OrchestratorResponse(message=text, needs_input=True)

    def _handle_recommendation(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Advise between the chosen candidates."""
        _ = (rag_search, skill_registry, now_iso)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        picks = _parse_picks(message, session)
        chosen = [c for c in picks if c is not None] if picks else [
            session.find_candidate(cid) for cid in session.shortlist
        ]
        chosen = [c for c in chosen if c is not None]

        if not chosen:
            return self._handle_shortlist(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        # A single pick is a decision, not a comparison.
        if len(chosen) == 1:
            session.selected_id = chosen[0].candidate_id
            actions.append(f"Selected {chosen[0].title}")
            return OrchestratorResponse(
                message=self._safe_llm_or(
                    confirm_selection(session, chosen[0]), "", llm_call
                )
                or f"Great choice — {chosen[0].title}.",
                actions_taken=actions,
                needs_input=True,
            )

        names = ", ".join(c.title for c in chosen)
        actions.append(f"Comparing {len(chosen)} options: {names}")

        # Record the comparison before recommending, so SOURCING can follow.
        session.shortlist = [c.candidate_id for c in chosen]
        return OrchestratorResponse(
            message=self._safe_recommend(session, chosen, llm_call),
            actions_taken=actions,
            needs_input=True,
        )

    def _handle_sourcing(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Find where to buy the selected candidate."""
        _ = (rag_search, skill_registry)
        actions: list[str] = []
        session = self._require_session()
        if session is None:
            return self._handle_understanding(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        candidate = session.find_candidate(session.selected_id or "")
        if candidate is None:
            return self._handle_completed(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        offers = self._store.list_offers_for_candidate(candidate.candidate_id)
        if not offers:
            try:
                offers = self._research_retailers(session, candidate, llm_call)
            except Exception as exc:
                logger.debug("Retailer lookup failed: %s", exc)
                offers = []

        for offer in offers:
            try:
                self._store.upsert_offer(offer)
            except Exception as exc:
                logger.debug("Persisting offer failed: %s", exc)
        session.offers = self._store.list_offers_for_candidate(
            candidate.candidate_id
        )

        if not session.offers:
            return OrchestratorResponse(
                message=(
                    f"I couldn't find a reliable purchase link for "
                    f"{candidate.title}. Here's the source page instead: "
                    f"{candidate.url}"
                ),
                actions_taken=actions,
                needs_input=False,
            )

        actions.append(f"Found {len(session.offers)} place(s) to buy it")
        return OrchestratorResponse(
            message=_render_offers(session, candidate, session.offers),
            actions_taken=actions,
            needs_input=False,
        )

    def _handle_completed(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Terminal phase — graceful stub, never raise."""
        _ = (message, llm_call, rag_search, skill_registry, now_iso)
        if self._session and self._session.selected_id:
            return OrchestratorResponse(
                message=(
                    "That's handled — happy to dig into any of these further, "
                    "or start a fresh search whenever you're ready."
                ),
                needs_input=False,
            )
        return OrchestratorResponse(
            message="What would you like to look at?", needs_input=True
        )

    # -- research helpers --------------------------------------------------

    def _maybe_research_price_band(
        self,
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> list[str]:
        """Research the market price band once, if it has not been done.

        Returns the action descriptions to surface to the user.  Safe to call
        from any phase: the budget is often stated in the same message as the
        last compatibility answer, so BUDGET is never guaranteed to run.
        """
        if session.price_band_researched or not session.item_name:
            return []
        try:
            band = self._research_price_band(session, llm_call)
            if not band:
                return []
            low = _as_float(band.get("low"))
            high = _as_float(band.get("high"))
            if low is None or high is None:
                return []
            session.price_band_low = min(low, high)
            session.price_band_high = max(low, high)
            session.price_band_researched = True
            self._store.log_research(
                session.session_id,
                "band",
                query=session.item_name,
                result=f"{session.price_band_low}-{session.price_band_high}",
            )
            return ["Researched typical market price range"]
        except Exception as exc:
            logger.debug("Price band research failed: %s", exc)
            return []

    def _research_price_band(
        self,
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> dict[str, Any]:
        """Ask the LLM for the realistic market price range."""
        response = llm_call(
            research_price_band(session),
            system=(
                "Estimate the realistic current market price range. "
                "Respond with JSON only."
            ),
        )
        return ShoppingExtractor._parse_json(response)

    def _author_search_queries(
        self,
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> list[str]:
        """Ask the LLM for 3-5 web search queries."""
        from src.plugins.orchestrators.shopping.prompts import author_search_queries

        response = llm_call(
            author_search_queries(session),
            system="Write web search queries. Respond with JSON only.",
        )
        data = ShoppingExtractor._parse_json(response)
        raw = data.get("queries")
        if not isinstance(raw, list):
            return []
        queries = [str(q).strip() for q in raw if str(q).strip()]
        return queries[:5]

    def _research_retailers(
        self,
        session: ShoppingSession,
        candidate: ProductCandidate,
        llm_call: Callable[..., str],
    ) -> list[PriceOffer]:
        """Ask the LLM where to buy *candidate*, then validate the result."""
        from src.plugins.orchestrators.shopping.product_extractor import offer_id_for

        # The country-aware menu.  Without it the offer list was whatever the
        # model recalled — Best Buy is in the table and was never named.
        # ``getattr`` because tests build this object with ``__new__`` and so
        # skip ``__init__``; an absent country falls back to the US list.
        menu = profiles_for(session.category, getattr(self, "_country", ""))
        response = llm_call(
            find_retailers(session, candidate, profiles=menu),
            system=(
                "Find purchase options for this product. Respond with JSON only."
            ),
        )
        data = ShoppingExtractor._parse_json(response)
        # The recommendation was requested in the prompt and then thrown away
        # (grep showed no reader).  It is the one thing an LLM can add that
        # the table cannot derive from rows: which option is worth picking and
        # why.  Stash it on the session so it survives — offers are often read
        # back from the store on a later turn, where _research_retailers does
        # not run at all.
        note = str(data.get("recommendation") or "").strip()
        if note:
            session.model_extra["sourcing_note"] = note[:400]
        raw_offers = data.get("offers")
        if not isinstance(raw_offers, list):
            return []

        offers: list[PriceOffer] = []
        # ⚠️ Prices come ONLY from pages we actually fetched.
        #
        # Sourcing never fetches offer pages — it asks the LLM and stores the
        # answer — so a per-retailer price in the reply has no source at all.
        # Live on 2026-10-05 the model returned 549.99 for Newegg, B&H and
        # Micro Center, identical, matching no page we had ever read.
        #
        # The earlier gate (keep the price if *the candidate* was verified)
        # was still a leak: it let 549.99 through for a product we knew was
        # 399.99, and priced a retailer whose page we never opened.  Matching
        # the offer's own URL against a candidate whose price was verified
        # during discovery is the only defensible source — and it fails closed,
        # because a URL the model altered simply won't match.
        verified_by_url = {
            c.url.strip(): c.price
            for c in session.candidates
            if c.url and c.price_verified and c.price is not None
        }
        # ⚠️ Links are admitted only from pages we actually retrieved.
        #
        # Same rule as the price gate, and the same evidence: the candidate
        # URLs fetched during discovery.  The prompt asks the model to use
        # only those, but a prompt rule is not a guarantee — without this a
        # URL the model invented would render as a live link to a wrong
        # product or a moved page.
        #
        # The failure mode matters more than the inconvenience: a link is an
        # assertion that *this* page is *this* product at *this* store.  A
        # reader who clicks and finds otherwise has no reason to trust the
        # price either, which is the whole point of showing one.  No link is
        # a strictly better failure than a false one.
        retrieved_urls = {
            c.url.strip() for c in session.candidates if c.url and c.url.strip()
        }
        for raw in raw_offers:
            if not isinstance(raw, dict):
                continue
            retailer = str(raw.get("retailer", "") or "").strip()
            if not retailer:
                continue
            # A null URL is a legitimate answer: the model is told to name a
            # retailer it could not reach rather than invent a link.  Only the
            # retailer name is required.  See ``find_retailers``.
            url = str(raw.get("url", "") or "").strip()
            if url and url not in retrieved_urls:
                logger.debug(
                    "Dropping unverified offer link for %s: %s", retailer, url
                )
                url = ""
            in_stock = raw.get("in_stock")
            price = verified_by_url.get(url)
            offers.append(
                PriceOffer(
                    offer_id=offer_id_for(candidate.candidate_id, retailer, url),
                    candidate_id=candidate.candidate_id,
                    retailer=retailer,
                    url=url,
                    price=price,
                    currency=str(raw.get("currency", "") or session.currency),
                    in_stock=None if in_stock is None else bool(in_stock),
                    is_store_only=bool(raw.get("is_store_only", False)),
                    store_name=str(raw.get("store_name", "") or ""),
                    checked_at=_now_iso(),
                )
            )
        return offers

    def _enrich(
        self,
        pages: list[Any],
        candidates: list[ProductCandidate],
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> None:
        """Pull review sentiment into pros/cons, best-effort."""
        if not pages or not candidates:
            return
        by_url = {p.url: p for p in pages}
        for candidate in candidates:
            page = by_url.get(candidate.url)
            if page is None:
                continue
            try:
                self._get_products().enrich_candidate(
                    page, candidate, session, llm_call
                )
            except Exception as exc:
                logger.debug("Enrichment failed for %s: %s", candidate.url, exc)

    # -- LLM wrappers (never raise) ---------------------------------------

    def _safe_followup(
        self,
        session: ShoppingSession,
        llm_call: Callable[..., str],
        pending: list[Requirement] | None = None,
        intro: str = "",
    ) -> str:
        """Generate the next conversational follow-up.

        ⚠️ **This is the only place that marks a requirement as asked.**  It
        marks exactly what it asks about — the same list, derived once.

        Why that matters: callers used to mark one list and then call this,
        which recomputed its *own* list from ``get_unanswered()``.  Because
        marking had already happened, the recomputed list was different, so
        the two disagreed.  Live on 2026-10-05 the understanding phase marked
        ``price`` and ``product_type`` as asked while the message actually
        asked about ``psu_wattage`` and ``form_factor`` — which is why the DB
        showed ``question_asked: true`` on requirements never mentioned and
        ``false`` on the two that were, and the coordinator re-asked the same
        pair every single turn.

        Accepting ``pending`` lets a caller that already computed the list
        reuse it instead of deriving a second one.  ``intro`` prepends a line
        of context (e.g. how few candidates were found) ahead of the question.
        """
        from src.plugins.orchestrators.shopping.prompts import generate_followup

        if pending is None:
            pending = session.get_unanswered(limit=MAX_QUESTIONS_PER_TURN)

        # Mark BEFORE generating: what we are about to say is what we ask.
        for req in pending:
            req.question_asked = True

        try:
            text = self._extractor.generate_followup(
                session, pending, llm_call, intro=intro
            )
        except Exception as exc:
            logger.debug("Follow-up generation failed: %s", exc)
            text = ""
        if text and text.strip():
            return text.strip()
        return _render_default_question(session, pending)

    def _safe_next_question(
        self,
        session: ShoppingSession,
        pending: list[Requirement],
        llm_call: Callable[..., str],
    ) -> str:
        try:
            text = self._extractor.next_question(session, pending, llm_call)
        except Exception as exc:
            logger.debug("Question generation failed: %s", exc)
            text = ""
        if text and text.strip():
            return text.strip()
        labels = " and ".join(r.label.lower() for r in pending)
        return f"A couple of quick questions first: {labels}?"

    def _safe_recommend(
        self,
        session: ShoppingSession,
        chosen: list[ProductCandidate],
        llm_call: Callable[..., str],
    ) -> str:
        try:
            text = llm_call(
                recommend_single(session, chosen),
                system="Recommend one option and explain why, briefly.",
            )
        except Exception as exc:
            logger.debug("Recommendation failed: %s", exc)
            text = ""
        if text and text.strip():
            return text.strip()
        return (
            f"Between those, I'd go with **{chosen[0].title}** — "
            f"{chosen[0].price:g} {chosen[0].currency}. "
            f"Want me to find where to buy it?"
            if chosen[0].price_verified and chosen[0].price is not None
            else f"Between those, I'd go with **{chosen[0].title}**. "
                 f"Want me to find where to buy it?"
        )

    def _safe_llm_or(
        self,
        prompt: str,
        fallback: str,
        llm_call: Callable[..., str],
        *,
        system: str = "",
    ) -> str:
        """Run *prompt*, returning *fallback* on any failure or empty result."""
        if not prompt:
            return fallback
        try:
            text = llm_call(prompt, system=system) if system else llm_call(prompt)
        except Exception as exc:
            logger.debug("LLM call failed: %s", exc)
            return fallback
        return text.strip() if text and text.strip() else fallback

    # -- lazy collaborators ------------------------------------------------

    def _get_discovery(self) -> Any:
        if self._discovery is None:
            from src.plugins.orchestrators.shopping.discovery import (
                CandidateDiscovery,
            )

            self._discovery = CandidateDiscovery()
        return self._discovery

    def _get_fetcher(self) -> Any:
        """Lazily build the page fetcher.

        Browser escalation is opt-in via config/orchestrator_plugins.json (or
        the ``CORA_SHOPPING_ENABLE_BROWSER`` env var); the httpx fast path is
        what runs by default.
        """
        if self._fetcher is None:
            from src.plugins.orchestrators.shopping.fetch import PageFetcher

            self._fetcher = PageFetcher(
                allow_browser=self._browser_enabled,
                timeout=self._fetch_timeout,
                browser_idle_timeout=self._browser_idle_timeout,
            )
        return self._fetcher

    def _get_products(self) -> Any:
        if self._products is None:
            from src.plugins.orchestrators.shopping.product_extractor import (
                ProductExtractor,
            )

            self._products = ProductExtractor()
        return self._products

    def _require_session(self) -> ShoppingSession | None:
        if self._session is None:
            self._session = self._store.get_active_session()
        return self._session

    # -- test seam ---------------------------------------------------------

    def set_discovery(self, discovery: Any) -> None:
        """Inject a candidate-discovery double (used by the test suite)."""
        self._discovery = discovery

    def set_fetcher(self, fetcher: Any) -> None:
        """Inject a page-fetcher double (used by the test suite)."""
        self._fetcher = fetcher


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _as_float(value: Any) -> float | None:
    """Coerce a value to float, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def _unresolved_attributes(
    session: ShoppingSession,
    candidates: list[ProductCandidate],
) -> bool:
    """Do the survivors still lack a stated value for a CONFIRMED hard req?"""
    for req in session.get_hard_requirements():
        if req.status is not RequirementStatus.CONFIRMED:
            continue
        if not any(c.attributes.get(req.key) is not None for c in candidates):
            return True
    return False


def _looks_like_enough(message: str) -> bool:
    """Did the user say 'that's enough'?"""
    low = (message or "").strip().lower()
    return bool(
        re.search(
            r"\b(enough|that'?s all|thats all|no more|that will do|"
            r"that'?s everything|stop asking)\b",
            low,
        )
    )


def _parse_picks(
    message: str,
    session: ShoppingSession,
) -> list[ProductCandidate | None]:
    """Resolve "1 and 3" / "the first one" into candidates.

    Returns an empty list when *message* contains no pick at all, so callers
    can distinguish "picked nothing" from "picked the wrong thing".
    """
    if not session.shortlist:
        return []

    low = (message or "").strip().lower()

    if re.search(r"\bboth\b", low) and len(session.shortlist) >= 2:
        return [
            session.find_candidate(cid) for cid in session.shortlist[:2]
        ]

    if re.search(r"\b(all|everything)\b", low) and len(session.shortlist) > 1:
        return [session.find_candidate(cid) for cid in session.shortlist]

    positions: list[int] = []

    # Ordinal words: "the first one", "the second and third"
    for word, index in _ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            positions.append(index)

    # Numerals: "1 and 3", "#2", "1, 3 and 4"
    for match in re.finditer(r"#?(\d+)", low):
        positions.append(int(match.group(1)))

    if not positions:
        return []

    # Dedupe while preserving order.
    seen: set[int] = set()
    ordered: list[int] = []
    for position in positions:
        if position not in seen:
            seen.add(position)
            ordered.append(position)

    return [session.get_candidate_by_position(p) for p in ordered]


def _render_shortlist_fallback(
    session: ShoppingSession,
    candidates: list[ProductCandidate],
) -> str:
    """Deterministic numbered table, used when the LLM cannot produce one."""
    parts = [f"Here's what fits what you've told me:\n"]
    parts.append("| # | Product | Key specs | Price | Rating |")
    parts.append("|---|---------|-----------|-------|--------|")
    for index, candidate in enumerate(candidates, 1):
        price = (
            f"{candidate.price:g} {candidate.currency}"
            if candidate.price_verified and candidate.price is not None
            else "not verified"
        )
        rating = (
            f"{candidate.rating:g}"
            if candidate.rating is not None
            else "—"
        )
        specs = ", ".join(
            f"{k}: {v}" for k, v in list(candidate.attributes.items())[:3]
        ) or "not listed"
        name = f"[{candidate.title}]({candidate.url})"
        parts.append(f"| {index} | {name} | {specs} | {price} | {rating} |")
    parts.append(
        "\nWhich ones interest you? You can say \"1 and 3\" or name them."
    )
    _ = session
    return "\n".join(parts)


def _render_default_question(
    session: ShoppingSession,
    pending: list[Requirement],
) -> str:
    """Fallback question when the LLM cannot generate one."""
    if not pending:
        return "I think I have what I need — researching now."
    labels = " and ".join(r.label.lower() for r in pending)
    if session.price_band_low is not None and session.price_band_high is not None:
        return (
            f"Most {session.item_name}s I'm finding sit around "
            f"${session.price_band_low:g}-${session.price_band_high:g}. "
            f"A couple of quick questions first: {labels}?"
        )
    return f"A couple of quick questions first: {labels}?"


def _render_offers(
    session: ShoppingSession,
    candidate: ProductCandidate,
    offers: list[PriceOffer],
) -> str:
    """Code-generated retailer table, cheapest first, in-store flagged.

    ⚠️ The table is a pure function of the stored offers — deliberately.
    This mirrors ``plan_render``, whose docstring says it plainly: "A table
    that is built by asking an LLM to describe the plan is how the numbers
    stop matching the route."  Every figure and link below is read off the
    row, so the table cannot drift from the data.

    The LLM contributes exactly one thing, and only one: a short read of what
    the table *means* (``session.model_extra['sourcing_note']``).  That note
    is requested in the prompt and rendered above the table — previously it
    was requested and discarded.

    Rows split into two sections: **Retrieved** (we opened the page — full
    detail and a link) and **Also stocks this** (we know the category but
    never opened their page — name only).  Nothing is invented: an
    unverified price reads "price not verified", and a page we never read
    contributes neither a price nor a stock claim.
    """
    ordered = sorted(
        offers,
        key=lambda o: (o.price is None, o.price if o.price is not None else 0.0),
    )
    parts: list[str] = []
    note = str((session.model_extra or {}).get("sourcing_note") or "").strip()
    if note:
        # Single-sentence guard: this is a caption, not a second answer.
        parts.append(note.split("\n")[0].strip())
        parts.append("")
    parts.append(f"Best options for the {candidate.title}:")
    # Two sections, split on whether we hold a page for the retailer.
    #
    # A link is an assertion that *this* page is *this* product at *this*
    # store, so it appears only for pages discovery actually opened.  The
    # rest keep their name — knowing who carries the category is useful even
    # when I could not open their site — but claim neither price nor stock,
    # because we never read either off them.
    linked = [o for o in ordered if o.url]
    unlinked = [o for o in ordered if not o.url]

    parts.append("")
    parts.append("Retrieved:")
    for offer in linked:
        price_str = f"${offer.price:,.0f}" if offer.price is not None \
            else "price not verified"
        parts.append(
            f"\n• 📍 **{offer.retailer}** — {price_str}"
            f" ({_stock_words(offer)}) — [link]({offer.url})"
        )
    if not linked:
        parts.append("\n- none — I couldn't open a page listing this product")

    if unlinked:
        parts.append("")
        parts.append("Also stocks this:")
        for offer in unlinked:
            parts.append(f"\n• {offer.retailer}")

    if linked:
        parts.append(
            "\nPrices are point-in-time from the pages I could reach — worth "
            "confirming at checkout."
        )
    if unlinked:
        parts.append(
            "\nSeveral retailers block my automated visits as a non-human, "
            "so I could not open their pages myself — worth checking in "
            "your browser."
        )
    return "\n".join(parts)


def _stock_words(offer: PriceOffer) -> str:
    """``in store``/``online`` plus a stock verb, as it renders in a row.

    Split out so the linked section can reuse it without duplicating the
    ternaries; the unlinked section deliberately does *not* call it, because
    we never read stock off a page we did not open.
    """
    where = offer.store_name or ("in store" if offer.is_store_only else "online")
    if offer.in_stock is True:
        return f"{where} in stock"
    if offer.in_stock is False:
        return f"{where} out of stock"
    return where


__all__ = ["ShoppingCoordinator", "ShoppingCheckIn", "Criticality"]