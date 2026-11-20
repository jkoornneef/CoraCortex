"""
Action classifier — determines intent and routes to relevant skills.

This module replaces the intent-classification role of :class:`QueryAnalyzer`
with a two-phase approach:

1. **Classification** — A lightweight LLM call determines whether the user
   wants information, an action, or both, and identifies which skills are
   relevant.
2. **Skill routing** — The :class:`ActionPlan` drives the pipeline: context
   providers are queried for evidence, skill schemas are passed to the
   synthesis LLM for tool-calling, and RAG/web search runs as before.

The classifier uses the **analysis** model route (fast/cheap) to keep
latency low.  Full tool schemas are only loaded for skills identified in
this first pass.

The call goes through :func:`src.llm.llm_call.llm_call` like every other
LLLM call, so it inherits capability checking, the resource lock, and time
awareness.  It requests **no tools** — deliberately.  This is structured
extraction ("respond with JSON only") on the component that sees raw user
input first, which is the one most exposed to prompt injection from
ingested documents; the route's ``tools.allowed`` is empty for the same
reason.  Being explicit here means that if a future edit re-enables tools
on the analysis route, this call still cannot pick them up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from src.core.contracts import ActionPlan, IntentType, SkillCapability
from src.llm.modality import ExecutionPlan, InputModality, InteractionMode, ModelRoute, ProcessingTier
from src.llm.model_router import ModelRouter

logger = logging.getLogger(__name__)


class ActionClassifier:
    """Classify user intent and identify relevant skills.

    Parameters
    ----------
    model_router:
        The application model router.  Uses the **analysis** route for
        classification (fast/cheap model).
    """

    def __init__(self, model_router: ModelRouter, orchestrator_registry=None) -> None:
        self.model_router = model_router
        self._orchestrator_registry = orchestrator_registry

    def classify(
        self,
        query: str,
        capabilities: list[SkillCapability],
        *,
        allow_orchestrator_activation: bool = True,
    ) -> ActionPlan:
        """Classify the user query and return an :class:`ActionPlan`.

        Parameters
        ----------
        query:
            The user's raw message.
        capabilities:
            Capabilities from all registered skills.  Only names and
            descriptions are sent to the LLM — not full tool schemas.

        Returns
        -------
        An :class:`ActionPlan` with intent, search type, relevant skills,
        and context sources.
        """
        mode, modality = self._classify_mode(query)
        route = self.model_router.get_analysis_route()

        # Build the skill catalogue for the LLM
        skill_catalogue = self._format_capabilities(capabilities)

        # Build orchestrator catalogue if registry is available
        orch_section = ""
        if allow_orchestrator_activation and self._orchestrator_registry:
            orch_list = self._orchestrator_registry.list_all()
            if orch_list:
                orch_descriptions = "\n".join(
                    f"- {o.name}: {o.description}" for o in orch_list
                )
                orch_section = f"""
Available orchestrators (use for multi-step workflows):
{orch_descriptions}

If the user's request matches an orchestrator's domain, include it as:
  "activate_orchestrator": "<orchestrator_name>"
Put an orchestrator's name ONLY in that field, never in relevant_skills or
context_sources — those are for skills, and a name placed there is discarded.

HOW TO DECIDE: read each orchestrator's description above and ask "is the
user asking for that?" — do NOT match on keywords. Any product, brand, or
item belongs to the shopping workflow just as much as the ones you can name;
decide from the DESCRIPTION, not from a list of things you remember.
Never substitute an available orchestrator for a missing one: travel, road-trip,
vacation, or other general planning is NOT shopping unless the user explicitly
asks to buy, compare, choose, or find a product. If no listed orchestrator
clearly owns the request, set "activate_orchestrator" to null. When uncertain,
leave it null and let the normal answer path say what it can and cannot do.
Deciding from the description is what generalises to products never seen
before.

Activate only when the user wants to START or CONTINUE something. Asking
ABOUT something that already happened or was already recorded is a search,
not a workflow:
- "I need to buy a graphics card", "what laptop should I get" -> activate
  the shopping workflow (the user wants help deciding)
- "what did I buy at Costco?", "how much was the drill?" -> do NOT activate;
  that is a document_search about a past purchase
- "plan a trip to Aruba", "we're going on a cruise" -> activate the trip
  workflow
- "when did we visit Aruba?", "what should I pack for Aruba?" -> do NOT
  activate; these are questions answered from the knowledge base
- "When did we visit Aruba in 1999?", "What did we do in St Kitts?" ->
    document_search; these ask about past events
- "I'd like to visit Aruba" -> activate the trip workflow
- "What can we do in St Kitts?" -> general web_search unless a relevant
    active trip already owns this turn; do not start a new planner from this
    ambiguous question alone

Do NOT activate for a simple lookup ("what time is the sunset", "what's 2+2").

When an orchestrator applies, set search_type="none" and relevant_skills=[]
unless the query ALSO asks for something else. The orchestrator runs its own
research; pre-searching documents only injects unrelated context.
"""

        prompt = f"""
You are an intent classifier for a personal AI assistant with a knowledge base of personal documents.

CRITICAL RULE: Questions about past visits and personal trip history use document_search. A destination mention alone does not mean the user wants to start planning. Activate vacation_planner only for clear planning intent or when continuing a relevant active trip.

Available skills:
{skill_catalogue}
{orch_section}
Current date: {_today_iso()}

Classify this user query:

"{query}"

Determine:
1. Is this a greeting (casual hello or social check-in), a question (needs information), an action (wants to create/modify/delete something), a statement (sharing a personal fact/preference), or both? Greetings use intent="greeting", search_type="none", and no skills.
2. Does the user want to START or CONTINUE a multi-step workflow for one of the orchestrators listed above? Answer this FIRST — if yes, set activate_orchestrator and skip the rest.
3. Which skills, if any, are relevant?
4. Should the assistant search personal documents, the web, both, or neither?
5. Which skills can provide context (read-only info) for this query?
6. Could a web search enhance or extend the answer? (suggest_web_search)

Respond with JSON only:
{{
    "intent": "question | action | both | statement",
    "search_type": "document_search | web_search | hybrid | none",
    "relevant_skills": ["skill_name", ...],
    "context_sources": ["skill_name", ...],
    "action_params": {{"skill_name": {{"param": "value", ...}}}} or null,
    "activate_orchestrator": "<orchestrator_name>" or null,
    "utility": {{"tool": "get_current_time | convert_units | convert_currency", "args": {{...}}}} or null,
    "suggest_web_search": true | false,
    "reasoning": "brief explanation",
    "keywords_to_search": ["keyword1", ...]
}}

UTILITY LOOKUPS — the clock, unit and currency tools answer these directly.
Set "utility" ONLY when the user asks for the time or date RIGHT NOW, or
asks to convert a stated amount. Then use search_type="none", intent="question",
relevant_skills=[] and activate_orchestrator=null. Otherwise utility is null.
- "What time is it?" -> {{"tool": "get_current_time", "args": {{}}}}
- "What time is it in England?" -> {{"tool": "get_current_time", "args": {{"timezone": "Europe/London"}}}}
  (timezone is an IANA name you choose for the place the user named)
- "What is 2 lb in kg?" -> {{"tool": "convert_units", "args": {{"value": 2, "from_unit": "lb", "to_unit": "kg"}}}}
- "What is $5USD in CAD?" -> {{"tool": "convert_currency", "args": {{"amount": 5, "from_currency": "USD", "to_currency": "CAD"}}}}
  (omit from_currency when the user does not name one)
- "What time is my flight?" -> utility null (that is a document_search)
- "What time is the sunset?" -> utility null (that is a web_search)

⚠️ ``activate_orchestrator`` is a real field in this response — include it.
Set it to the orchestrator name when the query starts or continues one of the
workflows listed above, and to ``null`` otherwise. Omitting the field is not
the same as answering ``null``: a missing field means the orchestrator never
starts.

action_params: For Tier 1 skills (todo_ops), include extracted parameters.
For Tier 2 skills (calendar_ops), set action_params to null.

SEARCH TYPE RULES — RAG-first approach:
1. DEFAULT to document_search for ALL questions. The knowledge base contains personal documents, notes, travel plans, recipes, meeting notes, and more.
2. ONLY use web_search for questions about REAL-TIME or FACTUAL public data that cannot be in personal documents:
   - Current weather, stock prices, live scores, breaking news
   - General encyclopedia facts NOT related to the user's personal life
3. NEVER use web_search for the user's personal history or details about their own trips. General public information about a destination can use web_search when no relevant active trip is being continued.
4. suggest_web_search: true when web results could SUPPLEMENT personal info (e.g., weather for a trip you already have plans for).

PERSONAL QUESTIONS (document_search):
- Questions about the user's past visits, travel experiences, or recorded trip details
- "What are the key attractions in Aruba?" → web_search unless related to an active personal trip
- "What should I pack for Aruba?" → document_search (personal trip info)
- "When did we visit Aruba?" → document_search
- "What did we do in Aruba?" → document_search
- "What can we do in St Kitts?" → web_search unless a relevant active trip is being continued
- "What did I buy at Costco?" → document_search
- "What's in my notes about the kitchen renovation?" → document_search
- "Summarize our meeting with Bob" → document_search
- "What flights did I book?" → document_search
- "What restaurants did I like in Paris?" → document_search

PUBLIC/REAL-TIME QUESTIONS (web_search ONLY):
- "What's the weather?" → web_search
- "What time is the sunset today?" → web_search
- "Latest news about AI?" → web_search
- "What's the exchange rate for USD to EUR?" → web_search

HYBRID (personal + public — use sparingly):
- "What's the weather forecast for my Aruba trip?" → hybrid (personal dates + public weather)
- "Is my flight on time?" → hybrid (personal booking + airline status)

PERSONAL STATEMENTS (ALWAYS statement / search_type=none — NO search):
When the user shares a personal fact, preference, opinion, or says "remember that..." — use intent=statement, search_type=none.
Do NOT search documents or the web for these. Just acknowledge.
- "I like blue" → statement
- "My favorite color is blue" → statement
- "Remember that my cat's name is Whiskers" → statement
- "I hate spicy food" → statement
- "I prefer window seats on planes" → statement
- "My birthday is March 15" → statement
- "I don't drink coffee" → statement
- "Remember I'm allergic to peanuts" → statement
- "I love hiking in the mountains" → statement
- "My home address is 123 Main St" → statement

GREETING / SOCIAL CHECK-IN (ALWAYS greeting / search_type=none — NO search,
NO memory write, and NO orchestrator):
- "Hi" / "Hey there" / "Hello" → greeting
- "How are you today?" → greeting
- A greeting with no concrete request is still a greeting; do not infer a
    shopping, travel, calendar, or todo workflow from it.

CRITICAL: If the query starts with a question word (what, how, when, where, who, why, which, whose) or contains a question mark (?), it is a QUESTION — NEVER classify it as a statement, even if it mentions personal topics. The explicit social check-ins listed above are the exception: "How are you?" is a greeting, not a knowledge question.
- "What color do I like?" → question / document_search (NOT statement)
- "What's my cat's name?" → question / document_search (NOT statement)
- "When is my birthday?" → question / document_search (NOT statement)
- "Do I like spicy food?" → question / document_search (NOT statement)
- "Where do I live?" → question / document_search (NOT statement)

SKILL RULES — only include skills when the user wants to DO something:
- For pure QUESTIONS (asking for information), relevant_skills MUST be empty [].
- flight_planner: ONLY when user wants to SEARCH/BOOK flights, not when asking about destinations.
- road_trip_planner: ONLY when user wants to PLAN a drive, not when asking about road conditions.
- calendar_ops: ONLY when user wants to CREATE/UPDATE/DELETE/List calendar events.
- todo_ops: ONLY when user wants to CREATE/UPDATE/DELETE/List todo items.
- "What are the attractions in Aruba?" → relevant_skills=[] (pure question, no action needed)
- "Book me a flight to Aruba" → relevant_skills=["flight_planner"] (user wants to take action)
- "Create a meeting for tomorrow" → relevant_skills=["calendar_ops"] (user wants to create)

TIER 1 SKILLS — extract structured params directly (code executes them):
- todo_ops is Tier 1: when relevant, also extract action_params with the skill's parameters.
  Example: "Add a todo: Buy groceries with high priority" →
    relevant_skills=["todo_ops"],
    action_params={{"action": "create", "title": "Buy groceries", "priority": "high"}}
- calendar_ops is Tier 2: do NOT extract action_params, just list the skill name.
  The skill will extract its own params internally.
"""
        response = self._call_llm(prompt, mode=mode, modality=modality, route=route)

        response_text = response.strip() if isinstance(response, str) else response
        if (
            isinstance(response_text, str)
            and response_text.startswith("```")
            and response_text.endswith("```")
        ):
            response_text = response_text[3:-3].strip()
            if response_text[:4].lower() == "json" and response_text[4:5].isspace():
                response_text = response_text[4:].strip()

        parsed_result = True
        try:
            result = json.loads(response_text)
        except (TypeError, ValueError, json.JSONDecodeError):
            logger.warning("ActionClassifier JSON parse failed, defaulting to question/document_search")
            parsed_result = False
            result = {
                "intent": "question",
                "search_type": "document_search",
                "relevant_skills": [],
                "context_sources": [],
                "reasoning": "default fallback",
                "keywords_to_search": [query],
                "activate_orchestrator": None,
            }

        # Handle non-dict JSON (e.g. LLM returns a bare string)
        if not isinstance(result, dict):
            logger.warning("ActionClassifier got non-dict JSON: %s", type(result).__name__)
            parsed_result = False
            result = {
                "intent": "question",
                "search_type": "document_search",
                "relevant_skills": [],
                "context_sources": [],
                "reasoning": "default fallback",
                "keywords_to_search": [query],
                "activate_orchestrator": None,
            }

        # Normalise intent
        intent_str = result.get("intent", "question").lower().strip()
        try:
            intent = IntentType(intent_str)
        except ValueError:
            intent = IntentType.QUESTION

        # Keep the common social openers out of the statement and workflow
        # paths even when the analysis model chooses a nearby label.
        if parsed_result and self._looks_like_greeting(query):
            intent = IntentType.GREETING
            result["search_type"] = "none"
            result["relevant_skills"] = []
            result["context_sources"] = []
            result["activate_orchestrator"] = None

        # Personal statements should never search — just acknowledge
        if intent == IntentType.STATEMENT:
            search_type = "none"

        if intent == IntentType.GREETING:
            search_type = "none"

        # Normalise search_type
        search_type = result.get("search_type", "document_search")
        if search_type not in {"document_search", "web_search", "hybrid", "none"}:
            search_type = "document_search"

        # Normalise skill lists — deduplicate, strip unknowns
        known_names = {c.skill_name for c in capabilities}
        raw_skills = list(result.get("relevant_skills", []))
        raw_context = list(result.get("context_sources", []))

        # Recover an orchestrator the model named in the wrong field.
        #
        # ⚠️ Observed live 2026-10-05: asked for a refrigerator, mistral
        # answered ``"relevant_skills": ["shopping_coordinator"]`` with
        # ``"activate_orchestrator": null`` — while its own reasoning said
        # verbatim "falls under the shopping_coordinator orchestrator".  It had
        # the answer; it put it in the skills list because orchestrators and
        # skills are described in adjacent blocks under similar headings.
        #
        # Those names are then dropped by the filter below (``known_names``
        # holds *skills*), so a correct classification vanished with no trace.
        #
        # This is a boundary fix, not a routing heuristic: it recovers only
        # names that are REGISTERED orchestrators, adds no vocabulary, and
        # generalises to any orchestrator.  A name that is neither a known
        # skill nor a known orchestrator is still discarded.
        orch_names: set[str] = set()
        if self._orchestrator_registry is not None:
            orch_names = {o.name for o in self._orchestrator_registry.list_all()}

        misplaced_orch: str | None = None
        if orch_names:
            for candidate in raw_skills + raw_context:
                if candidate in orch_names and misplaced_orch is None:
                    misplaced_orch = candidate

        relevant = tuple(s for s in raw_skills if s in known_names)
        context = tuple(s for s in raw_context if s in known_names)
        keywords = tuple(result.get("keywords_to_search", ()))
        reasoning = result.get("reasoning", "")

        # Validate activate_orchestrator.  An explicitly hallucinated name is not
        # a cue to auto-route to any matching orchestrator; it must be treated as
        # a rejected suggestion and left unset.
        explicit_orch_present = "activate_orchestrator" in result
        explicit_orch = result.get("activate_orchestrator")
        invalid_orchestrator = False
        if explicit_orch and self._orchestrator_registry:
            if not self._orchestrator_registry.has(explicit_orch):
                logger.debug(
                    "Classifier suggested unknown orchestrator: %s", explicit_orch
                )
                invalid_orchestrator = True
                activate_orch = None
            else:
                activate_orch = explicit_orch
        else:
            activate_orch = explicit_orch if explicit_orch is not None else None

        suggested_expert = None
        if not allow_orchestrator_activation:
            suggested_expert = activate_orch

        # Ask the orchestrator itself whether the message clearly falls in its
        # domain.  This keeps orchestration generic and plugin-owned: adding a
        # new orchestrator requires only its own marker list, not another
        # hard-coded branch in this classifier.  A bad explicit suggestion does
        # not unlock the generic auto-match fallback.
        if not allow_orchestrator_activation:
            activate_orch = None
        else:
            activate_orch = self._resolve_orchestrator_activation(
                query,
                activate_orch,
                allow_auto_match=(
                    not invalid_orchestrator
                    and not (explicit_orch_present and explicit_orch is None)
                ),
            )

        # Prefer an orchestrator named in the skills list ONLY when the
        # dedicated field is empty.  An explicit ``activate_orchestrator``
        # is the model's considered answer and must not be overridden — this
        # is a fallback for the field mix-up, not a second opinion.
        if allow_orchestrator_activation and activate_orch is None and misplaced_orch is not None:
            candidate = misplaced_orch
            if self._orchestrator_registry is not None:
                plugin = self._orchestrator_registry.get(candidate)
                if plugin is None or plugin.matches_query(query):
                    activate_orch = candidate
                    logger.info(
                        "Recovered orchestrator %r from relevant_skills/context_sources "
                        "(classifier put it in the wrong field); reasoning: %s",
                        candidate, (reasoning or "")[:160],
                    )
            else:
                activate_orch = candidate

        utility = None
        if parsed_result and intent != IntentType.GREETING:
            from src.query.utility_lookup import sanitize

            utility = sanitize(result.get("utility"))
        if utility is not None:
            search_type = "none"
            relevant = ()
            context = ()
            activate_orch = None

        plan = ActionPlan(
            intent=intent,
            search_type=search_type,
            relevant_skills=relevant,
            context_sources=context,
            suggest_web_search=bool(result.get("suggest_web_search", False)),
            reasoning=reasoning,
            keywords_to_search=keywords,
            activate_orchestrator=activate_orch,
            suggest_expert=suggested_expert,
            action_params=result.get("action_params"),
            utility=utility,
        )
        logger.debug("ActionPlan: %s", plan)
        return plan

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _format_capabilities(capabilities: list[SkillCapability]) -> str:
        """Format skill capabilities into a readable catalogue for the LLM."""
        if not capabilities:
            return "(no skills registered)"
        lines: list[str] = []
        for cap in capabilities:
            flags: list[str] = []
            if cap.provides_context:
                flags.append("context")
            if cap.has_side_effects:
                flags.append("action")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            desc = cap.context_description or "(no description)"
            lines.append(f"- {cap.skill_name}{flag_str}: {desc}")
        return "\n".join(lines)

    @staticmethod
    def _looks_like_greeting(query: str) -> bool:
        """Recognise short social openers without guessing at a workflow."""
        text = " ".join(query.lower().strip().split()).strip("!?.,")
        return text in {
            "hi", "hello", "hey", "hey there", "hello there",
            "how are you", "how are you today",
        }

    def _resolve_orchestrator_activation(
        self,
        query: str,
        activate_orch: str | None,
        *,
        allow_auto_match: bool = True,
    ) -> str | None:
        """Ask registered orchestrators whether the query clearly matches them.

        This is the generic plugin interface: a plugin owns its own domain
        markers, and the classifier remains a coordinator rather than a second
        hard-coded routing table.  A bad explicit name does not unlock the
        generic auto-match fallback; it stays rejected.
        """
        if self._orchestrator_registry is None:
            return activate_orch

        registry = self._orchestrator_registry

        def _matches(plugin: object) -> bool:
            matcher = getattr(plugin, "matches_query", None)
            if callable(matcher):
                return bool(matcher(query))
            return False

        if activate_orch is not None:
            plugin = registry.get(activate_orch) if hasattr(registry, "get") else None
            if plugin is None and hasattr(registry, "_orchestrators"):
                plugin = registry._orchestrators.get(activate_orch)
            if plugin is None:
                return None
            if _matches(plugin):
                return activate_orch
            logger.info(
                "Declined orchestrator %r for query %r; markers did not match.",
                activate_orch,
                query[:120],
            )
            return None

        if not allow_auto_match:
            return None

        matches = []
        for plugin in registry.list_all():
            if _matches(plugin):
                matches.append(plugin.name)

        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            logger.info(
                "Multiple orchestrators matched query %r: %s; leaving activation unset.",
                query[:120],
                matches,
            )
        return None

    @staticmethod
    def _classify_mode(query: str) -> tuple[InteractionMode, InputModality]:
        """Fast keyword heuristic for interaction mode and input modality."""
        text = query.lower()
        if any(w in text for w in ("video", "footage", "clip")):
            return InteractionMode.VIDEO, InputModality.VIDEO
        if any(w in text for w in ("audio", "voice", "speech", "transcribe")):
            return InteractionMode.SPEECH, InputModality.AUDIO
        if any(w in text for w in ("image", "photo", "picture", "visual")):
            return InteractionMode.VISION, InputModality.IMAGE
        if any(w in text for w in ("process", "ingest", "index", "document")):
            return InteractionMode.PROCESS, InputModality.DOCUMENT
        if text.strip():
            return InteractionMode.CHAT, InputModality.TEXT
        return InteractionMode.UNKNOWN, InputModality.UNKNOWN

    def _call_llm(
        self,
        prompt: str,
        *,
        mode: InteractionMode,
        modality: InputModality,
        route: ModelRoute,
    ) -> str:
        """Run the classification prompt through the shared LLM path.

        Uses :func:`llm_call` so this call gets the same capability
        checks, resource lock, and time header as every other call — none
        of which it got when it called ``RoutedModel.generate()``
        directly.  ``requested_tools=[]`` keeps the toolset off: this is a
        JSON-extraction task, and it is the first code to touch raw user
        input.

        ``mode``/``modality`` only decide the ``vision`` requirement —
        ``llm_call`` re-resolves the route from ``model_category``, so
        ``route`` and the tier are carried here for logging rather than
        passed through.
        """
        from src.llm.llm_call import llm_call
        from src.llm.modality import LLMPermissionRequest

        request = LLMPermissionRequest(
            model_category="analysis",
            # Explicitly tool-free. ``llm_call`` treats [] and None the
            # same (falsy), so no schemas reach the model.
            requested_tools=[],
            vision=(modality == InputModality.IMAGE),
        )
        logger.debug(
            "Classifying via %s/%s (mode=%s modality=%s)",
            route.provider, route.model, mode.value, modality.value,
        )
        response, _history = llm_call(
            request,
            prompt=prompt,
            model_router=self.model_router,
            capability_resolver=getattr(
                self.model_router, "_capability_resolver", None
            ),
        )
        return response


def _today_iso() -> str:
    """Return today's date as an ISO date string for the LLM prompt."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")
