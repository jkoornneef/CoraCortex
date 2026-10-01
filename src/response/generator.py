# src/response/generator.py

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Callable, List, Optional

from src.llm.model_router import ModelRouter
from src.config import TaskCategory
from src.rag.search import RAGSearch
from src.llm.modality import ExecutionPlan, ProcessingTier
from src.core.contracts import SkillSchema

logger = logging.getLogger(__name__)

_SAFE_WIKI_PAGE_TYPE = "reference"
_MAX_WIKI_TITLE_LENGTH = 200
_MAX_WIKI_CONTENT_LENGTH = 20_000

# Answer-shaping rules that apply to EVERY synthesis answer, whether or not a
# skill was routed.  Defined once and appended to both prompt paths so the
# routed and un-routed variants cannot drift — a skill prompt that REPLACES
# these loses the grounding and citation conventions the RAG path depends on.
_SYNTHESIS_GROUNDING = (
    "You are answering a question from the user's personal documents. "
    "Ground your answer in the provided context and keep your usual "
    "citation and tone conventions."
)


@dataclass(frozen=True)
class WikiWriteProposal:
    """Validated, source-backed proposal awaiting an explicit wiki write."""

    page_type: str
    slug: str
    title: str
    content: str
    sources: tuple[str, ...]
    confidence: float
    tags: tuple[str, ...] = ()

class ResponseGenerator:
    """
    Use LLM to reason over search results.
    AI extracts what it needs from the documents.
    """
    
    def __init__(self, model_router: ModelRouter, rag_search: RAGSearch):
        self.model_router = model_router
        self.rag_search = rag_search
    
    def generate(self, query: str, search_results: list,
                 search_type: str, history: list[dict[str, str]] | None = None,
                 execution_plan: ExecutionPlan | None = None,
                 web_results: Optional[List] = None,
                 suggest_web_search: bool = False,
                 memory_context: str | None = None) -> str:
        """
        Route query based on search_type.
        Use STANDARD or SIMPLE model to reason over results.
        """
        
        if search_type == "web_search":
            return self._handle_web_search(query, web_results, history, execution_plan, memory_context)
        
        elif search_type == "document_search":
            answer = self._handle_document_search(query, search_results, history, execution_plan, memory_context)
            # RAG-first: offer web search when personal results are light
            if suggest_web_search and len(search_results) < 2:
                answer += "\n\n*I can also search the web for more information if you'd like.*"
            return answer
        
        elif search_type == "hybrid":
            return self._handle_hybrid_search(query, search_results, web_results=web_results, history=history, execution_plan=execution_plan, memory_context=memory_context)

        elif search_type == "none":
            return self._handle_statement(query, history, execution_plan, memory_context)

        # Fallback — unknown search type
        return self._handle_document_search(query, search_results, history, execution_plan, memory_context)

    @staticmethod
    def _format_memory(memory_context: str | None) -> str:
        return memory_context.strip() if memory_context and memory_context.strip() else "(none)"

    def _handle_statement(self, query: str,
                           history: list[dict[str, str]] | None = None,
                           execution_plan: ExecutionPlan | None = None,
                           memory_context: str | None = None) -> str:
        """Handle personal statements — acknowledge and remember.

        Used when the user shares a preference or personal fact
        (e.g. "I like blue", "My cat is named Whiskers").
        The LLM should acknowledge naturally, then the caller
        persists the fact to the wiki.
        """
        llm = self._synthesis_model(execution_plan)
        conversation = self._format_history(history)
        memory = self._format_memory(memory_context)

        prompt = f"""
        Known memory:
        {memory}

        The user just told you a personal fact or preference.
        Acknowledge it warmly and naturally in ONE short sentence.
        Do NOT search for anything. Do NOT say you will remember it.
        Do NOT mention documents or knowledge base.

        Recent conversation:
        {conversation}

        User said: "{query}"

        Response:
        """
        return llm.generate(prompt)

    def _handle_document_search(self, query: str, search_results: list,
                                history: list[dict[str, str]] | None = None,
                                execution_plan: ExecutionPlan | None = None,
                                memory_context: str | None = None) -> str:
        """
        Given search results from personal docs + skill results,
        use LLM to extract the answer.
        """
        
        llm = self._synthesis_model(execution_plan)
        
        # Separate skill action results from document evidence
        skill_results = [r for r in search_results if r.get("source_path") == "skill"]
        doc_results = [r for r in search_results if r.get("source_path") != "skill"]
        
        skill_block = ""
        if skill_results:
            skill_lines = []
            for r in skill_results:
                content = r.get("content", "")
                # Try to parse JSON for cleaner display
                try:
                    import json
                    data = json.loads(content)
                    if data.get("success"):
                        summary = ", ".join(f"{k}=\"{v}\"" for k, v in data.items() if k not in ("success", "event_id", "todo_id") and v)
                        skill_lines.append(f"- {r['source_title']}: {summary}")
                    else:
                        skill_lines.append(f"- {r['source_title']}: {data.get('error', 'unknown error')}")
                except (json.JSONDecodeError, TypeError):
                    skill_lines.append(f"- {r['source_title']}: {content[:200]}")
            skill_block = (
                "\nThe following actions were JUST EXECUTED by the system. "
                "Confirm them to the user with the details below:\n"
                + "\n".join(skill_lines) + "\n"
            )
        
        context = self._format_context(doc_results) if doc_results else ""
        conversation = self._format_history(history)
        memory = self._format_memory(memory_context)
        
        if skill_block and not context:
            # Pure action — no documents to cite
            prompt = f"""
            User Query: "{query}"

            Known memory:
            {memory}

            Recent conversation:
            {conversation}
            {skill_block}
            Confirm the action to the user. Be concise. Mention what was done.
            """
        elif skill_block and context:
            # Action + document context
            prompt = f"""
            User Query: "{query}"

            Known memory:
            {memory}

            Recent conversation:
            {conversation}
            {skill_block}
            Additional context from personal documents:
            {context}
            Confirm the action and incorporate any relevant document context.
            Cite supporting evidence inline using its exact marker, such as [7:2].
            """
        else:
            # Pure document query — no actions
            prompt = f"""
            User Query: "{query}"

            Known memory:
            {memory}

            Recent conversation:
            {conversation}
            
            I searched your personal documents and found these relevant sections:
            
            {context}
            
            Based on the documents above, answer the user's question directly.
            If the answer isn't in the documents, say "I couldn't find this information in your documents."
            If multiple documents are relevant, synthesize the information.
            Cite supporting evidence inline using its exact marker, such as [7:2].
            
            Answer:
            """
        
        response = self._generate_with_calculate(
            query, prompt, execution_plan=execution_plan
        )
        return self._ensure_citations(response, search_results)
    
    def _handle_hybrid_search(self, query: str, 
                              doc_results: list, 
                              web_results: Optional[List] = None,
                              history: list[dict[str, str]] | None = None,
                              execution_plan: ExecutionPlan | None = None,
                              memory_context: str | None = None) -> str:
        """Handle queries needing both personal + web data"""
        
        llm = self._synthesis_model(execution_plan)
        
        doc_context = self._format_context(doc_results)
        web_context = self._format_web_context(web_results) if web_results else "(no web results)"
        conversation = self._format_history(history)
        memory = self._format_memory(memory_context)
        
        prompt = f"""
        User Query: "{query}"

        Known memory:
        {memory}

        Recent conversation:
        {conversation}
        
        From your personal documents, I found:
        {doc_context}
        
        From web search:
        {web_context}
        
        Please synthesize both sources to answer the question.
        Cite supporting personal evidence inline using its exact marker.
        When referencing web results, mention the source.
        If the answer requires any arithmetic, use the calculate tool.
        """
        
        response = self._generate_with_calculate(
            query, prompt, execution_plan=execution_plan
        )
        return self._ensure_citations(response, doc_results)

    def _synthesis_model(self, execution_plan: ExecutionPlan | None):
        if execution_plan is not None and hasattr(self.model_router, "get_model_for_plan"):
            synthesis_plan = ExecutionPlan(
                interaction_mode=execution_plan.interaction_mode,
                input_modality=execution_plan.input_modality,
                processing_tier=ProcessingTier.STANDARD,
                model_route=self.model_router.get_synthesis_route(),
                search_type=execution_plan.search_type,
            )
            return self.model_router.get_model_for_plan(synthesis_plan)
        return self.model_router.get_model(TaskCategory.SUMMARIZATION)

    # ── Calculation support ────────────────────────────────────────────
    #
    # LLMs are unreliable at multi-step arithmetic (scaling a recipe,
    # totalling a trip).  The `calculate` tool lets the model offload that.
    # It is offered on the answer-synthesis paths only — never on the
    # classifier, the image/vision path, or anywhere a tool call would cost
    # more than it saves.

    def _synthesis_route(self):
        """Return the ModelRoute used for answer synthesis.

        This is the route whose ``tools.allowed`` list decides what tools
        reach the synthesis model.
        """
        try:
            return self.model_router.get_synthesis_route()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[generator] No synthesis route: %s", exc)
            return None

    def _route_tools(self, route):
        """Resolve the allow-listed tools for a route.

        Driven by the route's ``tools.allowed`` allow-list rather than a
        hardcoded name, so which tools reach the synthesis model is decided
        in ``app.yaml``:

            models:
              synthesis:
                tools:
                  enabled: true
                  allowed: ["calculate"]

        An empty/missing allow-list means the model is opted out entirely.

        The model must ALSO actually support tool calling.  A YAML
        ``tools.enabled: true`` cannot grant a capability the model does not
        have -- Ollama rejects such requests with a 400, and the answer would
        silently degrade to tool-less generation.  So the resolver's probed
        capability is required as well; when no resolver is wired (tests,
        scripts) we optimistically assume support and let the caller's
        fallback handle a rejection.
        """
        if route is None:
            return [], {}
        allowed = route.effective_tools()
        if not allowed:
            return [], {}

        caps_tools = True
        resolver = getattr(self.model_router, "_capability_resolver", None)
        if resolver is not None:
            try:
                caps = resolver.get("synthesis")
            except Exception as exc:  # noqa: BLE001
                logger.warning("[generator] Capability lookup failed (%s); "
                               "assuming tool support.", exc)
                caps = None
            if caps is not None and not caps.tools:
                logger.info(
                    "[generator] Synthesis model %s does not support tool "
                    "calling; skipping allow-listed tools %s.",
                    route.model, list(allowed),
                )
                return [], {}

        try:
            from src.llm.agent_tools import resolve_agent_tools
            return resolve_agent_tools(
                list(allowed),
                caps_tools=caps_tools,
                caps_disallowed=route.tools_disallowed,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[generator] Could not resolve route tools: %s", exc)
            return [], {}

    def _generate_with_calculate(
        self,
        query: str,
        prompt: str,
        *,
        execution_plan: ExecutionPlan | None = None,
    ) -> str:
        """Generate an answer with the route's allowed tools available.

        The tool set comes from the synthesis route's ``tools.allowed``
        allow-list.  Falls back to a plain one-shot generation when the
        route allows no tools, they cannot be resolved, or the model does
        not support tool calling — so behaviour is never worse than before
        this existed.
        """
        route = self._synthesis_route()
        schemas, handlers = self._route_tools(route)
        if not schemas or not handlers:
            return self._synthesis_model(execution_plan).generate(prompt)

        llm = self.model_router._model(route)

        # Some models emit tool calls as plain text (a JSON envelope) rather
        # than through the native tools channel.  Without this flag the call
        # is never parsed, the model just prints the JSON as prose, and the
        # arithmetic it was told to delegate silently happens in-head.
        execution_fallback = False
        resolver = getattr(self.model_router, "_capability_resolver", None)
        if resolver is not None:
            try:
                _routing, execution_fallback = resolver.get_routing_flags("synthesis")
            except Exception as exc:  # noqa: BLE001
                logger.warning("[generator] Routing-flag lookup failed (%s); "
                               "assuming native tool calls.", exc)
                execution_fallback = False

        # ── Skill routing (phase 1) ────────────────────────────────────
        # A SKILL.md document is how both the built-in tool-backed skills and
        # user-authored procedural skills reach the model.  Selection is
        # delegated to resolve_skill_for_prompt — the same function llm_call
        # uses — so this path and llm_call cannot drift on which skill applies
        # or how its per-skill memory is injected.  On a routing miss (no
        # load_skill in the route, no library, or the probe did not select
        # one) it returns (None, None) and we fall through to the generic
        # tool-discipline prompt below.
        from src.llm.agent_tools import get_skill_library
        from src.llm.llm_call import resolve_skill_for_prompt

        skill_name, skill_prompt = resolve_skill_for_prompt(
            llm, prompt,
            library=get_skill_library(),
            schemas=schemas,
            handlers=handlers,
            text_fallback=execution_fallback,
            route_name="synthesis",
        )

        if skill_prompt:
            # The loaded skill's execution prompt (instructions + any local
            # memory + tool discipline) is APPENDED to the shared grounding
            # rules, not substituted for them: the skill supplies how to do
            # the task, the grounding supplies how the answer is framed.
            # Replacing wholesale would silently drop citation and
            # document-grounding on every routed answer.
            system = f"{skill_prompt}\n\n{_SYNTHESIS_GROUNDING}"
            # A skill must not re-load itself mid-execution.
            schemas = [
                s for s in schemas
                if s.get("function", {}).get("name") != "load_skill"
            ]
            handlers = {
                k: v for k, v in handlers.items() if k != "load_skill"
            }
            logger.debug("[generator] Routed to skill %r", skill_name)
        else:
            # Generic tool-discipline prompt.  Advertise only the *computation*
            # tools here — load_skill is never the answer to an arithmetic
            # question, and naming it here would tell the model to call it for
            # sums.
            compute_names = ", ".join(
                f"`{s['function']['name']}`" for s in schemas
                if s["function"]["name"] != "load_skill"
            )
            system = (
                "You are answering a question from the user's personal "
                "documents.\n\n"
                "Tool rules:\n"
                f"- If answering requires any arithmetic (scaling quantities, "
                f"totalling costs, converting units), you MUST call the "
                f"available tool: {compute_names}.\n"
                "- Never compute a result in your head.\n"
                "- Do not state a numeric result until the tool has returned it.\n"
                "- If a tool call fails, say so rather than guessing.\n"
                f"- {_SYNTHESIS_GROUNDING}"
            )

        try:
            response, _ = llm.generate_with_tools(
                prompt,
                system=system,
                tools=schemas,
                handlers=handlers,
                temperature=0.2,
                text_tool_calls=execution_fallback,
            )
            return response
        except Exception as exc:  # noqa: BLE001
            # A model without tool support, a provider that rejects the tools
            # parameter, or a failed skill-routing probe must not break the
            # answer.
            logger.warning(
                "[generator] Tool-enabled generation failed (%s); "
                "falling back to plain generation.", exc,
            )
            return self._synthesis_model(execution_plan).generate(prompt)
    
    def _handle_web_search(self, query: str,
                           web_results: Optional[List] = None,
                           history: list[dict[str, str]] | None = None,
                           execution_plan: ExecutionPlan | None = None,
                           memory_context: str | None = None) -> str:
        """Handle queries that need web search results."""
        
        if not web_results:
            return "I couldn't find any web results for your query. Web search may be disabled or the search engine returned no results."
        
        llm = self._synthesis_model(execution_plan)
        web_context = self._format_web_context(web_results)
        conversation = self._format_history(history)
        memory = self._format_memory(memory_context)
        
        prompt = f"""
        User Query: "{query}"

        Known memory:
        {memory}

        Recent conversation:
        {conversation}
        
        Web search results:
        {web_context}
        
        Based on the web search results above, answer the user's question directly.
        Cite the sources when providing information.
        If the results don't contain a clear answer, say so.
        If the answer requires any arithmetic, use the calculate tool.
        
        Answer:
        """
        
        return self._generate_with_calculate(
            query, prompt, execution_plan=execution_plan
        )
    
    def _format_context(self, search_results: list) -> str:
        """Format search results for LLM prompt"""
        formatted = ""
        for i, result in enumerate(search_results, 1):
            evidence_id = result.get("evidence_id") or f"result-{i}"
            source = result.get("source_path") or result.get("file_name") or "unknown"
            formatted += f"\n--- Evidence [{evidence_id}] ({source}) ---\n"
            formatted += result["content"][:1000] + "\n"
        return formatted

    def _format_web_context(self, web_results: list) -> str:
        """Format web search results for LLM prompt."""
        if not web_results:
            return "(no web results)"
        
        formatted = ""
        for i, result in enumerate(web_results, 1):
            # Handle both SearchResult objects and dicts
            if hasattr(result, 'to_dict'):
                result = result.to_dict()
            title = result.get("title", "Untitled")
            url = result.get("url", "")
            snippet = result.get("snippet", "")
            engine = result.get("engine", "web")
            formatted += f"\n--- Web Result [{i}] ({engine}) ---\n"
            formatted += f"Title: {title}\n"
            formatted += f"URL: {url}\n"
            formatted += f"Snippet: {snippet[:500]}\n"
        return formatted

    @staticmethod
    def _format_history(history: list[dict[str, str]] | None) -> str:
        if not history:
            return "(none)"
        return "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')[:500]}"
            for item in history[-6:]
        )

    @staticmethod
    def _ensure_citations(response: str, search_results: list) -> str:
        """Add a transparent citation footer when a provider omits citation markers."""
        evidence_ids = [
            result.get("evidence_id")
            for result in search_results
            if result.get("evidence_id")
        ]
        if not evidence_ids or all(f"[{evidence_id}]" in response for evidence_id in evidence_ids):
            return response
        citations = " ".join(f"[{evidence_id}]" for evidence_id in evidence_ids)
        return f"{response.rstrip()}\n\nSources: {citations}"

    def propose_wiki_write(
        self,
        query: str,
        answer: str,
        evidence: list[dict],
    ) -> WikiWriteProposal:
        """Ask the model for a structured wiki proposal and validate its provenance."""
        import re as _re
        llm = self.model_router.get_model(TaskCategory.SUMMARIZATION)

        # Strip the "Sources:" footer added by _ensure_citations — it
        # confuses the wiki proposal LLM if left in the answer text.
        clean_answer = _re.sub(r"\n\nSources:\s*\[.*?\]$", "", answer).strip()

        allowed_sources = {
            self._normalize_source_id(item.get("evidence_id"))
            for item in evidence
            if item.get("evidence_id")
        }
        prompt = f"""
        Propose a durable wiki conclusion from this answer and its evidence.

        Query: {query}
        Answer: {clean_answer}

        Available evidence IDs (use ONLY these exact IDs in "sources"):
        {json.dumps(sorted(allowed_sources))}

        Return JSON ONLY (no markdown, no code fences) with these fields:
        - page_type: short category slug (e.g. "travel", "music", "photo")
        - slug: URL-safe title slug
        - title: human-readable title
        - content: the durable conclusion in markdown
        - sources: list of evidence IDs — MUST be exact matches from the list above
        - confidence: float 0.0–1.0
        - tags: list of keyword strings

        RULES:
        - sources MUST be a list of strings from the available evidence IDs above
        - Do NOT invent evidence IDs not in the list
        - Do NOT include the "Sources:" footer text in your response
        - Return ONLY the JSON object, nothing else
        """
        raw = llm.generate(prompt)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = _re.sub(r"^```\w*\n?", "", raw)
            raw = _re.sub(r"\n?```\s*$", "", raw)
            raw = raw.strip()
        logger.info("Wiki proposal raw LLM response: %s", raw[:500])
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON object from surrounding text
            match = _re.search(r"\{[^{}]*\}", raw, _re.DOTALL)
            if match:
                try:
                    payload = json.loads(match.group())
                except json.JSONDecodeError:
                    raise ValueError("LLM returned invalid wiki proposal JSON")
            else:
                raise ValueError("LLM returned invalid wiki proposal JSON")

        sources = self._normalize_sources(payload.get("sources", []))
        confidence = payload.get("confidence")
        tags = self._normalize_tags(payload.get("tags", []))
        title = payload.get("title")
        content = payload.get("content")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Wiki proposal is missing required text fields")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Wiki proposal is missing required text fields")
        if len(title) > _MAX_WIKI_TITLE_LENGTH:
            raise ValueError("Wiki proposal title exceeds maximum length")
        if len(content) > _MAX_WIKI_CONTENT_LENGTH:
            raise ValueError("Wiki proposal content exceeds maximum length")
        if not sources or any(source not in allowed_sources for source in sources):
            raise ValueError("Wiki proposal must cite known evidence IDs")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Wiki proposal confidence must be between 0 and 1")

        page_type = self._usable_slug(payload.get("page_type")) or _SAFE_WIKI_PAGE_TYPE
        slug = self._usable_slug(payload.get("slug")) or self._sanitize_slug(title)

        return WikiWriteProposal(
            page_type=page_type,
            slug=slug,
            title=title,
            content=content,
            sources=sources,
            confidence=float(confidence),
            tags=tags,
        )

    @staticmethod
    def _normalize_source_id(value: Any) -> str:
        return str(value).strip().strip("[]").strip()

    @classmethod
    def _normalize_sources(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValueError("Wiki proposal sources must be a list")
        normalized = []
        for item in value:
            source = cls._normalize_source_id(item)
            if source and source not in normalized:
                normalized.append(source)
        return tuple(normalized)

    @classmethod
    def _normalize_tags(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValueError("Wiki proposal tags must be a list")
        normalized = []
        for item in value:
            tag = str(item).strip().strip("[]").strip().lower()
            if tag and tag not in normalized:
                normalized.append(tag)
        return tuple(normalized)

    @classmethod
    def _usable_slug(cls, value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", value.strip()):
            return None
        slug = cls._sanitize_slug(value)
        return None if slug == "untitled" else slug

    @staticmethod
    def _sanitize_slug(val: str) -> str:
        """Convert LLM output to a valid wiki slug (lowercase, hyphens)."""
        val = val.strip().lower()
        val = re.sub(r"[^a-z0-9\s-]", "", val)   # remove special chars
        val = re.sub(r"[\s_]+", "-", val)          # spaces/underscores → hyphens
        val = re.sub(r"-{2,}", "-", val)           # collapse multiple hyphens
        return val.strip("-") or "untitled"

    @staticmethod
    def persist_wiki_proposal(wiki_store, proposal: WikiWriteProposal):
        """Persist a previously validated proposal through the wiki store."""
        return wiki_store.write_page(
            page_type=proposal.page_type,
            slug=proposal.slug,
            title=proposal.title,
            content=proposal.content,
            sources=list(proposal.sources),
            tags=list(proposal.tags),
            metadata={"confidence": proposal.confidence},
        )

    # ------------------------------------------------------------------
    # Tool-aware synthesis (Phase B)
    # ------------------------------------------------------------------

    def generate_with_tools(
        self,
        query: str,
        search_results: list,
        *,
        skill_schemas: list[SkillSchema],
        handlers: dict[str, Callable[[dict], Any]],
        history: list[dict[str, str]] | None = None,
        execution_plan: ExecutionPlan | None = None,
        memory_context: str | None = None,
    ) -> str:
        """Synthesize a response that can invoke skill tools.

        This method collects evidence from search results, builds a
        system prompt listing available tools, and delegates to the
        synthesis model via :meth:`RoutedModel.generate_with_tools`.

        The LLM may issue one or more tool calls during generation.
        Each call is executed via *handlers* and the results are fed
        back into the conversation until the LLM produces a final text
        answer.

        Parameters
        ----------
        query:
            The user's original question.
        search_results:
            Evidence dicts from RAG, wiki, context providers, etc.
        skill_schemas:
            Tool schemas for skills the LLM is allowed to invoke.
        handlers:
            ``{skill_name: handler}`` mapping for executing tool calls.
        history:
            Recent conversation turns.
        execution_plan:
            The plan from the action classifier (used for model routing).

        Returns
        -------
        The final answer text from the LLM.
        """
        # Tool-aware synthesis uses the dedicated tools route
        # (typically the analysis model which has tools enabled).
        tools_route = self.model_router.get_tools_route()
        llm = self.model_router._model(tools_route)
        context = self._format_context(search_results)
        conversation = self._format_history(history)
        memory = self._format_memory(memory_context)
        tool_list = "\n".join(
            f"- {s.name}: {s.description}" for s in skill_schemas
        )
        today = _today_iso()

        system = (
            "You are a personal AI assistant with access to the user's "
            "calendar, to-do list, and other tools.\n"
            f"Today's date: {today}\n\n"
            "Available tools:\n"
            f"{tool_list}\n\n"
            "RULES:\n"
            "- Use tools when the user asks you to create, update, delete, "
            "list, or search calendar events or to-do items.\n"
            "- When answering questions, first check relevant context "
            "(calendar events, to-dos) using the tools, then synthesize.\n"
            "- If you use a tool, incorporate its result into your answer.\n"
            "- Always cite evidence markers from personal documents when "
            "referencing them, e.g. [7:2].\n"
            "- Be concise and helpful.\n"
        )

        evidence_block = ""
        if context.strip():
            evidence_block = (
                "\nRelevant personal information:\n"
                f"{context}\n"
            )

        prompt = (
            f"User Query: \"{query}\"\n\n"
            f"Known memory:\n{memory}\n\n"
            f"Recent conversation:\n{conversation}\n"
            f"{evidence_block}\n"
            "Answer the user's query. Use tools as needed.\n"
        )

        tools_openai = [s.to_openai_tool() for s in skill_schemas]

        response_text, _ = llm.generate_with_tools(
            prompt,
            system=system,
            history=None,
            tools=tools_openai if tools_openai else None,
            handlers=handlers if handlers else None,
            temperature=0.2,
        )

        # Add citations if we have search results but LLM forgot
        if search_results:
            return self._ensure_citations(response_text, search_results)
        return response_text


def _today_iso() -> str:
    """Return today's date as an ISO date string."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    