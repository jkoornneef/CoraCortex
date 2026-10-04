"""
Abstract base class for skill plugins.

Skills are the action-oriented extension point in CoraCortex.  They expose
OpenAI-compatible function schemas so the LLM can decide when and how to
invoke them during response synthesis.

There are two categories of skills:

* **Action skills** — perform side effects (create a calendar event, send
  an email, turn on the lights).
* **Context skills** — supply read-only evidence for question-answering
  (list upcoming calendar events, show open todos).

A single skill may be both: ``CalendarOpsSkill`` can list events (context)
*and* create events (action).

⚠️ ``execute_from_query`` — the default plugin-first entry point used by
``main.py`` — used to reference a ``logger`` that this module never defined.
It raised ``NameError: name 'logger' is not defined`` on the *success* path
(after a successful extraction), and the resulting handler raised the same
``NameError`` again from the ``except`` branch, masking the original. Any skill
relying on the default implementation therefore failed in the app while passing
every test, because nothing tested this method. Keep the module logger defined.

Lifecycle
---------
1. Instantiate with any config / dependencies.
2. Register via :meth:`SkillRegistry.register`.
3. The orchestrator collects tool schemas and passes them to the synthesis
   LLM when the ``ActionClassifier`` determines actions are needed.
4. If the LLM issues a tool call, the handler wrapper invokes
   :meth:`execute`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import Any

from src.core.contracts import Evidence, SkillCapability, SkillSchema

logger = logging.getLogger(__name__)


class SkillPlugin(ABC):
    """Base class for all skill plugins.

    Subclasses **must** implement :meth:`name`, :meth:`description`,
    :meth:`get_tool_schema`, and :meth:`execute`.  Optionally override
    :meth:`get_context` to provide read-only evidence and
    :meth:`get_capabilities` to declare metadata used by the action
    classifier.
    """

    # -- required -----------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this skill (e.g. ``'calendar_ops'``)."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description shown to the LLM."""
        ...

    @abstractmethod
    def get_tool_schema(self) -> SkillSchema:
        """Return the OpenAI function-calling schema for this skill.

        The returned :class:`SkillSchema` is converted to an OpenAI ``tools``
        entry by :meth:`SkillSchema.to_openai_tool` before being sent to the
        LLM.
        """
        ...

    @abstractmethod
    def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute a skill action.

        Parameters are passed directly from the LLM's tool call arguments.
        The return value must be a JSON-serialisable dict that will be
        injected back into the conversation as a tool result.
        """
        ...

    # -- plugin-first execution --------------------------------------------

    def execute_from_query(
        self,
        query: str,
        context: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Execute a skill from a raw user query (plugin-first architecture).

        The default implementation uses the analysis model to extract
        structured parameters from the query, then delegates to
        :meth:`execute`.  Subclasses may override for custom extraction.

        Parameters
        ----------
        query:
            The user's raw natural-language query.
        context:
            Optional evidence dicts from RAG/wiki search results.

        Returns
        -------
        A JSON-serialisable dict (same shape as :meth:`execute`).
        """
        from src.llm.model_router import ModelRouter
        from src.config import AppConfig

        # Build extraction prompt
        tool_schema = self.get_tool_schema()
        params_desc = "\n".join(
            f"  - {k}: {v.get('description', '')}"
            for k, v in tool_schema.parameters.get("properties", {}).items()
        )
        required = tool_schema.parameters.get("required", [])

        extraction_prompt = (
            f"Extract structured parameters from this user query for the \"{self.name}\" skill.\n\n"
            f"User query: \"{query}\"\n\n"
            f"Available parameters:\n{params_desc}\n\n"
            f"Required: {required}\n\n"
            f"Respond with JSON only. Include 'action' and any relevant parameters.\n"
            f"Example: {{\"action\": \"create\", \"title\": \"...\"}}"
        )

        # Use analysis model for extraction (lightweight, fast)
        try:
            from src.llm.llmrequest import ChatAgent
            agent = ChatAgent(provider="ollama", model="mistral")
            response, _ = agent.run(extraction_prompt, temperature=0.1)
            import json
            params = json.loads(response)
            if isinstance(params, dict):
                logger.info("%s: extracted params: %s", self.name, params)
                return self.execute(**params)
        except Exception as exc:
            logger.warning("%s: extraction failed, defaulting to list: %s", self.name, exc)

        # Fallback: list action
        return self.execute(action="list")

    # -- optional overrides -------------------------------------------------

    def get_context(self, query: str) -> list[Evidence] | None:
        """Supply read-only evidence for a user query.

        Called by the ``ActionClassifier`` when this skill is listed as a
        context source.  Return ``None`` (the default) if the skill has no
        context to contribute for the given query.

        Parameters
        ----------
        query:
            The user's original question, lower-cased.

        Returns
        -------
        A list of :class:`Evidence` items with stable ``evidence_id``
        values that the LLM can cite, or ``None``.
        """
        return None

    def get_capabilities(self) -> SkillCapability:
        """Declare what this skill can do.

        The default implementation returns a minimal capability.  Override
        to set ``provides_context``, ``has_side_effects``, and
        ``context_description``.
        """
        return SkillCapability(skill_name=self.name)

    # -- helpers ------------------------------------------------------------

    def _now_iso(self) -> str:
        """Return the current UTC time as an ISO-8601 string."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()
