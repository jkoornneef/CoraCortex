"""Orchestrator plugins — stateful, multi-phase workflow controllers.

Orchestrators differ from :class:`SkillPlugin` in that they:

* Persist state across conversation sessions.
* Drive multi-phase workflows with explicit state machines.
* Call the LLM, RAG, and atomic skills as tools (not the other way around).
* Own the conversation when active.
"""

from src.plugins.orchestrators.base import (
    OrchestratorPlugin,
    OrchestratorResponse,
    OrchestratorStatus,
)
from src.plugins.orchestrators.registry import OrchestratorRegistry

__all__ = [
    "OrchestratorPlugin",
    "OrchestratorResponse",
    "OrchestratorStatus",
    "OrchestratorRegistry",
]
