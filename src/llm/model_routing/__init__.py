"""Model routing: plan, overrides, runtime router, profiler.

Home of the plan-based model routing system (spec: ``personal_notes/Model
Routing Profiler, Optimizer and Router (Implementation Spec).md``; plan:
``plan/feature-model-routing-1.md``).  The runtime resolver
(:class:`OptimalModelRouter`) and the offline profiler live here; the
existing ``src.llm.model_router.ModelRouter`` remains the public facade
and delegates to this package (plan D-001).

⚠ The package is ``model_routing`` because ``src/llm/routing.py`` is the
road-trip route module (plan D-004) — never rename it back.
"""

from __future__ import annotations

from src.llm.model_routing.ingest import INGEST_CALL_DEFAULTS, ingest_profile
from src.llm.model_routing.ollama_state import (
    OllamaState,
    host_id,
    normalize_model,
)
from src.llm.model_routing.overrides import EffectivePlan, OverrideFile, apply_overrides
from src.llm.model_routing.plan import RoutingPlan, default_plan_path, load_plan
from src.llm.model_routing.router import (
    DEFAULT_STEP_KIND,
    OptimalModelRouter,
    Resolution,
    TurnContext,
    begin_turn,
    current_turn,
    end_turn,
)

__all__ = [
    "DEFAULT_STEP_KIND",
    "EffectivePlan",
    "INGEST_CALL_DEFAULTS",
    "OptimalModelRouter",
    "OllamaState",
    "OverrideFile",
    "Resolution",
    "RoutingPlan",
    "TurnContext",
    "apply_overrides",
    "begin_turn",
    "current_turn",
    "default_plan_path",
    "end_turn",
    "host_id",
    "ingest_profile",
    "load_plan",
    "normalize_model",
]
