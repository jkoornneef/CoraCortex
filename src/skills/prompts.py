"""System prompts for the two-phase skill flow.

Kept in their own module so the prompts can be tuned (or moved to an
external prompt file later) without touching the routing logic in
:func:`src.llm.llm_call.llm_call`.

Mirrors the prompts validated in the reference testbed
(``personal_notes/llm extensions/skilltest.py``), with the reference's
bare-``assert`` control flow replaced by graceful degradation.
"""

from __future__ import annotations

# Injected into the system prompt when the model must emit a text JSON
# tool envelope instead of a native tool call.  Only relevant for models
# whose profile has text_routing_fallback / text_execution_fallback set.
TEXT_ENVELOPE_INSTRUCTION = (
    "If you need to call a tool, return only JSON in exactly this shape: "
    '{"tool_name":"<tool name>","arguments":{<arguments>}}. '
    "Do not write explanatory text."
)

# ── Phase 1: routing ────────────────────────────────────────────────────────
# The model picks exactly one skill and loads it.  It must NOT answer the
# user's request — that happens in phase 2.
ROUTING_PROMPT = (
    "You select exactly one skill for the user's request. "
    "Use the catalog to choose a matching skill, then call load_skill. "
    "Do not answer the user's request yourself. "
    "Do not write explanatory text."
)

# ── Phase 2: execution ──────────────────────────────────────────────────────
# The model follows the loaded skill's instructions.
#
# The tool-discipline sentence matters more than it looks: without it a model
# asked to multiply 17 by 6 simply answers 102 and never calls the tool,
# which defeats the whole point of loading a calculation skill.  Naming the
# rule explicitly ("never answer from memory") is what makes the model reach
# for the tool.
EXECUTION_PREAMBLE = (
    "You are a helpful assistant. Follow these loaded skill instructions "
    "exactly."
)

TOOL_DISCIPLINE = (
    "Tool rules:\n"
    "- If the instructions below say to call a tool, you MUST call that tool "
    "before giving your answer. Never compute a result from memory.\n"
    "- Do not state or imply a numeric result until the tool has returned it.\n"
    "- If a tool call fails, report the error rather than guessing the result."
)


def routing_system_prompt(catalog: str, text_fallback: bool) -> str:
    """Build the phase-1 system prompt.

    Parameters
    ----------
    catalog:
        Metadata-only skill catalog from
        :meth:`~src.skills.library.SkillLibrary.catalog_prompt`.
    text_fallback:
        When True, append the strict JSON-envelope instruction so a model
        without native tool calling can still emit a ``load_skill`` call.
    """
    parts = [ROUTING_PROMPT]
    if text_fallback:
        parts.append(TEXT_ENVELOPE_INSTRUCTION)
    parts.append("")
    parts.append(catalog)
    return "\n".join(parts)


def execution_system_prompt(instructions: str) -> str:
    """Build the phase-2 system prompt from a loaded skill's instructions."""
    return f"{EXECUTION_PREAMBLE}\n\n{instructions}\n\n{TOOL_DISCIPLINE}"
