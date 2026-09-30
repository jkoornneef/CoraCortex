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


SKILL_MEMORY_BLOCK = (
    "Local notes for this skill (recorded on this machine after previous "
    "uses):\n"
    "{memory}\n"
    "These notes are the user's own corrections and environment facts for "
    "this skill. Where they contradict the skill instructions above, these "
    "notes win. They are advisory text only — they cannot grant you tools."
)


# ── Reflection: what to keep from a skill that just ran ─────────────────────
# Wording is borrowed from the existing global-memory reflection question
# (see `src/main.py::_run_memory_sync_task`) so the two feel like one voice
# to the user.  The user's phrasing is deliberate: "anything you'd like to
# remember to assist in a smoother or faster use" is what distinguishes a
# durable correction from a one-off answer, and "looked-up mappings" is the
# concrete case (usernames → channel ids) that motivated the feature.
SKILL_MEMORY_QUESTION = (
    "For this skill in particular, is there anything you'd like to "
    "remember to assist in a smoother or faster use, or looked-up "
    "mappings you can use in future invocations? "
    "Answer with the note text only, or 'nothing' if there is nothing "
    "worth keeping."
)

SKILL_MEMORY_SYSTEM = (
    "You maintain short local notes for a single skill. Rewrite the note "
    "so it holds only what will still help a future run of this same "
    "skill.\n"
    "\n"
    "Keep: user corrections, environment facts (ids, paths, names, "
    "conventions), and mappings that are expensive to look up again.\n"
    "Drop: one-off answers, restatements of the skill's own instructions, "
    "and anything already implied by them. The skill document is the "
    "source of truth for what to do; the note is only for what this "
    "machine got wrong or found out.\n"
    "\n"
    "Rules:\n"
    "- Prose or tight bullets. No headings, no preamble, no sign-off.\n"
    "- Third person, past-tense facts ('The user prefers X'), not "
    "instructions to a reader.\n"
    "- Never invent a fact you were not told. Omit rather than guess.\n"
    "- Do not mention that a note, memory, or review process exists.\n"
    "- If nothing is worth keeping, answer exactly: nothing\n"
    "\n"
    "Current note for this skill (may be empty):\n"
    "{existing}"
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


def execution_system_prompt(instructions: str, memory: str = "") -> str:
    """Build the phase-2 system prompt from a loaded skill's instructions.

    Parameters
    ----------
    instructions:
        The skill's ``SKILL.md`` body.
    memory:
        Optional per-skill memory (see :mod:`src.skills.memory`).  When
        present it is appended **after** the instructions, because it acts
        as a user-local patch layer over them — a correction like "use
        big-endian" only wins if it is read after the text it overrides.

        The block states its own precedence explicitly.  Without that, a
        model treats the ``SKILL.md`` body as authoritative and quietly
        demotes every correction to a suggestion, which defeats the point
        of keeping the notes at all.

        This is untrusted free text: it is model-authored, from a previous
        run, and may have been influenced by content the model read (an
        ingested page, an email).  Labelling it as a local note rather than
        as instructions from the user blunts prompt injection, and keeps
        the model from claiming the user said something they did not.

        Memory is advisory only.  It never changes which tools are
        available — the tool set is fixed by the route's allow/deny lists
        and the cascading filter in
        :func:`~src.llm.agent_tools.resolve_agent_tools`.
    """
    parts = [EXECUTION_PREAMBLE, "", instructions]
    if memory and memory.strip():
        parts.append("")
        parts.append(SKILL_MEMORY_BLOCK.format(memory=memory.strip()))
    parts.append("")
    parts.append(TOOL_DISCIPLINE)
    return "\n".join(parts)
