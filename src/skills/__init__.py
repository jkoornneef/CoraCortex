"""Skill documents — progressive-disclosure ``SKILL.md`` instructions.

Distinct from :mod:`src.plugins.skills`, which holds action-oriented
``SkillPlugin`` objects the LLM invokes directly.  Here a skill is a
Markdown document whose instructions are loaded on demand in a second LLM
phase.
"""

from src.skills.library import SkillDoc, SkillLibrary
from src.skills.session import DEFAULT_TTL, SkillSession

__all__ = ["SkillDoc", "SkillLibrary", "SkillSession", "DEFAULT_TTL"]
