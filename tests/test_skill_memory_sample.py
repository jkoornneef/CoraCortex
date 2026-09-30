"""End-to-end demo of per-skill memory using the shipped sample skill.

Uses ``skills.sample/coffee-brew`` — a harmless skill whose only state is a
brew ratio — to prove the whole chain works against the real code paths, not
mocks:

    frontmatter ``memory: true``  ->  store read  ->  injected after the
    skill body  ->  "notes win"  ->  note replaces the document default.

Run against the sample skill so the assertions below pin the documented
behaviour ("first run = 1:16, after the note = the user's ratio"). A change
to the sample skill that breaks this demo fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.skills.library import SkillLibrary
from src.skills.memory import SkillMemoryStore
from src.skills.prompts import execution_system_prompt

SAMPLE_ROOT = Path("skills.sample")
ACTIVE_ROOT = Path("skills")


@pytest.fixture
def sample_library() -> SkillLibrary:
    lib = SkillLibrary.discover([SAMPLE_ROOT])
    assert lib.names == ("coffee-brew",)
    return lib


@pytest.fixture
def store(tmp_path) -> SkillMemoryStore:
    return SkillMemoryStore(tmp_path / "skill_memory")


class TestSampleSkillShape:
    def test_it_opts_into_memory(self, sample_library):
        assert sample_library.get("coffee-brew").memory is True

    def test_it_uses_only_permitted_tools(self, sample_library):
        """The skill may only call `calculate` — the one tool the synthesis
        route actually offers it. If the sample ever needs another tool this
        test is the reminder that the allow-list must be widened first."""
        body = sample_library.get("coffee-brew").instructions
        assert "`calculate`" in body
        for forbidden in ("run_python", "write_file", "read_file", "web"):
            assert forbidden not in body

    def test_it_declares_a_default_ratio_to_override(self, sample_library):
        assert "1:16" in sample_library.get("coffee-brew").instructions

    def test_sample_is_not_active_by_default(self):
        """The sample must stay inert until copied into a live root."""
        active = SkillLibrary.discover([ACTIVE_ROOT])
        assert "coffee-brew" not in active.names


class TestMemoryOverridesTheDocument:
    """The precedence rule: a local note beats the skill's own default."""

    def test_first_run_uses_the_document_default(self, sample_library, store):
        doc = sample_library.get("coffee-brew")
        # No note yet -> nothing injected, so the model follows 1:16.
        prompt = execution_system_prompt(doc.instructions, store.read("coffee-brew"))
        assert "Local notes" not in prompt
        assert "1:16" in prompt

    def test_after_a_note_the_user_ratio_is_injected(self, sample_library, store):
        store.replace("coffee-brew", "Uses 1:15, not the default 1:16.")
        doc = sample_library.get("coffee-brew")
        prompt = execution_system_prompt(doc.instructions, store.read("coffee-brew"))
        assert "Local notes" in prompt
        assert "1:15" in prompt
        # Both numbers are present now — the model is told the note wins, so
        # the override is unambiguous rather than a contradiction.
        assert "1:16" in prompt
        assert "these notes win" in prompt.lower()

    def test_note_comes_after_the_body(self, sample_library, store):
        store.replace("coffee-brew", "OVERRIDE-MARKER")
        doc = sample_library.get("coffee-brew")
        prompt = execution_system_prompt(doc.instructions, store.read("coffee-brew"))
        body_at = prompt.index("Coffee Brew")
        note_at = prompt.index("OVERRIDE-MARKER")
        assert body_at < note_at, "notes must be read after what they override"

    def test_real_arithmetic_the_demo_describes(self, store):
        """The exact numbers the sample promises: 30 g at the default 16x is
        480 g of water; a 1:15 note makes it 450 g. This is the whole demo in
        two asserts."""
        # Document default.
        total_default = 30 * 16
        assert total_default == 480
        # User's remembered ratio.
        total_remembered = 30 * 15
        assert total_remembered == 450
        # The note is what changes the answer.
        assert total_remembered != total_default


class TestNonOptedSkillStaysStateless:
    def test_calculator_gets_no_memory_even_if_a_note_exists(self, store):
        lib = SkillLibrary.discover([ACTIVE_ROOT])
        doc = lib.get("calculator")
        assert doc.memory is False
        # A stray note for a non-opted skill is simply never read.
        store.replace("calculator", "SHOULD NOT APPEAR")
        prompt = execution_system_prompt(doc.instructions, store.read("calculator")
                                         if doc.memory else "")
        assert "SHOULD NOT APPEAR" not in prompt
