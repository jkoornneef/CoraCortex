"""Offline tests for per-skill memory (SkillMemoryStore + memory opt-in).

Covers the three independent pieces of the feature that can be tested
without an LLM:
  * the ``memory: true`` frontmatter opt-in is parsed into ``SkillDoc.memory``
  * the store round-trips, enforces its cap, and never raises on read
  * the execution prompt injects memory in the right place with the right
    precedence framing
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.skills.library import SkillLibrary
from src.skills.memory import SkillMemoryStore
from src.skills.prompts import execution_system_prompt


def _write_skill(root: Path, dir_name: str, frontmatter: str, body: str = "Do it.") -> None:
    d = root / dir_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {dir_name}\ndescription: A test skill.\n{frontmatter}---\n\n{body}",
        encoding="utf-8",
    )


class TestMemoryOptIn:
    """The ``memory:`` frontmatter key is the only gate on the feature."""

    def test_memory_true_opts_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_skill(Path(tmp), "alpha", "memory: true\n")
            doc = SkillLibrary.discover([Path(tmp)]).get("alpha")
            assert doc.memory is True

    def test_absent_memory_key_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_skill(Path(tmp), "beta", "")
            doc = SkillLibrary.discover([Path(tmp)]).get("beta")
            assert doc.memory is False

    @pytest.mark.parametrize("value", ["false", "no", "0", "", "maybe", "truthy"])
    def test_non_truthy_values_stay_off(self, value):
        with tempfile.TemporaryDirectory() as tmp:
            _write_skill(Path(tmp), "gamma", f"memory: {value}\n")
            doc = SkillLibrary.discover([Path(tmp)]).get("gamma")
            assert doc.memory is False, f"memory: {value!r} must not opt in"

    def test_catalog_does_not_leak_the_memory_flag(self):
        """The catalog is the router's surface — the opt-in is not routing
        information and must not appear there."""
        with tempfile.TemporaryDirectory() as tmp:
            _write_skill(Path(tmp), "delta", "memory: true\n")
            catalog = SkillLibrary.discover([Path(tmp)]).catalog_prompt()
            assert "memory" not in catalog.lower()

    def test_to_dict_excludes_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_skill(Path(tmp), "eps", "memory: true\n")
            doc = SkillLibrary.discover([Path(tmp)]).get("eps")
            assert "memory" not in doc.to_dict()


class TestSkillMemoryStore:
    def test_read_missing_file_returns_empty_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            assert store.read("nothing-here") == ""

    def test_replace_then_read_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            assert store.replace("alpha", "user prefers Celsius") is True
            assert store.read("alpha") == "user prefers Celsius"
            assert store.exists("alpha") is True

    def test_root_not_created_until_first_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "lazy"
            SkillMemoryStore(root)
            assert not root.exists(), "reading must not create the directory"
            SkillMemoryStore(root).replace("a", "x")
            assert root.exists()

    def test_over_cap_write_is_rejected_not_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp), max_chars=10)
            assert store.replace("alpha", "x" * 50) is False
            assert store.read("alpha") == "", "a rejected write must not land"

    def test_over_cap_keeps_previous_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp), max_chars=20)
            store.replace("alpha", "good note")
            assert store.replace("alpha", "y" * 100) is False
            assert store.read("alpha") == "good note"

    def test_replace_is_wholesale_not_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            store.replace("alpha", "first")
            store.replace("alpha", "second")
            assert store.read("alpha") == "second"

    def test_clear_removes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            store.replace("alpha", "note")
            assert store.clear("alpha") is True
            assert store.read("alpha") == ""
            # Clearing an already-clear skill is idempotent success — the
            # post-condition ("no memory") holds either way.
            assert store.clear("alpha") is True

    @pytest.mark.parametrize("bad", ["../escape", "a/b", "with space", "", ".", "..", "sub/../x"])
    def test_invalid_names_rejected_not_raised(self, bad):
        """A memory write must never crash skill execution, so a bad name
        is a rejected write (``False``) and a bad read is an empty string
        (``""``) — never an exception."""
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            assert store.replace(bad, "x") is False
            assert store.read(bad) == ""
            assert store.clear(bad) is False
            assert store.exists(bad) is False
            assert store.is_skill_newer(bad, Path(tmp) / "SKILL.md") is False

    def test_corrupt_file_reads_as_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root).mkdir(exist_ok=True)
            store = SkillMemoryStore(root)
            # A directory where the file should be is an unreadable "note".
            (root / "alpha.md").mkdir()
            assert store.read("alpha") == ""

    def test_is_skill_newer_advisory(self):
        import os
        import time

        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            skill_doc = Path(tmp) / "SKILL.md"
            skill_doc.write_text("old", encoding="utf-8")
            store.replace("alpha", "note")
            # Note written after the doc → not newer.
            assert store.is_skill_newer("alpha", skill_doc) is False
            # Make the doc newer than the note.
            future = time.time() + 100
            os.utime(skill_doc, (future, future))
            assert store.is_skill_newer("alpha", skill_doc) is True

    def test_is_skill_newer_missing_inputs_are_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            store.replace("alpha", "note")
            # Neither a missing doc nor a missing note means "stale".
            assert store.is_skill_newer("alpha", Path(tmp) / "nope.md") is False
            assert store.is_skill_newer("no-note", Path(tmp) / "SKILL.md") is False

    def test_known_names_lists_only_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SkillMemoryStore(Path(tmp))
            store.replace("alpha", "a")
            store.replace("beta", "b")
            assert set(store.known_names()) == {"alpha", "beta"}


class TestPromptInjection:
    def _prompt(self, memory=""):
        return execution_system_prompt("INSTRUCTIONS-BODY", memory)

    def test_no_memory_leaves_prompt_unchanged_in_shape(self):
        out = self._prompt()
        assert "INSTRUCTIONS-BODY" in out
        assert "Local notes" not in out

    def test_memory_is_injected(self):
        out = self._prompt("user prefers Celsius")
        assert "user prefers Celsius" in out

    def test_memory_appears_after_instructions(self):
        out = self._prompt("MARKER")
        assert out.index("INSTRUCTIONS-BODY") < out.index("MARKER")

    def test_memory_block_states_precedence(self):
        """The model must be told notes win, or it demotes them to a hint."""
        out = self._prompt("MARKER")
        lowered = out.lower()
        assert "win" in lowered, "memory block must state it overrides the doc"

    def test_memory_block_cannot_grant_tools(self):
        out = self._prompt("MARKER")
        assert "cannot grant you tools" in out

    def test_blank_memory_is_treated_as_absent(self):
        for blank in ("", "   ", "\n\t"):
            out = self._prompt(blank)
            assert "Local notes" not in out

    def test_memory_is_stripped(self):
        out = self._prompt("   padded-note   ")
        assert "padded-note" in out
        # No leading/trailing whitespace carried into the block body.
        block = out.split("Local notes", 1)[1]
        assert "   padded" not in block
