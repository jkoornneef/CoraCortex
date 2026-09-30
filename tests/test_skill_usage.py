"""Offline tests for the skill usage recorder and reflection note parsing.

Two small units with subtle contracts, tested apart from the LLM:

  * :class:`SkillUsageRecorder` — the bounded buffer that tells the
    reflection pass *which* skill ran.
  * :func:`_extract_skill_memory_note` — the normaliser that decides
    whether a reflection reply means "keep this", "clear it", or
    "that reply was unusable".

The ``""`` vs ``None`` distinction in the parser is the important one:
``""`` is a decision to clear, ``None`` is a failure to retry.  Getting
that backwards either strands a note the model disowned, or silently
deletes real learning on the strength of an API error.
"""

from __future__ import annotations

import pytest

from src.main import _extract_skill_memory_note
from src.skills.usage import DEFAULT_CAPACITY, SkillUsageRecorder


class TestSkillUsageRecorder:
    def test_record_and_drain(self):
        rec = SkillUsageRecorder()
        rec.record("slack")
        records = rec.drain()
        assert len(records) == 1
        assert records[0][0] == "slack"
        assert rec.drain() == []

    def test_drain_empties_the_buffer(self):
        rec = SkillUsageRecorder()
        rec.record("a")
        rec.drain()
        assert rec.drain() == [], "drain must be destructive"
        assert len(rec) == 0

    def test_falsy_name_is_ignored(self):
        rec = SkillUsageRecorder()
        rec.record("")
        rec.record(None)
        assert len(rec) == 0

    def test_skills_since_is_distinct_and_ordered(self):
        rec = SkillUsageRecorder()
        for name in ("b", "a", "b", "c", "a"):
            rec.record(name)
        assert rec.skills_since() == ["b", "a", "c"]

    def test_buffer_is_bounded(self):
        rec = SkillUsageRecorder(capacity=5)
        for i in range(50):
            rec.record(f"s{i}")
        assert len(rec) == 5
        # Oldest are dropped, newest retained.
        assert [n for n, _ in rec.peek()] == [f"s{i}" for i in range(45, 50)]

    def test_default_capacity_is_sane(self):
        assert 0 < DEFAULT_CAPACITY <= 1000
        assert len(SkillUsageRecorder()) == 0

    def test_timestamps_are_iso_utc(self):
        rec = SkillUsageRecorder()
        rec.record("x")
        stamp = rec.peek()[0][1]
        from datetime import datetime
        parsed = datetime.fromisoformat(stamp)
        assert parsed.tzinfo is not None, "timestamps must be timezone-aware"


class TestExtractSkillMemoryNote:
    def test_plain_note_is_kept(self):
        assert _extract_skill_memory_note("user prefers Celsius") == (
            "user prefers Celsius"
        )

    @pytest.mark.parametrize("reply", ["", "   ", "\n\n"])
    def test_empty_reply_is_a_failure_not_a_clear(self, reply):
        assert _extract_skill_memory_note(reply) is None

    @pytest.mark.parametrize("reply", ["nothing", "Nothing.", "none", "N/A", "  nothing  "])
    def test_nothing_markers_mean_clear(self, reply):
        assert _extract_skill_memory_note(reply) == ""

    def test_fenced_note_is_unwrapped(self):
        reply = "```markdown\n- prefers Celsius\n- uses metric\n```"
        assert _extract_skill_memory_note(reply) == "- prefers Celsius\n- uses metric"

    def test_lead_in_label_is_stripped(self):
        assert _extract_skill_memory_note("Note: prefers Celsius") == "prefers Celsius"
        assert (
            _extract_skill_memory_note("Here is the updated note: uses metric")
            == "uses metric"
        )

    @pytest.mark.parametrize(
        "reply",
        [
            "I cannot help with that.",
            "I'm sorry, I can't do that.",
            "Error: rate limited",
            '{"note": "structured not prose"}',
        ],
    )
    def test_refusals_and_errors_are_failures(self, reply):
        """An API error must never be written into the user's skill memory."""
        assert _extract_skill_memory_note(reply) is None

    def test_substantive_note_containing_the_word_nothing_is_kept(self):
        reply = "nothing about temperature, but the user wants metric units"
        assert _extract_skill_memory_note(reply) == reply
