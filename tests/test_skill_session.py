"""Offline tests for SkillSession — the routing-phase skip optimisation."""

from __future__ import annotations

from src.skills.session import DEFAULT_TTL, SkillSession


class TestBasics:
    def test_new_session_is_inactive(self):
        s = SkillSession()
        assert not s.is_active
        assert s.active is None
        assert s.instructions == ""

    def test_activate_makes_it_active(self):
        s = SkillSession()
        s.activate("calculator", "Do arithmetic via calculate_tool.")
        assert s.is_active
        assert s.active == "calculator"
        assert "calculate_tool" in s.instructions

    def test_clear_resets(self):
        s = SkillSession()
        s.activate("calculator", "body")
        s.clear()
        assert not s.is_active
        assert s.active is None
        assert s.instructions == ""


class TestTTL:
    def test_default_ttl_is_three(self):
        assert DEFAULT_TTL == 3
        assert SkillSession().ttl == 3

    def test_expires_exactly_at_ttl(self):
        s = SkillSession()
        s.activate("calculator", "body")
        # Still active on the turn it was loaded.
        s.consume_turn()
        assert s.is_active
        s.consume_turn()
        assert s.is_active
        # Third consume exhausts the TTL.
        s.consume_turn()
        assert not s.is_active
        assert s.active is None
        assert s.instructions == ""

    def test_custom_ttl(self):
        s = SkillSession(ttl=1)
        s.activate("x", "body")
        s.consume_turn()
        assert not s.is_active

    def test_activate_resets_ttl(self):
        s = SkillSession()
        s.activate("a", "body")
        s.consume_turn()
        s.consume_turn()
        s.activate("a", "body")
        assert s.turns_remaining == s.ttl

    def test_consume_turn_on_inactive_is_a_noop(self):
        s = SkillSession()
        s.consume_turn()
        assert not s.is_active
        assert s.turns_remaining == 0

    def test_replacing_skill_switches_active(self):
        s = SkillSession()
        s.activate("a", "body-a")
        s.activate("b", "body-b")
        assert s.active == "b"
        assert s.instructions == "body-b"

    def test_instructions_hidden_when_expired(self):
        s = SkillSession(ttl=1)
        s.activate("a", "secret-body")
        s.consume_turn()
        assert s.instructions == ""


class TestIndependence:
    def test_two_sessions_are_independent(self):
        """Regression guard: SkillSession must never be a shared singleton."""
        a = SkillSession()
        b = SkillSession()
        a.activate("calculator", "body-a")
        assert a.is_active
        assert not b.is_active
        assert b.active is None
