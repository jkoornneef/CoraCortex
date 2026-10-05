"""Tests for the mode badge's orchestrator support.

The badge previously only ever showed skill-plugin mode.  Orchestrator
stickiness is real and intercepts *before* the classifier runs, so a user
mid-workflow had no on-screen explanation for why their message was answered
by a shopping or trip workflow — the same invisibility that made the
2026-10-05 misroute hard to diagnose.

``PluginMode.kind`` already carried ``"orchestrator"``; nothing ever set it.
"""
from __future__ import annotations

import re

from src.conversation.state import PluginMode
from src.core.progress import render_mode_badge


def _text(html: str) -> str:
    """Strip tags so assertions read against content, not markup."""
    return re.sub(r"<[^>]+>", "", html)


class TestOrchestratorBadge:
    def test_orchestrator_kind_renders(self):
        html = render_mode_badge(
            PluginMode(kind="orchestrator", name="shopping_coordinator")
        )
        assert html
        assert "shopping coordinator" in _text(html)

    def test_orchestrator_says_workflow_not_mode(self):
        """A workflow is not a mode: the routing differs, so the label must."""
        orch = _text(render_mode_badge(
            PluginMode(kind="orchestrator", name="shopping_coordinator")))
        skill = _text(render_mode_badge(
            PluginMode(kind="skill", name="road_trip_planner")))
        assert "workflow" in orch
        assert "road trip planner mode" in skill

    def test_orchestrator_hint_reflects_real_routing(self):
        """The skill hint promises a decline the orchestrator cannot do.

        A skill mode is declined by ``owns_message``; an orchestrator takes
        the message ahead of the classifier and only releases on the abandon
        patterns.  Promising "switch" for an orchestrator would misdescribe
        the routing.
        """
        orch = _text(render_mode_badge(
            PluginMode(kind="orchestrator", name="shopping_coordinator")))
        skill = _text(render_mode_badge(
            PluginMode(kind="skill", name="road_trip_planner")))
        assert "in progress" in orch
        assert "in progress" not in skill
        assert "never mind" in orch and "never mind" in skill

    def test_orchestrator_is_visually_distinct(self):
        """Colour must differ so the two kinds are distinguishable at a glance."""
        orch = render_mode_badge(
            PluginMode(kind="orchestrator", name="shopping_coordinator"))
        skill = render_mode_badge(
            PluginMode(kind="skill", name="road_trip_planner"))
        assert orch != skill
        # Compare the declared colours, not the whole string.
        c_orch = re.search(r"color:(#[0-9a-f]{6})", orch).group(1)
        c_skill = re.search(r"color:(#[0-9a-f]{6})", skill).group(1)
        assert c_orch != c_skill

    def test_phase_appears_as_the_reason(self):
        """The phase tells the user where in the workflow they are."""
        html = _text(render_mode_badge(PluginMode(
            kind="orchestrator", name="vacation_planner",
            reason="initial_planning")))
        assert "initial planning" in html

    def test_reason_is_escaped(self):
        """Phase text comes from persisted state — never inject raw HTML."""
        html = render_mode_badge(PluginMode(
            kind="orchestrator", name="shopping_coordinator",
            reason="<script>alert(1)</script>"))
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


class TestBadgeUnchanged:
    def test_no_mode_renders_nothing(self):
        assert render_mode_badge(None) == ""
        assert render_mode_badge(PluginMode(name="")) == ""

    def test_skill_badge_does_not_pulse(self):
        """A mode is a state, not work in progress."""
        for mode in (PluginMode(kind="skill", name="x"),
                     PluginMode(kind="orchestrator", name="x")):
            assert "animation" not in render_mode_badge(mode)

    def test_badge_is_deterministic(self):
        """The timer skips DOM writes only when the string is identical."""
        mode = PluginMode(kind="orchestrator", name="shopping_coordinator",
                          reason="understanding")
        assert render_mode_badge(mode) == render_mode_badge(mode)

    def test_unknown_kind_defaults_to_skill(self):
        """An unrecognised kind must still render, not raise."""
        assert render_mode_badge(PluginMode(kind="future", name="thing"))