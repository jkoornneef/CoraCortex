"""The rights algebra, tested as a table.

`notes/llm_model_refactor.md` Phase 3 asks for table-driven coverage over
absent / empty / wildcard / named allow and deny lists, crossed with
needs-present/absent and caps-available/unavailable, plus a visible
diagnostic when a needed tool is denied.

Two semantics are pinned repeatedly here because both were previously
inverted somewhere in the codebase:

* ``None`` (key absent) means *no allow-list* — everything, minus denies.
* ``()`` (present but empty) means *nothing at all*.
* ``["*"]`` is the explicit spelling of "everything", identical to absent.
"""

from __future__ import annotations

import logging

import pytest

from src.llm.rights import (
    ESCAPE_HATCHES,
    RightsRequest,
    WILDCARD,
    is_hatch,
    resolve_rights,
)

ALL = ("read_file", "write_file", "calculate", "run_command")


# ---------------------------------------------------------------------------
# Allow-list shapes
# ---------------------------------------------------------------------------

class TestAllowListShapes:
    def test_absent_means_no_allow_list(self):
        r = resolve_rights(RightsRequest(available=ALL))
        assert set(r.tools) == set(ALL)

    def test_empty_allow_list_means_nothing(self):
        """``allowed: []`` must NOT grant everything."""
        r = resolve_rights(RightsRequest(grants=(), available=ALL))
        assert r.tools == ()

    def test_wildcard_means_everything(self):
        r = resolve_rights(RightsRequest(grants=(WILDCARD,), available=ALL))
        assert set(r.tools) == set(ALL)

    def test_wildcard_is_not_a_literal_tool_name(self):
        r = resolve_rights(RightsRequest(grants=(WILDCARD,), available=ALL))
        assert WILDCARD not in r.tools

    def test_named_allow_list_restricts(self):
        r = resolve_rights(
            RightsRequest(grants=("read_file", "calculate"), available=ALL)
        )
        assert set(r.tools) == {"read_file", "calculate"}


# ---------------------------------------------------------------------------
# Deny wins
# ---------------------------------------------------------------------------

class TestDenyWins:
    def test_deny_beats_allow(self):
        r = resolve_rights(
            RightsRequest(grants=("read_file",), denies=("read_file",),
                          available=ALL)
        )
        assert r.tools == ()

    def test_deny_beats_wildcard(self):
        """The documented rule: 'disallowed wins' holds for ["*"] too."""
        r = resolve_rights(
            RightsRequest(grants=(WILDCARD,), denies=("write_file",),
                          available=ALL)
        )
        assert "write_file" not in r.tools
        assert "read_file" in r.tools

    def test_deny_beats_absent_allow_list(self):
        r = resolve_rights(RightsRequest(denies=("calculate",), available=ALL))
        assert "calculate" not in r.tools


# ---------------------------------------------------------------------------
# needs as a hard ceiling
# ---------------------------------------------------------------------------

class TestNeedsIsACeiling:
    def test_config_cannot_introduce_an_unrequested_tool(self):
        """A wildcard grant must not hand the model a tool code never asked for."""
        r = resolve_rights(
            RightsRequest(needs=("read_file",), grants=(WILDCARD,), available=ALL)
        )
        assert r.tools == ("read_file",)

    def test_empty_needs_means_no_tools(self):
        r = resolve_rights(
            RightsRequest(needs=(), grants=(WILDCARD,), available=ALL)
        )
        assert r.tools == ()

    def test_needs_none_is_unconstrained(self):
        r = resolve_rights(RightsRequest(needs=None, available=ALL))
        assert set(r.tools) == set(ALL)

    def test_need_outside_grants_is_denied_and_reported(self):
        r = resolve_rights(
            RightsRequest(needs=("read_file", "write_file"),
                          grants=("read_file",), available=ALL)
        )
        assert r.tools == ("read_file",)
        assert r.degraded
        assert [n for n, _ in r.denied_but_needed] == ["write_file"]


# ---------------------------------------------------------------------------
# caps
# ---------------------------------------------------------------------------

class TestCapabilities:
    def test_no_tool_support_blocks_everything(self):
        r = resolve_rights(
            RightsRequest(needs=("read_file",), caps_tools=False, available=ALL)
        )
        assert r.tools == ()
        assert r.degraded

    def test_caps_allow_list_narrows(self):
        r = resolve_rights(
            RightsRequest(needs=("read_file", "write_file"),
                          caps_allowed=("read_file",), available=ALL)
        )
        assert r.tools == ("read_file",)

    def test_caps_wildcard_is_everything(self):
        r = resolve_rights(
            RightsRequest(needs=("read_file",), caps_allowed=(WILDCARD,),
                          available=ALL)
        )
        assert r.tools == ("read_file",)


# ---------------------------------------------------------------------------
# Unregistered needs
# ---------------------------------------------------------------------------

class TestUnregisteredNeeds:
    def test_need_not_in_registry_is_reported(self):
        r = resolve_rights(RightsRequest(needs=("nonexistent",), available=ALL))
        assert r.tools == ()
        assert r.degraded
        assert "nonexistent" in [n for n, _ in r.denied_but_needed]

    def test_need_in_registry_survives(self):
        r = resolve_rights(RightsRequest(needs=("read_file",), available=ALL))
        assert r.tools == ("read_file",)


# ---------------------------------------------------------------------------
# Escape hatches — a separate tier
# ---------------------------------------------------------------------------

class TestEscapeHatches:
    def test_run_command_is_a_hatch(self):
        assert is_hatch("run_command")
        assert not is_hatch("read_file")

    def test_hatch_grants_are_all_or_nothing(self):
        """Naming a program must not narrow the hatch.

        There is no ``commands:`` allow-list by design: it looked like a
        middle path but could be bypassed, and bounding a capability whose
        power lives in its arguments needs program semantics a config
        cannot express. See notes/llm_model_refactor.md Part 9.
        """
        r = resolve_rights(
            RightsRequest(needs=("run_command",), grants=("facepost.exe",),
                          available=ALL)
        )
        assert r.tools == (), (
            "a non-wildcard grant must not partially admit a hatch"
        )
        assert "run_command" in r.denied_hatches

    def test_hatch_granted_by_wildcard_is_whole(self):
        r = resolve_rights(
            RightsRequest(needs=("run_command",), grants=(WILDCARD,),
                          denies=(), available=ALL)
        )
        assert r.tools == ("run_command",)

    def test_hatch_denied_reports_reason(self):
        r = resolve_rights(
            RightsRequest(needs=("run_command",), grants=("read_file",),
                          available=ALL)
        )
        assert r.denied_hatches == ("run_command",)
        reason = dict(r.denied_but_needed)["run_command"]
        assert "tools.allowed" in reason

    def test_hatches_are_a_known_set(self):
        assert "run_command" in ESCAPE_HATCHES


# ---------------------------------------------------------------------------
# Diagnostics — the louder half of Phase 3
# ---------------------------------------------------------------------------

class TestDiagnostics:
    def test_denied_need_is_logged(self, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_rights(RightsRequest(needs=("write_file",),
                                        grants=("read_file",), available=ALL))
        assert any("write_file" in r.message for r in caplog.records)

    def test_satisfied_need_logs_nothing(self, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_rights(RightsRequest(needs=("read_file",),
                                        grants=("read_file",), available=ALL))
        assert not [r for r in caplog.records
                    if "denied despite being required" in r.message]

    def test_reason_is_human_readable(self):
        r = resolve_rights(RightsRequest(needs=("write_file",),
                                        grants=("read_file",), available=ALL))
        reason = dict(r.denied_but_needed)["write_file"]
        assert "write_file" in reason
        assert "tools.allowed" in reason

    def test_degraded_flag_tracks_drops(self):
        ok = resolve_rights(RightsRequest(needs=("read_file",),
                                         grants=("read_file",), available=ALL))
        assert ok.degraded is False
        bad = resolve_rights(RightsRequest(needs=("read_file", "write_file"),
                                          grants=("read_file",), available=ALL))
        assert bad.degraded is True


# ---------------------------------------------------------------------------
# The matrix the plan asked for
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grants", [None, (), ("read_file",), (WILDCARD,)])
@pytest.mark.parametrize("needs", [None, (), ("read_file", "write_file")])
@pytest.mark.parametrize("caps_tools", [True, False])
def test_matrix_never_raises_and_is_consistent(grants, needs, caps_tools):
    """absent/empty/wildcard/named × needs present/absent × caps on/off.

    Every combination must produce a coherent result: nothing granted
    that was not both needed (when needs is declared) and permitted.
    """
    r = resolve_rights(
        RightsRequest(needs=needs, grants=grants, caps_tools=caps_tools,
                      available=ALL)
    )
    assert set(r.tools) <= set(ALL)
    if needs is not None:
        assert set(r.tools) <= set(needs)
    if not caps_tools:
        assert r.tools == ()
    # granted and effective agree — no tool is granted but unusable.
    assert r.granted == r.effective
    assert r.degraded == bool(r.denied_but_needed)