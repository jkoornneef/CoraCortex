"""The road-trip reply must not be rewritten by the synthesis model.

Live evidence, 2026-10-04. The user asked to change a Baltimore→Raleigh plan to
*"max 6.5 hours driving per day"*. The planner returned a correct, measured,
code-rendered reply — and the synthesis model was then handed that reply as
*evidence* and asked to rephrase it. It produced:

- a **one-day replan that was never computed**. The stored plan was still two
  days and had been re-cut at the old 6.0-hour cap, so the 6.5 never reached
  the planner at all;
- an arrival of **14:12** immediately after listing two 15-minute breaks.
  08:00 + 6h12m = 14:12 — the breaks were in its own list and missing from its
  own arithmetic;
- citations pointing at the wrong trips' pages.

Nothing was wrong with the plan. **The rewrite was the failure.** A rephrasing
that changes a number is indistinguishable from a correct one to the reader,
and it overwrote the only correct thing in the pipeline.

So the road-trip reply is returned verbatim. ``plan_render`` writes the prose
and the table from the measured ``TripPlan``; there is no model between that and
the user.

These tests pin the routing decision, not the plan arithmetic.
"""

from __future__ import annotations

from src.main import _VERBATIM_REPLY_SKILLS, _verbatim_reply


class TestVerbatimReplyExtraction:
    def test_the_road_trip_skill_is_registered(self):
        assert "road_trip_planner" in _VERBATIM_REPLY_SKILLS

    def test_a_successful_plan_reply_is_returned_as_is(self):
        result = {"success": True, "output": "**Baltimore → Raleigh** — 300.2 mi"}
        assert _verbatim_reply(result, "road_trip_planner") == (
            "**Baltimore → Raleigh** — 300.2 mi"
        )

    def test_the_text_is_not_stripped_of_its_meaning(self):
        """A table is whitespace. It must survive untouched.

        Trimming the ends is right; normalising the inside would reflow a
        markdown table into a paragraph, which is the same class of damage as
        rewriting the sentence around it.
        """
        table = "| Date | Leave | To |\n|---|---|---|\n| 2026-10-15 | 08:00 | Raleigh |"
        result = {"success": True, "output": f"\n\n{table}\n\n"}
        assert _verbatim_reply(result, "road_trip_planner") == table

    def test_other_skills_are_untouched(self):
        """todo/calendar/email return data that still needs a sentence wrapped."""
        result = {"success": True, "output": "Created 1 todo"}
        assert _verbatim_reply(result, "todo_ops") is None
        assert _verbatim_reply(result, "calendar_ops") is None

    def test_a_failed_result_is_not_answered_verbatim(self):
        """A failure has no reply to pass on; synthesis must still explain it."""
        result = {"success": False, "output": "Could not resolve that route."}
        assert _verbatim_reply(result, "road_trip_planner") is None

    def test_empty_output_falls_back_to_synthesis(self):
        assert _verbatim_reply({"success": True, "output": ""},
                               "road_trip_planner") is None
        assert _verbatim_reply({"success": True, "output": "   "},
                               "road_trip_planner") is None

    def test_a_non_dict_result_falls_back_rather_than_raising(self):
        assert _verbatim_reply("a bare string", "road_trip_planner") is None
        assert _verbatim_reply(None, "road_trip_planner") is None


class TestTheAnswerIsNotReformatted:
    """The property that matters: the numbers the user reads are the numbers
    the planner measured."""

    def test_a_reply_survives_the_handoff_unchanged(self):
        measured = (
            "**Baltimore MD → Raleigh NC** — ~300.2 mi, ~6.21h driving\n\n"
            "| Date | Leave | From | To | Drive | Finish |\n"
            "|---|---|---|---|---|---|\n"
            "| 2026-10-15 | 08:00 | Baltimore | (blank) | 6.0h (294 mi) | 14:15 |"
        )
        result = {"success": True, "output": measured}
        out = _verbatim_reply(result, "road_trip_planner")

        # Everything the planner asserted is still asserted, verbatim.
        assert out == measured
        assert "300.2 mi" in out
        assert "14:15" in out
        # And the thing the model invented is nowhere.
        assert "14:12" not in out
        assert "1 day" not in out.lower()

    def test_two_days_stay_two_days(self):
        """The exact regression: a 2-day plan described as 1 day.

        The synthesis pass is what turned ``days=2`` into "you could
        potentially complete the entire trip in one day".
        """
        measured = (
            "**Baltimore MD → Raleigh NC** — ~300.2 mi\n\n"
            "| Date | Leave | To | Drive | Finish |\n"
            "|---|---|---|---|---|\n"
            "| 2026-10-15 | 08:00 | (blank) | 6.0h (294 mi) | 14:15 |\n"
            "| 2026-10-16 | 08:00 | Raleigh | 12m (7 mi) | 08:12 |"
        )
        out = _verbatim_reply({"success": True, "output": measured},
                              "road_trip_planner")
        assert "2026-10-16" in out
        assert "12m (7 mi)" in out


class TestScopeIsNarrow:
    def test_orchestrator_text_is_not_implied_to_be_verbatim(self):
        """Only the road-trip *skill* is exempt.

        Orchestrator prose — progress reports, packing lists, checklists — is
        still the orchestrator's own LLM work, and the user asked for exactly
        that boundary: the road-trip portion is code-rendered, everything else
        is the orchestrator's call.
        """
        assert _VERBATIM_REPLY_SKILLS == frozenset({"road_trip_planner"})

    def test_the_skill_name_is_matched_exactly(self):
        result = {"success": True, "output": "hi"}
        assert _verbatim_reply(result, "road_trip_planner_v2") is None
        assert _verbatim_reply(result, "ROAD_TRIP_PLANNER") is None