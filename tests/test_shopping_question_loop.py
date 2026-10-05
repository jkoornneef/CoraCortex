"""Tests for the Shopping Coordinator's follow-up question loop.

Live 2026-10-05: the user answered "My cpu is i7-11700K" and the coordinator
asked for the CPU model **three more times**.  Two independent defects caused
it, and neither was the LLM misbehaving — both were the prompt and the record
hiding state the model needed.
"""

from __future__ import annotations

from src.plugins.orchestrators.shopping.extractor import ShoppingExtractor
from src.plugins.orchestrators.shopping.models import (
    Criticality,
    Requirement,
    RequirementStatus,
    ShoppingSession,
)
from src.plugins.orchestrators.shopping.prompts import generate_followup


def _session() -> ShoppingSession:
    s = ShoppingSession(session_id="s1", item_name="graphics card",
                        category="graphics_card")
    s.budget_max = 600.0
    s.currency = "USD"
    return s


class TestFollowUpPromptShowsKnownAnswers:
    def test_prompt_includes_answered_requirements_with_values(self):
        """The loop-breaker: the model must see what is already answered.

        With only the pending list rendered, the prompt showed
        ``- CPU model (soft)`` and the model re-asked forever — it had no way
        to know the answer existed.
        """
        s = _session()
        s.requirements.append(Requirement(key="cpu_model", label="CPU model"))
        s = ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"}]})

        prompt = generate_followup(s, pending=[])

        assert "CPU model" in prompt
        assert "i7-11700K" in prompt

    def test_prompt_labels_the_two_groups_distinctly(self):
        s = _session()
        s.requirements.append(Requirement(key="cpu_model", label="CPU model"))
        s = ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"}]})
        prompt = generate_followup(s, pending=[
            Requirement(key="psu_wattage", label="Power supply wattage")])
        assert "do NOT ask about these again" in prompt
        assert "Ask about ONLY these this turn" in prompt

    def test_declined_requirement_is_shown_not_silently_dropped(self):
        """A blank value is still answered-as-blank.

        Omitting it would make the model assume the question is open and ask
        again — the original bug.
        """
        s = _session()
        s.requirements.append(Requirement(
            key="form_factor", label="Case form factor", value=None,
            status=RequirementStatus.REJECTED, question_asked=True))
        prompt = generate_followup(s, pending=[])
        assert "Case form factor" in prompt
        assert "not specified" in prompt

    def test_pending_list_still_present(self):
        """The fix must not remove the ask-list."""
        s = _session()
        prompt = generate_followup(s, pending=[
            Requirement(key="psu_wattage", label="Power supply wattage",
                        criticality=Criticality.HARD)])
        assert "Power supply wattage" in prompt
        assert "(hard)" in prompt

    def test_empty_session_renders_without_placeholder_crash(self):
        prompt = generate_followup(_session(), pending=[])
        assert "(none)" in prompt

    def test_prompt_forbids_reasking_known_items(self):
        """The instruction and the data must agree.

        The old prompt said "never repeats a question the user has already
        answered" while never listing them, so compliance was impossible.
        """
        s = _session()
        s.requirements.append(Requirement(key="cpu_model", label="CPU model"))
        s = ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"}]})
        prompt = generate_followup(s, pending=[])
        assert 'NEVER asks about anything under "Already established"' in prompt

    def test_never_asks_for_price_when_budget_is_stated(self):
        """The live failure: it asked for a price range with a $600 budget.

        Two causes.  The prompt's own *example* ended with "What price range
        are you targeting?" — a few-shot example a model copies far more
        readily than it follows an abstract rule — and there was no explicit
        statement that a stated budget already answers the price question.
        """
        s = _session()
        s.requirements.append(Requirement(
            key="price", label="Price", value=600,
            status=RequirementStatus.STATED, criticality=Criticality.HARD))
        prompt = generate_followup(s, pending=[])
        assert "A stated budget IS the price range" in prompt
        # The example must not model the forbidden question.
        assert "price range are you targeting" not in prompt


class TestEstablishedIsNotThePendingComplement:
    """`known` used to be "everything not in this turn's pending list".

    ``pending`` is capped at MAX_QUESTIONS_PER_TURN, so every requirement
    beyond the cap was filed under "the user has already had their chance" —
    for requirements that had never been asked.  Live on 2026-10-05 that
    silenced case form factor, maximum card length and CPU model while the
    model happily asked about price instead.
    """

    def _requirement(self, key, label, *, asked=False, satisfied=False):
        r = Requirement(key=key, label=label, question_asked=asked)
        if satisfied:
            r.status = RequirementStatus.STATED
            r.value = 1
        return r

    def _established_block(self, prompt: str) -> str:
        """Slice just the established section.

        "Still to ask" sits *between* "Already established" and
        "Ask about ONLY", so cutting at the latter would wrongly include it.
        """
        block = prompt.split("Already established", 1)[1]
        for stopper in ("Still to ask", "Ask about ONLY"):
            if stopper in block:
                block = block.split(stopper, 1)[0]
        return block

    def test_beyond_cap_goes_to_still_to_ask_not_established(self):
        s = _session()
        beyond = self._requirement("length_mm", "Maximum card length")
        s.requirements.append(beyond)
        # Only one slot, already used by something else.
        pending = [self._requirement("form_factor", "Case form factor")]

        prompt = generate_followup(s, pending)
        # It must NOT be presented as already-established.
        assert "Maximum card length" not in self._established_block(prompt)
        assert "Still to ask" in prompt
        assert "Maximum card length" in prompt

    def test_asked_requirement_is_established(self):
        """Asked-and-unanswered is the user's choice — asking again is nagging."""
        s = _session()
        s.requirements.append(self._requirement(
            "psu_wattage", "Power supply wattage", asked=True))
        prompt = generate_followup(s, pending=[])
        assert "Power supply wattage" in self._established_block(prompt)

    def test_pending_goes_to_the_ask_block(self):
        s = _session()
        pending = self._requirement("form_factor", "Case form factor")
        prompt = generate_followup(s, [pending])
        ask_block = prompt.split("Ask about ONLY these this turn:")[1]
        assert "Case form factor" in ask_block
        assert "Case form factor" not in self._established_block(prompt)


class TestRecordAnswerDoesNotCorruptRecord:
    def test_unanswered_keeps_unknown_status(self):
        """Unanswered != declined.  ``REJECTED`` satisfies a hard requirement."""
        s = _session()
        req = Requirement(key="k", label="K", question_asked=True)
        s.requirements.append(req)
        ShoppingExtractor.record_answer(s, "no idea", {})
        assert req.status is RequirementStatus.UNKNOWN
        assert req.note == ""

    def test_answered_becomes_confirmed(self):
        s = _session()
        req = Requirement(key="psu_wattage", label="PSU", question_asked=True)
        s.requirements.append(req)
        ShoppingExtractor.record_answer(
            s, "450 watts",
            {"requirements": [{"key": "psu_wattage", "value": 450}]})
        assert req.status is RequirementStatus.CONFIRMED

    def test_question_asked_alone_prevents_a_reask(self):
        """The actual loop guard — the status rewrite was never needed."""
        s = _session()
        req = Requirement(key="k", label="K", question_asked=True)
        s.requirements.append(req)
        ShoppingExtractor.record_answer(s, "no idea", {})
        assert req not in s.get_unanswered()

    def test_never_writes_a_rejection_note(self):
        """No requirement should ever carry the old bogus note."""
        s = _session()
        req = Requirement(key="k", label="K", question_asked=True)
        s.requirements.append(req)
        ShoppingExtractor.record_answer(s, "no idea", {})
        assert "asked but not answered" not in req.note


class TestNoReaskLoop:
    """End-to-end shape of the bug: many turns, one CPU question.

    These drive ``merge_into_session`` then ``record_answer``, in the order
    the coordinator actually calls them.  ``merge_into_session`` is what
    writes the value; ``record_answer`` only sets the status.  Omitting the
    merge is what let this suite "pass" against the broken code.
    """

    def test_answered_requirement_drops_out_of_pending(self):
        s = _session()
        cpu = Requirement(key="cpu_model", label="CPU model",
                          criticality=Criticality.SOFT)
        s.requirements.append(cpu)
        extraction = {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"}]}

        # Turn 1: asked.
        assert cpu in s.get_unanswered()
        cpu.question_asked = True

        # Turn 2: user answers -> merge writes the value, then record confirms.
        s = ShoppingExtractor.merge_into_session(s, extraction)
        ShoppingExtractor.record_answer(s, "My cpu is i7-11700K", extraction)

        cpu = s.find_requirement("cpu_model")
        assert cpu.value == "i7-11700K"
        assert cpu.status is RequirementStatus.CONFIRMED

        # Turn 3: must not be asked again, and the prompt must show the answer.
        assert cpu not in s.get_unanswered()
        prompt = generate_followup(s, s.get_unanswered())
        assert "i7-11700K" in prompt

    def test_two_answered_requirements_stay_answered(self):
        s = _session()
        s.requirements.append(Requirement(key="cpu_model", label="CPU model"))
        s.requirements.append(Requirement(key="case_size", label="Case size"))
        for r in s.requirements:
            r.question_asked = True
        extraction = {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"},
            {"key": "case_size", "label": "Case size", "value": "short"},
        ]}

        s = ShoppingExtractor.merge_into_session(s, extraction)
        ShoppingExtractor.record_answer(s, "i7 and a short case", extraction)

        assert s.get_unanswered() == []
        prompt = generate_followup(s, [])
        assert "i7-11700K" in prompt and "short" in prompt

    def test_answer_is_not_silently_discarded_on_a_reasked_requirement(self):
        """The exact live loop: a requirement already marked REJECTED.

        ``merge_into_session`` only writes a value on an UNKNOWN -> STATED
        upgrade, so a requirement that had been poisoned to REJECTED dropped
        every subsequent answer on the floor -- which is what made the loop
        self-sustaining.  Now that ``record_answer`` no longer writes
        REJECTED, an answer must survive a second turn.
        """
        s = _session()
        cpu = Requirement(key="cpu_model", label="CPU model",
                          question_asked=True)
        s.requirements.append(cpu)
        extraction = {"requirements": [
            {"key": "cpu_model", "label": "CPU model", "value": "i7-11700K"}]}

        # Turn 2: an unparseable answer leaves it REJECTED (not our fix).
        ShoppingExtractor.record_answer(s, "hmm", {})
        assert cpu.status is RequirementStatus.UNKNOWN

        # Turn 3: a parseable answer must still land.
        s = ShoppingExtractor.merge_into_session(s, extraction)
        ShoppingExtractor.record_answer(s, "My cpu is i7-11700K", extraction)
        cpu = s.find_requirement("cpu_model")
        assert cpu.value == "i7-11700K"
        assert cpu not in s.get_unanswered()