"""Optional wiki proposal work must not delay the answer.

Measured live, 2026-10-04, Baltimore→Raleigh::

    21:19:47  Returned road_trip_planner's reply verbatim   <- the answer exists
    21:20:47  POST /v1/chat/completions 200 OK              <- 60 seconds later
    21:20:47  Wiki proposal raw LLM response: { ... }
    21:20:47  Wiki proposal skipped: ... per-event record   <- and discarded

Sixty seconds of GPU to produce a proposal the next line threw away. The badge
had already said **Done** at 21:19:47 and the reply was already rendered, so
from the user's side the app simply went quiet for a minute at 90% GPU.

The auto-promote block sat *after* both reply paths, so a finished answer
still paid for a summariser whose verdict was already known. Proposal work is
now detached from the response path, and the cheap gate still avoids known
no-op proposals.

## The invariant

**If the response is built, the turn is over.** Synchronous work after that
point is user-visible latency. A cheap local test decides whether a proposal
is even possible; it must never itself be a model call.

No network, no LLM.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from src.main import PersonalAssistant, proposal_is_pointless


# The real reply, as the code rendered it on 2026-10-04.
ROAD_TRIP_REPLY = """**Baltimore MD → Raleigh NC** — ~300.2 mi, ~6.21h driving

_Distances and times are measured from the road network; they exclude traffic and construction._

| Date | Leave | From | To | Drive | Arrive |
|---|---|---|---|---|---|
| 2026-10-15 | 08:00 | Baltimore | (overnight) | 6.0h (294 mi) | 14:30 |
| 2026-10-16 | 08:00 | (overnight) | Raleigh | 12m (7 mi) | 08:12 |

**Where to stay the first night near I-95 exit 51:**
- Home2 Suites by Hilton East Haven — 0.3 mi off the ramp
- Quality Inn East Haven — 0.3 mi off the ramp
- Tapestry Collection by Hilton — 0.3 mi off the ramp

Ask for the **details** to see every stop, with exact times, exits and distances."""


class TestAPerEventRecordIsNotWorthSummarising:
    def test_the_road_trip_reply_is_recognised_as_an_event(self):
        """The exact 60-second case from the log."""
        assert proposal_is_pointless(
            "Plan me a drive from Baltimore MD to Raleigh NC", ROAD_TRIP_REPLY
        ) is True

    def test_a_plain_schedule_is_recognised(self):
        reply = (
            "Distance: ~147 miles, driving ~3 hours. Departure: 8:00 AM, "
            "arrival 11:21 AM. Distances and times are measured from the "
            "road network."
        )
        assert proposal_is_pointless("plan baltimore to richmond", reply) is True

    def test_the_query_alone_does_not_trigger_it(self):
        """A road-network mention without schedule markers is not a schedule."""
        reply = (
            "The user's home is in Baltimore, per their profile. They prefer "
            "to travel by road and dislike flying whenever they can, which is "
            "a durable preference worth recording somewhere permanent."
        )
        assert proposal_is_pointless("where does the user live", reply) is False


class TestAsyncWikiPromotion:
    def test_proposal_work_does_not_block_its_caller(self):
        assistant = object.__new__(PersonalAssistant)
        started = threading.Event()
        finish = threading.Event()

        def propose(*args):
            started.set()
            assert finish.wait(timeout=2)
            raise ValueError("no durable conclusion")

        assistant.response_generator = SimpleNamespace(propose_wiki_write=propose)
        assistant._should_auto_promote = lambda proposal: False

        worker = assistant._schedule_auto_wiki_promotion(
            "question", "answer", [{"evidence_id": "source-1"}]
        )

        try:
            assert worker is not None
            assert worker.daemon
            assert started.wait(timeout=1)
            assert worker.is_alive()
        finally:
            finish.set()
            if worker is not None:
                worker.join(timeout=2)

        assert not worker.is_alive()

    def test_worker_exceptions_are_logged_and_contained(self, caplog):
        assistant = object.__new__(PersonalAssistant)

        def fail(*args):
            raise RuntimeError("proposal backend unavailable")

        assistant.response_generator = SimpleNamespace(propose_wiki_write=fail)
        assistant._should_auto_promote = lambda proposal: False

        worker = assistant._schedule_auto_wiki_promotion("q", "a", [{"evidence_id": "s"}])

        assert worker is not None
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert "Automatic wiki promotion failed" in caplog.text

    def test_gradio_turn_claims_and_clears_user_priority(self):
        assistant = object.__new__(PersonalAssistant)
        events = []

        class Lock:
            def claim_user_priority(self, task_id):
                events.append(("claim", task_id))

            def clear_user_priority(self):
                events.append(("clear",))

        class Service:
            def handle_message(self, **kwargs):
                events.append(("handle", kwargs["channel"]))
                return {"answer": "done"}

        assistant.llm_lock = Lock()
        assistant.conversation_service = Service()

        assert assistant.chat("hello", []) == "done"
        assert events == [
            ("claim", "chat:gradio"),
            ("handle", "gradio"),
            ("clear",),
        ]


class TestDurableFactsStillPropose:
    def test_a_substantive_factual_answer_is_proposed(self):
        reply = (
            "The drill at Costco on the January 12th receipt was $189.40 for a "
            "18V brushless kit, purchased with the Visa ending 4417. That is "
            "the third purchase that month above one hundred dollars."
        )
        assert proposal_is_pointless("how much was the drill", reply) is False

    def test_a_long_prose_answer_about_the_user_is_proposed(self):
        reply = (
            "The traveller has been avoiding Cici's Pizza since the Richmond "
            "trip, where the location closed permanently. They said it should "
            "apply to every trip rather than just that one weekend."
        )
        assert proposal_is_pointless("what does the user dislike", reply) is False


class TestShortAnswersAreNotWorthSummarising:
    def test_a_one_liner_is_skipped(self):
        assert proposal_is_pointless("what time is it", "It is 3:40 PM.") is True

    def test_the_length_threshold_is_deliberately_low(self):
        """A two-line factual answer is still worth a page."""
        reply = (
            "The tracking number for the book order is 1Z999AA10123456784, and "
            "it shipped on the 4th from the Portland distribution centre."
        )
        assert proposal_is_pointless("where is my book", reply) is False


class TestTheFilterNeverRaises:
    def test_empty_inputs_do_not_crash_and_still_propose(self):
        """Empty is *unknown*, not *short* — so it proposes.

        The safe default is deliberate: a wrongly-skipped proposal loses a page
        the user wanted, while a wasted one costs time they can see going.
        """
        assert proposal_is_pointless("", "") is False

    def test_a_none_query_does_not_raise(self):
        assert proposal_is_pointless(None, "x" * 200) is False  # type: ignore[arg-type]

    def test_a_none_response_does_not_raise(self):
        # ``None.split()`` would raise; the filter must survive it.
        assert proposal_is_pointless("a query", None) is False  # type: ignore[arg-type]

    def test_a_non_string_response_does_not_raise(self):
        assert proposal_is_pointless("q", {"not": "a string"}) is False  # type: ignore[arg-type]