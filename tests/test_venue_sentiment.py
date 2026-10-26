"""Tier 2: sentiment over what Tier 1 flagged — span-verified, budget-bounded.

The invariants these tests exist for:

1. **A hallucinated venue cannot survive.** Every opinion is checked as a
   verbatim span of the source document before it can be recorded (the
   ``apply_ranking`` membership guarantee, restated for extraction); the
   record stores the DOCUMENT's spelling, not the model's.
2. **The LLM is never on a hot path and never unbounded.** Only flagged
   documents (Tier-1 mention + opinion cue *near* it) earn a call, at most
   ``llm_budget`` per drain run; an exhausted budget DEFERS the row to the
   front of the next run rather than dropping the pass or striking the
   document. No model wired → the row still finishes on Tier 1.
3. **Profile, never model.** The only LLM entry in the pipeline is bound to
   ``route_name="sensitive"`` — the personal-document lane registered in the
   closed vocabulary (local default, tools off).
4. **Opinion evidence stays guidance.** A recorded dislike blocks
   graduation (the only graduation action writes a LIKE) but still never
   reaches an exclusion input — the phrasing uses hint-free words, pinned
   by round-tripping the lines through ``exclusions_from_preferences``.
"""

from __future__ import annotations

import json
import pathlib
import tempfile

from src.ingestion.venue_extract import (
    DEFAULT_OPINION_BUDGET,
    build_opinion_prompt,
    drain,
    enqueue_document,
    needs_sentiment_pass,
    parse_opinions,
)
from src.llm.place_ranking import normalise_name
from src.plugins.skills.trip_memory import (
    GRADUATION_MIN_SOURCES,
    exclusions_from_preferences,
    graduation_candidates,
    read_venue_observations,
    record_venue_observation,
    venue_observation_lines,
)
from src.stores.extract_queue import ExtractQueue
from src.wiki import WikiStore

MENTION = {"name": "Chili's Grill & Bar", "category": "food", "pattern": "address"}

FLAGGED = (
    "We loved Chili's Grill & Bar, 3220 Fashion Center Blvd, Newark, "
    "DE 19702 — best ribs on the trip."
)
UNFLAGGED = "Chili's Grill & Bar, 3220 Fashion Center Blvd, Newark, DE 19702"


def _wiki(tmp_path):
    return WikiStore(tmp_path / "wiki")


def _queue_with(*docs) -> ExtractQueue:
    queue = ExtractQueue(pathlib.Path(tempfile.mkdtemp()) / "q.db")
    for file_path, text in docs:
        assert enqueue_document(
            queue, content=text, content_hash=f"h:{file_path}",
            doc_metadata={"file_path": file_path, "file_name": "x",
                          "source_type": "notes", "file_type": "md"},
        )
    return queue


# ---------------------------------------------------------------------------
# Flagging — when does Tier 2 run at all
# ---------------------------------------------------------------------------

class TestSentimentFlagging:

    def test_a_cue_next_to_a_mention_flags(self):
        assert needs_sentiment_pass(f"we loved {MENTION['name']} it", [MENTION])
        assert needs_sentiment_pass(FLAGGED, [MENTION])

    def test_a_plain_mention_does_not_flag(self):
        # The common case: an address in a table. No opinion anywhere —
        # flagging it would spend the whole budget on invoices and itineraries.
        assert not needs_sentiment_pass(UNFLAGGED, [MENTION])

    def test_a_distant_cue_does_not_flag(self):
        padding = "x " * 200
        text = f"we loved the view {padding}{MENTION['name']}"
        assert not needs_sentiment_pass(text, [MENTION])

    def test_no_mention_never_flags(self):
        # Tier 2 processes only what the funnel flags — anchorless documents
        # would make the model invent what to opine about.
        assert not needs_sentiment_pass("we loved everything about this", [])


# ---------------------------------------------------------------------------
# Span verification — the no-hallucination guarantee
# ---------------------------------------------------------------------------

class TestOpinionParsing:

    TEXT = "Dinner at Chili's Grill & Bar was amazing."

    def test_a_verbatim_span_survives_and_a_hallucination_does_not(self):
        response = json.dumps({"opinions": [
            {"venue": "Chili's Grill & Bar", "polarity": "like"},
            {"venue": "Joe's Diner", "polarity": "dislike"},  # not in the text
            {"venue": "the place", "polarity": "meh"},         # bad polarity
        ]})
        got = parse_opinions(response, self.TEXT)
        assert [o["name"] for o in got] == ["Chili's Grill & Bar"]
        assert got[0]["polarity"] == "like"

    def test_the_document_spelling_wins_over_the_models(self):
        # Same guarantee as apply_ranking: render the source's spelling, so
        # a capitalisation flourish never reaches the wiki as a second venue.
        text = "loved the place called chili's grill & bar."
        response = json.dumps({"opinions": [
            {"venue": "Chili's Grill & Bar", "polarity": "like"},
        ]})
        got = parse_opinions(response, text)
        assert got and got[0]["name"] == "chili's grill & bar"

    def test_malformed_responses_are_a_quiet_empty_answer(self):
        # Background advice: a model that returns prose must not crash the
        # drain or lose the Tier-1 records already written for the row.
        assert parse_opinions("certainly! they loved it", self.TEXT) == []
        assert parse_opinions("", self.TEXT) == []
        assert parse_opinions('{"opinions": "not a list"}', self.TEXT) == []

    def test_a_fenced_json_block_is_tolerated(self):
        response = (
            "```json\n" + json.dumps({"opinions": [
                {"venue": "Chili's Grill & Bar", "polarity": "like"},
            ]}) + "\n```"
        )
        assert parse_opinions(response, self.TEXT)

    def test_duplicate_spans_collapse(self):
        response = json.dumps({"opinions": [
            {"venue": "Chili's Grill & Bar", "polarity": "like"},
            {"venue": "chili's grill & bar", "polarity": "like"},
        ]})
        assert len(parse_opinions(response, self.TEXT)) == 1


# ---------------------------------------------------------------------------
# The drain — budget, deferral, no-model degradation
# ---------------------------------------------------------------------------

class _FakeLLM:
    def __init__(self, response=None, error=None):
        self.calls: list[tuple[str, str]] = []
        self.response = response or json.dumps({"opinions": [
            {"venue": "Chili's Grill & Bar", "polarity": "like"},
        ]})
        self.error = error

    def __call__(self, prompt, system=""):
        self.calls.append((prompt, system))
        if self.error is not None:
            raise self.error
        return self.response


class TestTheOpinionTier:

    def test_a_flagged_document_is_caller_and_records_polarity(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = _queue_with(("a.md", FLAGGED))
        llm = _FakeLLM()
        counts = drain(queue, wiki, llm=llm, llm_budget=5)
        assert counts["claimed"] == counts["extracted"] == 1
        assert len(llm.calls) == 1
        assert counts["opinions"] >= 1
        records = read_venue_observations(wiki)
        assert records[0]["polarity"] == "like"
        assert records[0]["sources"] == ["file:a.md"]

    def test_an_unflagged_document_never_reaches_the_model(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = _queue_with(("a.md", UNFLAGGED))
        llm = _FakeLLM()
        counts = drain(queue, wiki, llm=llm, llm_budget=5)
        assert llm.calls == []
        assert counts["extracted"] == 1
        # Tier 1 still recorded the mention, neutral.
        assert read_venue_observations(wiki)[0]["polarity"] == ""

    def test_an_exhausted_budget_defers_rather_than_dropping(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = _queue_with(("a.md", FLAGGED))
        llm = _FakeLLM()
        counts = drain(queue, wiki, llm=llm, llm_budget=0)
        assert counts["deferred"] == 1
        assert counts["extracted"] == 0
        assert llm.calls == []
        # The row survives for the next run — the pass is delayed, not lost.
        assert queue.depth()["pending"] == 1
        counts = drain(queue, wiki, llm=llm, llm_budget=5)
        assert counts["extracted"] == 1
        assert len(llm.calls) == 1

    def test_a_budget_deferral_does_not_burn_a_retry_strike(self, tmp_path):
        queue = _queue_with(("a.md", FLAGGED))
        wiki = _wiki(tmp_path)
        for _ in range(5):  # far beyond MAX_ATTEMPTS claims
            if queue.depth()["pending"]:
                drain(queue, wiki, llm=_FakeLLM(), llm_budget=0)
        # Deferred five times, still queued — a busy queue must not drop work.
        assert queue.depth()["pending"] == 1

    def test_no_model_wired_finishes_on_tier1(self, tmp_path):
        # llm=None (tests, an install without one): the row must not park
        # forever waiting for a model that may never be configured.
        wiki = _wiki(tmp_path)
        queue = _queue_with(("a.md", FLAGGED))
        counts = drain(queue, wiki)  # no llm
        assert counts["extracted"] == 1
        assert counts["deferred"] == 0
        assert queue.depth()["pending"] == 0
        assert read_venue_observations(wiki)[0]["polarity"] == ""

    def test_a_failing_model_call_is_a_retryable_failure(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = _queue_with(("a.md", FLAGGED))
        counts = drain(queue, wiki, llm=_FakeLLM(error=RuntimeError("down")),
                       llm_budget=5)
        assert counts["failed"] == 1
        # Not dropped: back to pending for the next run.
        assert queue.depth()["pending"] == 1

    def test_the_prompt_anchors_on_verbatim_document_text(self):
        prompt = build_opinion_prompt(UNFLAGGED, ["Chili's Grill & Bar"])
        assert UNFLAGGED[:100] in prompt
        assert "VERBATIM" in prompt
        assert "Chili's Grill & Bar" in prompt


# ---------------------------------------------------------------------------
# Read side — polarity is guidance, never a filter, and blocks graduation
# ---------------------------------------------------------------------------

class TestOpinionReadSide:

    def _polarised(self, tmp_path, polarity):
        wiki = tmp_path / f"w_{polarity}"
        store = WikiStore(wiki)
        for i in range(GRADUATION_MIN_SOURCES):
            record_venue_observation(
                store, name="Chili's Grill & Bar", source=f"file:{i}.md",
                polarity=polarity if i == 0 else "",
            )
        return store

    def test_first_opinion_wins_and_neutral_re_drains_never_clear_it(
        self, tmp_path,
    ):
        wiki = self._polarised(tmp_path, "dislike")
        # A later neutral re-drain (same or new source) must not erase it.
        record_venue_observation(wiki, name="Chili's Grill & Bar",
                                 source="file:99.md")
        assert read_venue_observations(wiki)[0]["polarity"] == "dislike"
        # And a contradicting opinion does not flip-flop the record either.
        record_venue_observation(wiki, name="Chili's Grill & Bar",
                                 source="file:98.md", polarity="like")
        assert read_venue_observations(wiki)[0]["polarity"] == "dislike"

    def test_a_documented_dislike_is_never_a_graduation_candidate(
        self, tmp_path,
    ):
        # The only graduation action writes a stated LIKE — offering one
        # for a documented dislike would invert the writer's own words.
        wiki = self._polarised(tmp_path, "dislike")
        assert graduation_candidates(wiki) == []

    def test_a_positive_observation_still_graduates(self, tmp_path):
        wiki = self._polarised(tmp_path, "like")
        assert graduation_candidates(wiki)

    def test_opinion_lines_use_words_the_prose_filter_cannot_misread(
        self, tmp_path,
    ):
        # Belt-and-braces: the guidance lines round-trip through the
        # exclusion prose filter with nothing extracted — "positive/negative
        # mention" contains none of its negation cues.
        for polarity in ("like", "dislike"):
            wiki = self._polarised(tmp_path, polarity)
            lines = venue_observation_lines(wiki)
            assert len(lines) == 1
            expected = "positive" if polarity == "like" else "negative"
            assert expected in lines[0]
            assert exclusions_from_preferences(
                lines, ["Chili's Grill & Bar"],
            ) == set()

    def test_the_observations_page_shows_the_opinion(self, tmp_path):
        wiki = self._polarised(tmp_path, "like")
        # The human-readable body carries it too, so the page is not
        # metadata-only for the person browsing the wiki.
        page = wiki.read_page("travel/venue-observations.md")
        assert "like opinion" in page.content


# ---------------------------------------------------------------------------
# The profile binding
# ---------------------------------------------------------------------------

class TestTheSensitiveProfileBinding:

    def test_the_task_llm_selects_the_sensitive_route(self):
        # The one rule from the user: profiles, never a direct model. The
        # bound helper must ask for the profile by name — the model behind
        # it is config's business.
        import types

        import src.main as m

        seen: dict = {}

        def _capture(prompt, system="", **kwargs):
            seen.update(kwargs)
            seen["prompt"] = prompt
            return "{}"

        app = types.SimpleNamespace(_orchestrator_llm_call=_capture)
        out = m.PersonalAssistant._venue_opinion_llm(app, "doc", system="sys")
        assert out == "{}"
        assert seen["route_name"] == "sensitive"

    def test_sensitive_is_in_the_closed_vocabulary(self):
        from src.config import AppConfig

        cfg = AppConfig()
        assert "sensitive" in cfg.model_routes

    def test_the_task_declares_its_llm_budget(self):
        # The budget lives in the task definition, not in code constants —
        # an operator throttles it by editing tasks/venue-extract.json.
        import inspect

        import src.main as m

        source = inspect.getsource(m.PersonalAssistant._ensure_venue_extract_task)
        assert "max_llm_calls" in source
        assert DEFAULT_OPINION_BUDGET >= 1
