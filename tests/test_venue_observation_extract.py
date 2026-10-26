"""Phase 2 Tier 0+1: observations are extracted, and they stay evidence.

Three invariants hold the design together, each with a test below:

1. **Presence never becomes preference.** A recorded observation must not be
   able to reach an exclusion input. That is structural (callers pass
   `_preference_guidance()` to the filter and join `_observed_guidance()` into
   prompts only) *and* phrasical (observation lines carry no negation cue), so
   both layers are asserted: the guidance lists stay separate, and a round
   trip through `exclusions_from_preferences` yields nothing even when the
   observed venue sits in the corpus.

2. **Evidence classes do not overclaim.** An ingested document may be a
   future itinerary — the extractor cannot date it — so Tier 1 records
   `mentioned`, never `visited`. Only our own plans, whose dates we know,
   upgrade to `visited`/`planned` (Tier 0).

3. **The shadow queue is self-clearing.** Drain claims a bounded batch and
   deletes rows as it processes them; a repeat drain is a no-op, a crash
   recovers via stale-row reclaim, and no path re-reads the corpus.
"""

from __future__ import annotations

import pathlib
import tempfile
from datetime import date, timedelta

from src.ingestion.venue_extract import (
    drain,
    enqueue_document,
    extract_venue_mentions,
)
from src.llm.trip_plan import PlanStop, StopKind, TripPlan, TripPlanStore
from src.plugins.skills.trip_memory import (
    exclusions_from_preferences,
    harvest_plan_observations,
    read_preferences,
    read_venue_observations,
    record_venue_observation,
    venue_observation_lines,
    venue_from_label,
)
from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from src.stores.extract_queue import ExtractQueue
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting

CRUISE_LINE = (
    "Chili's Grill & Bar, 3220 Fashion Center Blvd, Newark, DE 19702, "
    "United States"
)


def _wiki(tmp_path):
    return WikiStore(tmp_path / "wiki")


def _skill(tmp_path, **kwargs):
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", TripPlanStore(":memory:"))
    kwargs.setdefault("wiki_store", _wiki(tmp_path))
    return RoadTripPlannerSkill(**kwargs)


def _plan_with_meals(*, end_date: str, plan_id: str = "plan-t1") -> TripPlan:
    from src.llm.trip_plan import PlanDay

    plan = TripPlan(plan_id=plan_id, trip_id="trip-t1", name="test trip")
    day = PlanDay(day_index=0, date=end_date)
    day.stops = [
        PlanStop(
            stop_id="m1", kind=StopKind.MEAL, offset_s=3600,
            label="Lunch at 12:00 — Chili's Grill & Bar — exit 42",
            meal="lunch",
        ),
        PlanStop(
            stop_id="m2", kind=StopKind.MEAL, offset_s=7200,
            label="Dinner at 18:30 — Texas Roadhouse — exit 55",
            meal="dinner",
        ),
        PlanStop(stop_id="r1", kind=StopKind.REST, offset_s=5000,
                 label="Break at 13:00"),
    ]
    plan.days = [day]
    return plan


# ---------------------------------------------------------------------------
# Tier 1 — the extractor
# ---------------------------------------------------------------------------

class TestTier1Extraction:

    def test_real_travel_document_yields_real_venues(self):
        # The shape this whole pipeline exists for: an OneNote driving plan
        # carrying full street addresses for the trip's meals.
        names = {m["name"] for m in extract_venue_mentions(
            "Stop was here: " + CRUISE_LINE + "\n"
            "Texas Roadhouse, 109 Cybernetics Way, Yorktown, VA 23693, US"
        )}
        assert "Chili's Grill & Bar" in names
        assert "Texas Roadhouse" in names

    def test_meal_verb_pattern_and_its_noise_boundaries(self):
        assert [m["name"] for m in extract_venue_mentions(
            "Let's meet at Franks Pub for dinner tonight"
        )] == ["Franks Pub"]
        for noise in (
            "dinner at 6:30 sharp",      # a time
            "meet at Friday",            # a weekday
            "lunch at theairport restaurant",  # no capitalised name
            "nothing relevant here at all",
        ):
            assert extract_venue_mentions(noise) == [], noise

    def test_food_category_from_address_name_signals(self):
        mentions = {m["name"]: m for m in extract_venue_mentions(
            CRUISE_LINE + "\nSome Store, 12 King St W, Toronto, ON M5H 1J9"
        )}
        assert mentions["Chili's Grill & Bar"]["category"] == "food"
        assert mentions["Some Store"]["category"] == "place"

    def test_same_venue_twice_in_one_document_counts_once(self):
        text = CRUISE_LINE + "\n" + CRUISE_LINE
        assert len(extract_venue_mentions(text)) == 1


# ---------------------------------------------------------------------------
# The observation page
# ---------------------------------------------------------------------------

class TestObservationPage:

    def test_sources_dedupe_so_re_drains_inflate_nothing(self, tmp_path):
        wiki = _wiki(tmp_path)
        assert record_venue_observation(
            wiki, name="Chili's", source="file:a.md",
        )
        assert record_venue_observation(
            wiki, name="Chili's", source="file:a.md",
        )
        records = read_venue_observations(wiki)
        assert len(records) == 1
        assert records[0]["count"] == 1

    def test_distinct_sources_accumulate_count(self, tmp_path):
        wiki = _wiki(tmp_path)
        for source in ("file:a.md", "file:b.md", "plan:p1"):
            record_venue_observation(wiki, name="Texas Roadhouse", source=source)
        assert read_venue_observations(wiki)[0]["count"] == 3

    def test_evidence_only_ever_upgrades(self, tmp_path):
        # planned (future plan) then mentioned (document) then visited
        # (past plan): strongest wins, and a later weaker sighting never
        # demotes a real visit.
        wiki = _wiki(tmp_path)
        record_venue_observation(
            wiki, name="Chili's", source="plan:p1", evidence="planned",
        )
        record_venue_observation(
            wiki, name="Chili's", source="file:a.md", evidence="mentioned",
        )
        record_venue_observation(
            wiki, name="Chili's", source="plan:p0", evidence="visited",
        )
        record_venue_observation(
            wiki, name="Chili's", source="plan:p2", evidence="planned",
        )
        assert read_venue_observations(wiki)[0]["evidence"] == "visited"

    def test_the_page_is_the_only_store_and_the_preferences_page_is_untouched(
        self, tmp_path,
    ):
        # The structural safety property: observations live on their own
        # page, so a preference read cannot accidentally consume them.
        wiki = _wiki(tmp_path)
        record_venue_observation(wiki, name="Chili's", source="file:a.md")
        assert read_preferences(wiki) == []
        assert venue_observation_lines(wiki)


# ---------------------------------------------------------------------------
# The invariant: observation lines can never exclude anything
# ---------------------------------------------------------------------------

class TestObservationsNeverExclude:

    def test_observation_lines_carry_no_negation_cue(self, tmp_path):
        # Belt-and-braces layer: even if a caller passed these lines to the
        # prose filter, no line could match — there is no negation hint in
        # any evidence phrasing. One venue per evidence tier, since records
        # dedupe by name (a second sighting of the same venue upgrades the
        # first rather than adding a line).
        wiki = _wiki(tmp_path)
        for evidence, name in (
            ("mentioned", "Frank's Tavern"),
            ("planned", "Corner Bistro"),
            ("visited", "Cici's Pizza"),
        ):
            record_venue_observation(
                wiki, name=name, source=f"s:{evidence}", evidence=evidence,
            )
        lines = venue_observation_lines(wiki)
        assert len(lines) == 3
        assert exclusions_from_preferences(
            lines, ["Frank's Tavern", "Corner Bistro", "Cici's Pizza"],
        ) == set()

    def test_stated_guidance_and_observed_guidance_are_separate_lists(
        self, tmp_path,
    ):
        # The structural layer at the road-trip call site: the exclusion path
        # receives _preference_guidance(); observations only ever ride the
        # prompt via _observed_guidance().
        skill = _skill(tmp_path)
        record_venue_observation(
            skill._wiki(), name="Cici's Pizza", source="file:a.md",
        )
        assert skill._observed_guidance()
        assert not skill._preference_guidance()
        # And merging them still excludes nothing (no negation cue):
        merged = skill._preference_guidance() + skill._observed_guidance()
        assert exclusions_from_preferences(merged, ["Cici's Pizza"]) == set()

    def test_a_stated_dislike_still_excludes_alongside_observations(
        self, tmp_path,
    ):
        # The separation must not weaken the real filter: a stated dislike
        # keeps its full force while observations sit beside it. The prose
        # filter matches corpus names that appear *inside* the sentence, so
        # the corpus entry mirrors the name the traveller used.
        from src.plugins.skills.trip_memory import remember_venue_dislike

        skill = _skill(tmp_path)
        remember_venue_dislike(skill._wiki(), "Starbucks")
        record_venue_observation(
            skill._wiki(), name="Cici's Pizza", source="file:a.md",
        )
        stated = skill._preference_guidance()
        assert exclusions_from_preferences(
            stated, ["Starbucks", "Cici's Pizza"],
        ) == {"starbucks"}


# ---------------------------------------------------------------------------
# Tier 0 — plan harvest
# ---------------------------------------------------------------------------

class TestTier0PlanHarvest:

    def test_meal_venues_harvested_and_rest_stops_ignored(self, tmp_path):
        wiki = _wiki(tmp_path)
        plan = _plan_with_meals(
            end_date=(date.today() + timedelta(days=30)).isoformat(),
        )
        assert harvest_plan_observations(wiki, plan) == 2
        names = {r["name"] for r in read_venue_observations(wiki)}
        assert names == {"Chili's Grill & Bar", "Texas Roadhouse"}
        assert all(
            r["evidence"] == "planned" for r in read_venue_observations(wiki)
        )

    def test_a_past_plan_records_visited(self, tmp_path):
        wiki = _wiki(tmp_path)
        plan = _plan_with_meals(
            end_date=(date.today() - timedelta(days=30)).isoformat(),
        )
        harvest_plan_observations(wiki, plan)
        assert {r["evidence"] for r in read_venue_observations(wiki)} == {"visited"}

    def test_re_harvesting_the_same_plan_changes_nothing(self, tmp_path):
        wiki = _wiki(tmp_path)
        plan = _plan_with_meals(
            end_date=(date.today() - timedelta(days=30)).isoformat(),
        )
        harvest_plan_observations(wiki, plan)
        harvest_plan_observations(wiki, plan)
        records = read_venue_observations(wiki)
        assert len(records) == 2
        assert all(r["count"] == 1 for r in records)

    def test_a_plan_without_dates_never_claims_a_visit(self, tmp_path):
        wiki = _wiki(tmp_path)
        plan = _plan_with_meals(end_date="")
        harvest_plan_observations(wiki, plan)
        assert {r["evidence"] for r in read_venue_observations(wiki)} == {"planned"}

    def test_the_label_parser_has_one_implementation(self):
        label = "Lunch at 12:00 — Chili's Grill & Bar — exit 42 (5 min off highway)"
        assert venue_from_label(label) == "Chili's Grill & Bar"
        assert RoadTripPlannerSkill._venue_from_label(label) == "Chili's Grill & Bar"
        assert venue_from_label("Lunch at 12:00") == ""


# ---------------------------------------------------------------------------
# The drain — bounded, self-clearing, idempotent
# ---------------------------------------------------------------------------

class TestDrain:

    def _queue_with(self, *docs) -> ExtractQueue:
        queue = ExtractQueue(pathlib.Path(tempfile.mkdtemp()) / "q.db")
        for file_path, text in docs:
            assert enqueue_document(
                queue, content=text, content_hash=f"h:{file_path}",
                doc_metadata={"file_path": file_path, "file_name": "x",
                              "source_type": "notes", "file_type": "md"},
            )
        return queue

    def test_drain_clears_the_shadow_and_writes_observations(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = self._queue_with(
            ("a.md", "Dinner at Frank's Tavern after the show"),
            ("b.md", "just prose with nothing extractable in it at all"),
        )
        counts = drain(queue, wiki, max_docs=10)
        assert counts["claimed"] == 2
        assert counts["extracted"] == 2
        assert counts["observations"] == 1
        assert counts["failed"] == 0
        # Shadow cleared: a second drain has nothing to do.
        assert drain(queue, wiki, max_docs=10)["claimed"] == 0
        records = read_venue_observations(wiki)
        assert [r["name"] for r in records] == ["Frank's Tavern"]
        # Documents are date-less: evidence stays at the honest tier.
        assert records[0]["evidence"] == "mentioned"
        assert records[0]["sources"] == ["file:a.md"]

    def test_batch_size_bounds_one_run(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = self._queue_with(
            *[(f"{i}.md", f"Dinner at Venue {i} tonight") for i in range(5)],
        )
        first = drain(queue, wiki, max_docs=2)
        assert first["claimed"] == 2
        assert queue.depth()["pending"] == 3, "remainder waits for the next run"
        drain(queue, wiki, max_docs=10)
        assert queue.depth() == {"pending": 0, "processing": 0}

    def test_a_crashed_run_comes_back(self, tmp_path):
        wiki = _wiki(tmp_path)
        queue = self._queue_with(("a.md", "Lunch at The Corner Bistro"))
        queue.claim_batch(1)  # simulate a run that died mid-processing
        with queue._lock:
            queue._conn.execute(
                "UPDATE extract_queue SET claimed_at='2000-01-01T00:00:00+00:00'"
            )
            queue._conn.commit()
        counts = drain(queue, wiki, max_docs=10)
        assert counts["extracted"] == 1
        assert read_venue_observations(wiki)

    def test_enqueue_is_idempotent_and_never_raises(self, tmp_path):
        queue = self._queue_with(("a.md", "text one"))
        assert not enqueue_document(
            queue, content="text one", content_hash="h:a.md",
            doc_metadata={"file_path": "a.md"},
        ), "same hash must not re-queue"
        # Missing queue / missing hash: quiet no, never an ingest failure.
        assert enqueue_document(
            None, content="x", content_hash="h", doc_metadata={},
        ) is False
        assert enqueue_document(
            queue, content="x", content_hash="", doc_metadata={},
        ) is False


# ---------------------------------------------------------------------------
# Read-side wiring: prompts see observations, filters never do
# ---------------------------------------------------------------------------

class TestGeneralQueryContext:

    def test_both_blocks_reach_the_synthesis_context(self, tmp_path):
        import types

        import src.main as m

        wiki = _wiki(tmp_path)
        from src.plugins.skills.trip_memory import remember_venue_like

        remember_venue_like(wiki, "Texas Roadhouse", meal="dinner")
        record_venue_observation(wiki, name="Chili's", source="file:a.md")

        class _Mem:
            def context_block(self):
                return "memory: base"

        app = types.SimpleNamespace(memory_store=_Mem(), wiki_store=wiki)
        out = m.PersonalAssistant._synthesis_context_block(app)
        assert "Known venue preferences" in out
        assert "Likes Texas Roadhouse for dinner" in out
        assert "Venues appearing in the user's own documents" in out
        assert "Chili's" in out
        # The observation block is framed as presence, never endorsement:
        assert "presence, not a stated preference" in out

    def test_no_wiki_degrades_to_plain_memory(self, tmp_path):
        import types

        import src.main as m

        class _Mem:
            def context_block(self):
                return "memory: base"

        app = types.SimpleNamespace(memory_store=_Mem(), wiki_store=None)
        assert m.PersonalAssistant._synthesis_context_block(app) == "memory: base"
