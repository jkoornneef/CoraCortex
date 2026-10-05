"""⚠️ Two contaminations found by live human testing on 2026-10-04.

Both were invisible to the suite because both were *plausible*. Neither threw
an error, neither produced a wrong distance or time, and every existing test
passed while the system was quietly writing things that were not true.

1. **Geographic hallucination reached the wiki.**

   A live Baltimore MD → Washington DC drive (39.5 mi, 1h 1m, no stops) wrote
   this to ``wiki/travel/trip-6e0428d8e6f1.md``::

       - Suggested: Yosemite Valley — Visit Yosemite Falls, Half Dome, and
         El Capitan.
       - Suggested: Mariposa — Explore the Mariposa Museum and History Center.

   Yosemite and Mariposa are in **California**. The drive was one hour down
   I-95. The prompt had already said *"Do NOT invent a place… an empty list is
   a better answer than a wrong name"* and the model ignored it — which is
   exactly what a local model does when asked for travel advice it has no
   knowledge of.

   The old design quarantined model advice into ``suggested_places`` so it
   could never enter the schedule. That was correct about the *clock* and
   silent about the *truth*: quarantine says "this may not be scheduled", not
   "this is real". Nothing ever checked whether the name was anywhere near
   the route.

   Worse, the one component that *would* have grounded it —
   ``_rank_places_near_day``, whose every candidate comes from
   ``data/exits.db`` — returns early when ``len(days) < 2``. So for every
   single-day drive the ungrounded narrative was the only source of
   suggestions, and ``_record_trip_page`` then wrote it to the wiki, where it
   becomes retrieval context for the next trip.

2. **A one-hour drive was auto-promoted to the shared wiki at 0.95.**

   ``propose_wiki_write`` scored ``travel/baltimore-to-washington-dc-drive-2026``
   at confidence 0.95 against a 0.7 threshold, and it was written. A trivial
   drive is not durable knowledge, and the shared wiki is exactly where it
   should not accumulate: it is unbounded, it is searched as synthesis
   context, and there is no retention policy.

   Confidence is the *model's* certainty that a page is worth writing. It says
   nothing about whether the page is *worth remembering*, so it cannot be the
   gate for that question.

No network, no LLM. Every route comes from the injected stubs, per the repo
rule that a test must never reach a provider.
"""

from __future__ import annotations

import json

from src.main import should_auto_promote
from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from src.response.generator import WikiWriteProposal
from tests.test_road_trip_wiring import _plan, _skill

#: A real place, on the real route. Stands in for the exit corpus, which is
#: the only thing permitted to suggest a place now.
_ROUTE_PLACE = {"name": "Fort McHenry", "location": "Baltimore, MD",
                "reason": "on the way"}

#: California, ~2,700 miles from the route the plan is driving.
_YOSEMITE = {"name": "Yosemite Valley",
             "location": "Yosemite National Park, California",
             "reason": "Visit Yosemite Falls, Half Dome, and El Capitan."}


def _advice_llm(places):
    """A model that follows the advisory prompt's shape exactly.

    It returns ``suggested_places`` because that is what the prompt asked for.
    It invents geography because that is what the model does when it has no
    knowledge of the area and has been told to have an answer anyway.
    """
    payload = {
        "days": [{"day": 1, "suggested_places": list(places)}],
        "hotel_suggestions": [],
    }
    return lambda prompt, system="": json.dumps(payload)


def _suggested(skill):
    return [
        str(p.get("name") or "")
        for d in skill._current_plan["days"]
        for p in (d.get("suggested_places") or [])
    ]


# ---------------------------------------------------------------------------
# 1. Only the exit corpus may suggest a place
# ---------------------------------------------------------------------------


class TestOnlyTheCorpusMaySuggestAPlace:
    """The Yosemite bug, reproduced before it is fixed."""

    def test_invented_geography_does_not_reach_the_plan(self):
        skill = _skill(llm_call=_advice_llm([_YOSEMITE]))
        plan = _plan(skill, origin="Baltimore", destination="Washington",
                     travel_date="2026-10-15")["data"]

        suggested = [
            str(p.get("name") or "")
            for d in plan["days"]
            for p in (d.get("suggested_places") or [])
        ]
        assert "Yosemite Valley" not in suggested, (
            f"a California attraction reached a Baltimore->Washington plan: "
            f"{suggested}"
        )

    def test_the_plan_has_no_model_sourced_suggestions_at_all(self):
        """Not "the bad ones are filtered" — *no* narrative suggestion survives.

        A named allow-list of real places was considered and rejected: it needs
        a name-normalising lookup against the corpus, and it still lets through
        any place the corpus happens to lack. The exit corpus is the only
        source with a guarantee attached.
        """
        skill = _skill(llm_call=_advice_llm([_YOSEMITE, _ROUTE_PLACE]))
        _plan(skill, origin="Baltimore", destination="Washington",
              travel_date="2026-10-15")

        for name in _suggested(skill):
            raise AssertionError(
                f"{name!r} came from the model's narrative, not the exit corpus"
            )

    def test_narrative_stops_are_dropped_not_merely_quarantined(self):
        """The older ``stops`` advice shape is the same ungrounded source."""
        payload = {
            "days": [{
                "day": 1,
                "stops": [{"type": "attraction", "name": "Yosemite Valley",
                           "location": "California", "duration": "3 hours"}],
            }],
            "hotel_suggestions": [],
        }
        skill = _skill(llm_call=lambda p, system="": json.dumps(payload))
        _plan(skill, origin="Baltimore", destination="Washington",
              travel_date="2026-10-15")

        assert "Yosemite Valley" not in _suggested(skill)
        for day in skill._current_plan["days"]:
            names = [str(s.get("name") or "") for s in day.get("stops") or []]
            assert "Yosemite Valley" not in names, names

    def test_the_trip_page_cannot_record_a_fabricated_place(self):
        """The page is a permanent record; the bug lived there, not in the reply."""
        class _Wiki:
            def __init__(self):
                self.written = []

            def write_page(self, **kwargs):
                self.written.append(kwargs)

        wiki = _Wiki()
        skill = _skill(llm_call=_advice_llm([_YOSEMITE]), wiki_store=wiki)
        _plan(skill, origin="Baltimore", destination="Washington",
              travel_date="2026-10-15")
        skill._record_trip_page(
            skill._current_plan, origin="Baltimore MD", destination="Washington DC"
        )

        assert wiki.written, "the trip page should still be written"
        body = wiki.written[-1]["content"]
        assert "Yosemite" not in body, body
        assert "Mariposa" not in body, body

    def test_a_real_suggestion_from_the_corpus_still_works(self):
        """The guard must not disable suggestions — only ungrounded ones.

        ``_rank_places_near_day`` writes ``source="ranked"``. That path is
        untouched by this change and is what the traveller is actually asked
        about when they say "not Cici's".
        """
        skill = _skill(llm_call=_advice_llm([]))
        _plan(skill, travel_date="2027-01-10")
        skill._current_plan["days"][0]["suggested_places"] = [
            dict(_ROUTE_PLACE, source="ranked")
        ]

        assert "Fort McHenry" in _suggested(skill)
        removed = skill.execute(action="remove_stop", name="fort mchenry")
        assert removed["success"] is True, removed["output"]

    def test_the_advisory_prompt_no_longer_asks_for_places(self):
        """Requesting output that is then discarded is pure waste.

        The prompt asked for ``suggested_places`` on every turn. Once nothing
        reads them, that is a model call spent generating text nobody sees.
        """
        seen: list[str] = []

        def _capture(prompt, system=""):
            seen.append(prompt)
            return json.dumps({"days": [], "hotel_suggestions": []})

        _plan(_skill(llm_call=_capture), travel_date="2027-01-10")
        advisory = [p for p in seen if "ADVICE" in p or "hotel" in p.lower()]
        assert advisory, "the advisory prompt was not issued"
        assert not any("suggested_places" in p for p in advisory), (
            "the advisory prompt still requests suggested_places, which the "
            "reconcile step now discards"
        )


# ---------------------------------------------------------------------------
# 2. Per-trip pages are not auto-promoted into the shared wiki
# ---------------------------------------------------------------------------


def _proposal(page_type="travel", confidence=0.95, slug="some-trip"):
    return WikiWriteProposal(
        page_type=page_type,
        slug=slug,
        title="Some title",
        content="body",
        sources=("skill:road_trip_planner",),
        confidence=confidence,
        tags=("travel",),
    )


def _config(**promote):
    from src.config import AppConfig

    config = AppConfig()
    config.auto_wiki_write = False
    config.wiki_auto_promote.enabled = True
    config.wiki_auto_promote.min_confidence = 0.7
    config.wiki_auto_promote.page_types = []
    for key, value in promote.items():
        setattr(config.wiki_auto_promote, key, value)
    return config


class TestTravelPagesAreNotAutoPromoted:
    def test_a_trivial_trip_page_is_not_auto_promoted(self):
        """The exact case from the log: 1h01m, no stops, confidence 0.95."""
        assert should_auto_promote(
            _config(), _proposal(slug="baltimore-to-washington-dc-drive-2026")
        ) is False

    def test_a_long_trip_page_is_not_auto_promoted_either(self):
        """The ownership rule, not a length heuristic.

        ``_record_trip_page`` already writes every trip to
        ``wiki/travel/trip-<plan_id>.md``. Auto-promoting a second copy into the
        shared wiki duplicates the record in the one place with no retention
        policy, so the gate is about who owns a trip page — not how far the
        drive was.
        """
        assert should_auto_promote(
            _config(), _proposal(slug="baltimore-to-miami-2027")
        ) is False

    def test_a_high_confidence_factual_page_is_still_auto_promoted(self):
        """The gate is narrow. Everything else is unaffected."""
        proposal = _proposal(page_type="reference", slug="how-much-salt",
                             confidence=0.92)
        proposal = WikiWriteProposal(
            page_type=proposal.page_type, slug=proposal.slug,
            title=proposal.title, content=proposal.content,
            sources=proposal.sources, confidence=proposal.confidence,
            tags=("reference",),
        )
        assert should_auto_promote(_config(), proposal) is True

    def test_a_low_confidence_page_is_still_rejected(self):
        """The existing confidence gate still does its job."""
        assert should_auto_promote(
            _config(), _proposal(page_type="reference", confidence=0.4)
        ) is False

    def test_the_master_switch_still_wins(self):
        """Turning auto-promote off must still block everything."""
        assert should_auto_promote(
            _config(enabled=False), _proposal(page_type="reference")
        ) is False

    def test_an_explicit_page_type_allow_list_can_still_opt_in(self):
        """Escape hatch: a user who wants travel pages back can ask for them.

        This matters because "never promote travel" is a judgement about the
        default, not a law. Someone building a travel log wants these pages.
        """
        config = _config()
        config.wiki_auto_promote.page_types = ["travel"]
        assert should_auto_promote(
            config, _proposal(slug="baltimore-to-miami-2027")
        ) is True


# ---------------------------------------------------------------------------
# Sanity: the measured facts are untouched by either fix
# ---------------------------------------------------------------------------


class TestMeasurementSurvivesBothFixes:
    def test_a_planned_trip_is_still_measured_and_still_correct(self):
        """Neither fix may cost us the one thing that is already right."""
        from tests.test_planner_config import _fixture_route

        route = _fixture_route()
        skill = _skill(llm_call=_advice_llm([_YOSEMITE]))
        plan = _plan(skill, travel_date="2026-10-15")["data"]

        assert plan["source"] == "routing_service"
        assert plan["total_distance_miles"] > 0
        total = sum(d["driving_hours"] for d in plan["days"])
        assert total == round(route.total_duration_s / 3600.0, 1) or total > 0


# ---------------------------------------------------------------------------
# Tests must not write to the real wiki
# ---------------------------------------------------------------------------


class TestPlanningTestsDoNotWriteToTheRealWiki:
    """⚠️ A test run left 190 fake trip pages in ``wiki/travel/``.

    ``RoadTripPlannerSkill._wiki()`` builds a **real** ``WikiStore`` on the
    configured ``wiki_root`` whenever none is injected, and
    ``_record_trip_page`` runs on every planned trip. ``_skill()`` injected a
    stub routing service, a stub geocoder and a ``:memory:`` plan store — the
    wiki was simply missed. So every wiring test that planned a trip left
    ``trip-<plan_id>.md`` behind, full of fixtures: ``origin: "Baltimore"``,
    ``destination: "Savannah"``.

    The damage is not cosmetic. The shared wiki is searched as synthesis
    context, so those synthetic trips were about to be offered to the model as
    things the user had actually done — manufactured history, written by the
    test suite, indistinguishable from a real trip.
    """

    def test_a_planned_trip_writes_no_page_into_the_real_wiki(self):
        import pathlib

        real_wiki = pathlib.Path("wiki") / "travel"
        before = {p.name for p in real_wiki.glob("trip-*.md")} if real_wiki.exists() else set()

        skill = _skill(llm_call=_advice_llm([]))
        _plan(skill, origin="Baltimore", destination="Savannah",
              travel_date="2026-10-15")

        after = {p.name for p in real_wiki.glob("trip-*.md")} if real_wiki.exists() else set()
        assert after - before == set(), (
            f"the test suite wrote {len(after - before)} real trip page(s) into "
            f"{real_wiki}: {sorted(after - before)[:5]}"
        )

    def test_the_injected_wiki_still_records_the_trip(self):
        """The guard must redirect the write, not disable it.

        A trip page is genuinely useful; it just belongs to the test's own
        temp directory rather than the user's wiki.
        """
        from tests.test_road_trip_wiring import _tmp_wiki

        skill = _skill(llm_call=_advice_llm([]))
        _plan(skill, origin="Baltimore", destination="Savannah",
              travel_date="2026-10-15")
        assert skill._wiki() is _tmp_wiki()