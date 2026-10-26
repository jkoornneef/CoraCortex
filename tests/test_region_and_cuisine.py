"""Phase 3: region scoping and cuisine preferences.

The decisions these tests pin down, each with the failure it prevents:

1. **Region is scope, not decoration.** A tagged preference must apply in
   its region and be *entirely inert* elsewhere — neither excluded nor
   boosted (``split_venue_preferences(region=…)``), with the prose tier kept
   in lockstep via the ``(in …)`` suffix so the two can never disagree.
2. **The ``ca`` guard.** Country ISO code ``CA`` (Canada) and California's
   postal code are both ``ca``. A ``["California"]`` tag must not match a
   Canadian home context; the spelled-agreement rule plus
   ``locale_home_regions`` (which carries BOTH spellings of each configured
   region) is what makes that work — a bare code context would have leaked.
3. **Cuisine is a CLASS filter, matched on name/brand.** The corpus
   ``subtype`` column is empty (measured: 116,013 rows, one value), so the
   lexicon searches what the corpus actually has. Short tokens are pinned
   both ways: ``sub`` matches ``Joe's Subs`` and NOT ``Suburban Bistro``;
   ``pho`` matches ``Pho 88`` and NOT ``Photo Lab``.
4. **A bare cuisine word routes to the cuisine store.** ``"I don't like
   seafood"`` must not become a *venue* named "seafood"; ``"Joe's Seafood"``
   (multi-word) must not become a cuisine.
5. **Neither structured write wipes the other.** The preferences page's
   metadata is rewritten wholesale on every write, so remembering a venue
   must carry cuisine records through and vice versa.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.config import RoadTripPlannerConfig
from src.llm.place_ranking import (
    candidates_for,
    cuisine_for_term,
    cuisine_matches,
    cuisine_tokens,
    normalise_name,
    preference_bonus_s,
)
from src.llm.regions import (
    locale_home_regions,
    regions_apply,
    regions_expand,
)
from src.llm.trip_plan import TripPlanStore
from src.plugins.skills.road_trip_planner import (
    ACTION_CATALOG,
    RoadTripPlannerSkill,
)
from src.plugins.skills.trip_memory import (
    GRADUATION_DECLINED,
    GRADUATION_GRADUATED,
    GRADUATION_MIN_SOURCES,
    cuisine_graduation_candidates,
    exclusions_from_preferences,
    preference_line_applies,
    read_cuisine_graduations,
    read_cuisine_preferences,
    read_preferences,
    read_venue_preferences,
    remember_cuisine,
    remember_venue_dislike,
    remember_venue_like,
    record_venue_observation,
    set_cuisine_graduation_state,
    split_cuisine_preferences,
    split_venue_preferences,
    write_preferences,
)
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting
from tests.test_stay_wiring import FakeExit, FakeFoodPlace


def _wiki(tmp_path):
    return WikiStore(tmp_path / "wiki")


def _skill(tmp_path, **kwargs):
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", TripPlanStore(":memory:"))
    kwargs.setdefault("wiki_store", _wiki(tmp_path))
    return RoadTripPlannerSkill(**kwargs)


def _find(monkeypatch, skill, exits, **config):
    """Run the meal scorer over *exits*; returns the chosen venue dict."""
    import src.llm.route_places as route_places

    for key, value in config.items():
        setattr(skill._config, key, value)
    monkeypatch.setattr(
        skill, "_exits_forward_from", lambda *a, **k: list(exits),
    )
    monkeypatch.setattr(
        route_places, "estimate_detour_s", lambda *a, **k: 0,
    )
    request = SimpleNamespace(
        meal="lunch", earliest_offset_s=4 * 3600, latest_offset_s=5 * 3600,
    )
    return skill._find_venue_for_meal(request, trip_plan=SimpleNamespace(route=None))


def _places(*names_distances):
    return [
        FakeFoodPlace(name, distance_mi=dist) for name, dist in names_distances
    ]


# ---------------------------------------------------------------------------
# Region primitives
# ---------------------------------------------------------------------------

class TestRegionPrimitives:

    def test_expand_carries_code_and_name_for_spelled_tags(self):
        assert regions_expand("Ontario") == {"ontario", "on"}
        assert regions_expand(["PA"]) == {"pa"}

    def test_apply_fails_open_on_missing_tags_or_context(self):
        # No tags = applies everywhere (every pre-region record stays valid);
        # no context = applies (a missing location must not silently drop a
        # stated preference).
        assert regions_apply([], "Pennsylvania") is True
        assert regions_apply(None, ["Ontario"]) is True
        assert regions_apply(["Ontario"], None) is True
        assert regions_apply(["Ontario"], "") is True

    def test_code_matches_when_only_one_side_spelled_it_out(self):
        assert regions_apply(["pa"], "Pennsylvania") is True
        assert regions_apply(["Ontario"], "ON") is True  # expansion carries on

    def test_both_spelled_and_disjoint_means_no_match(self):
        assert regions_apply(["Ontario"], "Pennsylvania") is False
        assert regions_apply(["Ontario", "Florida"], "Pennsylvania") is False
        assert regions_apply(["Ontario", "Florida"], "Ontario") is True  # union

    def test_the_ca_guard_blocks_california_from_a_canadian_home(self):
        # THE ambiguity: country "CA" and state "CA" are the same two
        # letters. locale_home_regions carries both spellings so the
        # spelled-agreement rule can tell them apart.
        home = locale_home_regions("ON", "CA")
        assert set(home) >= {"on", "ontario", "ca", "canada"}
        assert regions_apply(["California"], home) is False
        assert regions_apply(["Ontario"], home) is True
        # A code-only tag stays ambiguous and falls back to inclusion —
        # preferring a false match over a vanished preference.
        assert regions_apply(["CA"], home) is True
        assert regions_apply(["PA"], home) is False

    def test_locale_home_regions_handles_full_names_too(self):
        home = locale_home_regions("Ontario", "Canada")
        assert set(home) >= {"ontario", "on", "canada", "ca"}


# ---------------------------------------------------------------------------
# Region on preference records — both tiers in lockstep
# ---------------------------------------------------------------------------

class TestRegionOnPreferences:

    def test_remember_writes_structured_regions_and_prose_suffix(self, tmp_path):
        wiki = _wiki(tmp_path)
        assert remember_venue_dislike(wiki, "Cici's Pizza", regions="Ontario")
        record = read_venue_preferences(wiki)[0]
        assert record["regions"] == ["Ontario"]
        assert read_preferences(wiki) == ["Avoids Cici's Pizza (in Ontario)"]

    def test_latest_region_statement_replaces_the_previous_ones(self, tmp_path):
        # "Only in Ontario" must be undoable/widenable without hand-editing —
        # and the OLD prose suffix must go with it, or the prose tier keeps
        # applying the stale scope forever.
        wiki = _wiki(tmp_path)
        remember_venue_dislike(wiki, "Cici's Pizza", regions="Ontario")
        remember_venue_dislike(wiki, "Cici's Pizza")  # unscoped restatement
        assert read_venue_preferences(wiki)[0]["regions"] == []
        assert read_preferences(wiki) == ["Avoids Cici's Pizza"]

    def test_structured_split_is_region_scoped(self, tmp_path):
        wiki = _wiki(tmp_path)
        remember_venue_dislike(wiki, "Cici's Pizza", regions="Ontario")
        records = read_venue_preferences(wiki)
        assert split_venue_preferences(
            records, polarity="dislike", region="Pennsylvania",
        ) == (set(), set())
        chains, venues = split_venue_preferences(
            records, polarity="dislike", region="Ontario",
        )
        assert "Cici's Pizza" in chains  # kind=chain default

    def test_prose_exclusion_is_region_scoped_too(self, tmp_path):
        wiki = _wiki(tmp_path)
        remember_venue_dislike(wiki, "Cici's Pizza", regions="Ontario")
        lines = read_preferences(wiki)
        corpus = ["Cici's Pizza"]
        assert exclusions_from_preferences(
            lines, corpus, region="Pennsylvania",
        ) == set(), "the prose tier must not out-apply the structured tier"
        assert exclusions_from_preferences(
            lines, corpus, region="Ontario",
        ) == {"cici's pizza"}
        # No context passed = legacy behaviour: the line applies.
        assert exclusions_from_preferences(lines, corpus) == {"cici's pizza"}

    def test_untagged_lines_always_apply(self):
        assert preference_line_applies("Avoids Cici's Pizza") is True
        assert preference_line_applies(
            "Avoids Cici's Pizza (in Ontario)", "Pennsylvania",
        ) is False
        assert preference_line_applies(
            "Avoids Cici's Pizza (in Ontario)", "Ontario",
        ) is True


# ---------------------------------------------------------------------------
# Scorer: region honoured end-to-end (both tiers), per exit state
# ---------------------------------------------------------------------------

class TestScorerRegionScoping:

    def test_a_tagged_dislike_ignores_another_states_exit(
        self, monkeypatch, tmp_path,
    ):
        skill = _skill(tmp_path)
        remember_venue_dislike(skill._wiki(), "Cici's Pizza", regions="Ontario")
        exit_pa = FakeExit(
            "161", "Pennsylvania", places=_places(
                ("Cici's Pizza", 0.1), ("Subway", 0.3),
            ),
        )
        chosen = _find(monkeypatch, skill, [(4.5 * 3600, exit_pa)])
        assert chosen["name"] == "Cici's Pizza", (
            "an Ontario-only dislike must be inert on a Pennsylvania exit"
        )

    def test_the_same_tagged_dislike_filters_in_its_region(
        self, monkeypatch, tmp_path,
    ):
        skill = _skill(tmp_path)
        remember_venue_dislike(skill._wiki(), "Cici's Pizza", regions="Ontario")
        exit_on = FakeExit(
            "161", "Ontario", places=_places(
                ("Cici's Pizza", 0.1), ("Subway", 0.3),
            ),
        )
        chosen = _find(monkeypatch, skill, [(4.5 * 3600, exit_on)])
        assert chosen["name"] == "Subway"


# ---------------------------------------------------------------------------
# The cuisine lexicon
# ---------------------------------------------------------------------------

class TestCuisineLexicon:

    def test_known_cuisines_carry_their_token_sets(self):
        assert "fish" in cuisine_tokens("seafood")
        # Synonym direction: the traveller says "fish", the class is seafood.
        assert "lobster" in cuisine_tokens("fish")

    def test_unknown_cuisines_degrade_to_a_name_match(self):
        assert cuisine_tokens("ethiopian") == ("ethiopian",)

    def test_matches_search_name_and_brand(self):
        assert cuisine_matches("Bangkok House", "", {"thai"}) is False  # honest miss
        assert cuisine_matches("Thai Palace", "", {"thai"}) is True
        assert cuisine_matches("Taco Bell Express", "", {"mexican"}) is True
        assert cuisine_matches("Joe's Diner", "", {"seafood"}) is False

    def test_short_tokens_match_plurals_but_not_prefixes(self):
        # The two traps that pinned the matching rule:
        assert cuisine_matches("Joe's Subs", "", {"sandwich"}) is True
        assert cuisine_matches("Suburban Bistro", "", {"sandwich"}) is False
        assert cuisine_matches("Pho 88", "", {"vietnamese"}) is True
        assert cuisine_matches("Photo Lab", "", {"vietnamese"}) is False

    def test_cuisine_for_term_is_exact_word_only(self):
        assert cuisine_for_term("seafood") == "seafood"
        assert cuisine_for_term("tacos") == "mexican"  # canonicalised
        assert cuisine_for_term("Joe's Seafood") is None  # a venue, not a class


# ---------------------------------------------------------------------------
# Cuisine store
# ---------------------------------------------------------------------------

class TestCuisineStore:

    def test_remember_round_trips_structured_and_prose(self, tmp_path):
        wiki = _wiki(tmp_path)
        assert remember_cuisine(
            wiki, "seafood", polarity="dislike", meal="dinner",
        )
        record = read_cuisine_preferences(wiki)[0]
        assert record == {
            "cuisine": "seafood", "polarity": "dislike",
            "meal": "dinner", "regions": [],
        }
        assert read_preferences(wiki) == ["Dislikes seafood for dinner"]

    def test_a_venue_write_does_not_wipe_cuisine_records(self, tmp_path):
        # The metadata is rewritten wholesale on every write — without the
        # read-back in write_preferences, remembering a VENUE would silently
        # erase every cuisine preference (and vice versa).
        wiki = _wiki(tmp_path)
        remember_cuisine(wiki, "seafood")
        remember_venue_dislike(wiki, "Clean Juice")
        assert [r["cuisine"] for r in read_cuisine_preferences(wiki)] == ["seafood"]
        assert [r["name"] for r in read_venue_preferences(wiki)] == ["Clean Juice"]
        remember_cuisine(wiki, "thai")  # and the other direction
        assert len(read_venue_preferences(wiki)) == 1
        assert {r["cuisine"] for r in read_cuisine_preferences(wiki)} == {
            "seafood", "thai",
        }

    def test_split_scopes_by_polarity_meal_and_region(self, tmp_path):
        wiki = _wiki(tmp_path)
        remember_cuisine(wiki, "seafood", meal="dinner")
        remember_cuisine(wiki, "thai", polarity="like")
        remember_cuisine(wiki, "bbq", regions="Ontario")
        records = read_cuisine_preferences(wiki)
        # dinner: the meal-scoped record matches, AND the unscoped bbq
        # applies to every meal (scope "" means no meal restriction).
        assert split_cuisine_preferences(
            records, polarity="dislike", meal="dinner",
        ) == {"seafood", "bbq"}
        # lunch: the dinner-scoped seafood drops, bbq stays.
        assert split_cuisine_preferences(
            records, polarity="dislike", meal="lunch",
        ) == {"bbq"}
        assert split_cuisine_preferences(
            records, polarity="like",
        ) == {"thai"}
        assert split_cuisine_preferences(
            records, polarity="dislike", region="Pennsylvania",
        ) == set(), "Ontario-only must be inert in PA"


# ---------------------------------------------------------------------------
# Scorer: cuisine filter and bonus
# ---------------------------------------------------------------------------

class TestScorerCuisine:

    def test_an_excluded_cuisine_loses_to_a_farther_indifferent_venue(
        self, monkeypatch, tmp_path,
    ):
        skill = _skill(tmp_path)
        exit_ = FakeExit("161", places=_places(
            ("Seafood Shack", 0.1),  # nearest, and excluded
            ("Burger King", 0.4),
        ))
        chosen = _find(
            monkeypatch, skill, [(4.5 * 3600, exit_)],
            excluded_cuisines=["seafood"],
        )
        assert chosen["name"] == "Burger King"

    def test_a_preferred_cuisine_wins_a_detour_tie(
        self, monkeypatch, tmp_path,
    ):
        # Both venues cost the same detour (monkeypatched to 0) at the same
        # exit: the bounded bonus is the only difference — a nudge decides,
        # it does not drag.
        skill = _skill(tmp_path)
        exit_ = FakeExit("161", places=_places(
            ("Daily Diner", 0.1),
            ("Thai Palace", 0.3),
        ))
        chosen = _find(
            monkeypatch, skill, [(4.5 * 3600, exit_)],
            preferred_cuisines=["thai"],
        )
        assert chosen["name"] == "Thai Palace"

    def test_an_unpreferred_cuisine_is_never_filtered(
        self, monkeypatch, tmp_path,
    ):
        skill = _skill(tmp_path)
        exit_ = FakeExit("161", places=_places(("Seafood Shack", 0.1),))
        chosen = _find(
            monkeypatch, skill, [(4.5 * 3600, exit_)],
            preferred_cuisines=["thai"],  # not a seafood exclusion!
        )
        assert chosen["name"] == "Seafood Shack"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestCuisineConfig:

    def test_lists_default_empty_and_parse_like_the_chain_lists(self):
        for path in (
            "config/road_trip_planner.yaml",
            "config/capabilities_plugins.yaml",
        ):
            import yaml

            data = yaml.safe_load(open(path, encoding="utf-8"))
            block = data.get("road_trip_planner") or data
            cfg = RoadTripPlannerConfig.from_mapping(block)
            assert cfg.excluded_cuisines == [], path
            assert cfg.preferred_cuisines == [], path
        assert RoadTripPlannerConfig.from_mapping(
            {"excluded_cuisines": ["seafood", 3, " thai "]},
        ).excluded_cuisines == ["seafood", "thai"]
        assert RoadTripPlannerConfig().preferred_cuisines == []


# ---------------------------------------------------------------------------
# Action surface
# ---------------------------------------------------------------------------

class TestRememberCuisineAction:

    def test_the_action_is_reachable_from_catalog_dispatch_and_schema(self):
        skill = _skill_route()
        assert "remember_cuisine" in {entry.name for entry in ACTION_CATALOG}
        assert "remember_cuisine" in skill._action_handlers()
        schema = skill.get_tool_schema().parameters["properties"]
        assert "remember_cuisine" in schema["action"]["enum"]
        assert schema["cuisine"]["type"] == "string"
        assert schema["polarity"]["enum"] == ["like", "dislike"]
        assert schema["regions"]["type"] == "array"
        assert "regions" in schema  # shared by the venue remember actions

    def test_the_action_persists_through_the_wiki(self, tmp_path):
        skill = _skill(tmp_path)
        result = skill.execute(
            action="remember_cuisine", cuisine="thai",
            polarity="like", meal="dinner",
        )
        assert result["success"] is True, result["output"]
        assert {
            "cuisine": "thai", "polarity": "like",
            "meal": "dinner", "regions": [],
        } in read_cuisine_preferences(skill._wiki())

    def test_a_bare_cuisine_word_routes_to_the_cuisine_store(self, tmp_path):
        # "I don't like seafood" arriving through the VENUE action must not
        # create a venue named "seafood" — the class is filtered by lexicon,
        # a fake venue name would only substring-match whatever corpus names
        # contain it.
        skill = _skill(tmp_path)
        result = skill.execute(
            action="remember_meal_dislike", name="seafood", meal="dinner",
        )
        assert result["success"] is True, result["output"]
        assert read_venue_preferences(skill._wiki()) == []
        assert any(
            r["cuisine"] == "seafood" and r["polarity"] == "dislike"
            for r in read_cuisine_preferences(skill._wiki())
        )
        assert "seafood" in result["output"].lower()

    def test_a_multi_word_venue_name_stays_a_venue(self, tmp_path):
        skill = _skill(tmp_path)
        result = skill.execute(
            action="remember_meal_dislike", name="Joe's Seafood",
        )
        assert result["success"] is True, result["output"]
        assert [r["name"] for r in read_venue_preferences(skill._wiki())] == [
            "Joe's Seafood",
        ]
        assert read_cuisine_preferences(skill._wiki()) == []


def _skill_route():
    return RoadTripPlannerSkill(
        routing_service=object(),
        geocoding_service=object(),
        plan_store=TripPlanStore(":memory:"),
    )


# ---------------------------------------------------------------------------
# General-query synthesis: region-filtered at home
# ---------------------------------------------------------------------------

class TestSynthesisRegionFilter:

    def _context(self, wiki):
        import src.main as m

        class _Mem:
            def context_block(self):
                return "memory: base"

        app = SimpleNamespace(
            memory_store=_Mem(),
            wiki_store=wiki,
            config=SimpleNamespace(
                locale=SimpleNamespace(province="ON", country="CA"),
            ),
        )
        return m.PersonalAssistant._synthesis_context_block(app)

    def test_home_relevant_lines_survive_and_trip_scoped_ones_do_not(
        self, tmp_path,
    ):
        wiki = _wiki(tmp_path)
        remember_venue_like(wiki, "Texas Roadhouse")  # untagged → everywhere
        remember_venue_dislike(wiki, "Cici's Pizza", regions="Ontario")  # home
        remember_venue_dislike(wiki, "Waffle House", regions="Georgia")  # away
        out = self._context(wiki)
        assert "Texas Roadhouse" in out
        assert "Cici's Pizza" in out
        assert "Waffle House" not in out, (
            "a Georgia-only preference must not steer dinner in Ontario"
        )

    def test_cuisine_lines_reach_the_context_too(self, tmp_path):
        wiki = _wiki(tmp_path)
        remember_cuisine(wiki, "seafood", polarity="dislike")
        assert "Dislikes seafood" in self._context(wiki)


# ---------------------------------------------------------------------------
# Cuisine graduation — derived candidates (no cuisine observations exist)
# ---------------------------------------------------------------------------

class TestCuisineGraduationCandidates:

    def _sightings(self, wiki, name, sources, **kw):
        for i in range(sources):
            record_venue_observation(
                wiki, name=name, source=f"file:{name}-{i}.md", **kw,
            )

    def test_two_venues_with_enough_combined_sightings_qualify(self, tmp_path):
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Thai Palace", 2)
        self._sightings(wiki, "Thai Basil", 1)
        candidates = cuisine_graduation_candidates(wiki)
        assert candidates == [
            {"cuisine": "thai", "venues": 2,
             "sources": GRADUATION_MIN_SOURCES},
        ]

    def test_a_single_chain_habit_graduates_the_venue_not_the_class(
        self, tmp_path,
    ):
        # Four sightings of ONE taco joint is a claim about that joint — the
        # venue graduation asks about it; offering "mexican" too would be
        # the same evidence twice, back to back.
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Taco Bell", 4)
        assert cuisine_graduation_candidates(wiki) == []

    def test_two_venues_but_too_few_sightings_do_not_qualify(self, tmp_path):
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Thai Palace", 1)
        self._sightings(wiki, "Thai Basil", 1)
        assert cuisine_graduation_candidates(wiki) == []

    def test_a_documented_dislike_among_the_matches_blocks_the_class(
        self, tmp_path,
    ):
        # Saving a class as PREFERRED when one of its members carries a
        # documented dislike would contradict the writer's own words.
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Thai Palace", 2)
        self._sightings(wiki, "Thai Basil", 1, polarity="dislike")
        assert cuisine_graduation_candidates(wiki) == []

    def test_a_stated_cuisine_blocks_its_synonym_family(self, tmp_path):
        # "no barbecue" is the same family as the lexicon's "bbq" —
        # the candidate must not re-ask what was already said.
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Smokehouse Grill", 2)
        self._sightings(wiki, "Big Bob BBQ", 1)
        assert any(
            c["cuisine"] == "bbq" for c in cuisine_graduation_candidates(wiki)
        )
        remember_cuisine(wiki, "barbecue", polarity="dislike")
        assert cuisine_graduation_candidates(wiki) == []

    def test_terminal_states_and_non_food_observations_are_out(self, tmp_path):
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Thai Palace", 2)
        self._sightings(wiki, "Thai Basil", 1)
        assert cuisine_graduation_candidates(wiki)
        assert set_cuisine_graduation_state(wiki, "thai", GRADUATION_DECLINED)
        assert cuisine_graduation_candidates(wiki) == []
        # Graduated is terminal too…
        assert set_cuisine_graduation_state(wiki, "thai", GRADUATION_GRADUATED)
        assert cuisine_graduation_candidates(wiki) == []
        # …and re-opening (a failed save's reset) brings it back.
        assert set_cuisine_graduation_state(wiki, "thai", "")
        assert len(cuisine_graduation_candidates(wiki)) == 1

        # A place-category observation never counts toward a FOOD class.
        other = _wiki(tmp_path / "place-only")
        self._sightings(other, "Thai Palace", 2, category="place")
        self._sightings(other, "Thai Basil", 1, category="place")
        assert cuisine_graduation_candidates(other) == []

    def test_state_map_survives_venue_record_rewrites(self, tmp_path):
        # The metadata is rewritten wholesale on every venue-record write —
        # without read-back in _write_observations, marking one VENUE
        # graduated would silently un-ask the cuisine question.
        wiki = _wiki(tmp_path)
        self._sightings(wiki, "Thai Palace", 2)
        self._sightings(wiki, "Thai Basil", 1)
        assert set_cuisine_graduation_state(wiki, "thai", "offered")
        assert record_venue_observation(
            wiki, name="Chili's Grill & Bar", source="file:x.md",
        )
        assert read_cuisine_graduations(wiki) == {"thai": "offered"}
