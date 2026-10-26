"""Venue preferences: a like is a nudge, a chain is not a single address.

Phase 0+1 of the venue-scoring work. Three ideas are load-bearing here, and
each one has a silent failure mode it exists to prevent:

1. **Polarity.** A recorded *like* must never become an exclusion. Every
   structured record used to be an exclusion, so adding likes without a
   polarity field would have inverted the storage's meaning on existing
   pages — the read side would start deleting the venues the traveller
   asked for.

2. **Chain vs venue.** ``apply_exclusions`` matches by *substring* so a
   brand rejection takes every branch. That is right for "no Starbucks" and
   catastrophic for "that McDonald's at exit 42 was filthy" — one bad
   location would blacklist the brand on every future trip, silently, with
   no way for the traveller to see why their franchise vanished.

3. **A like is a bounded nudge, never a mandate.** An unbounded preference
   would drag the car twenty minutes off route for a franchise the traveller
   merely likes, which is worse than ignoring the preference. The bonus is a
   number so "how hard should a preference push" is a dial, not a rule.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.llm.place_ranking import (
    apply_exclusions,
    normalise_name,
    preference_bonus_for_name,
)
from src.llm.trip_plan import TripPlanStore
from src.plugins.skills.trip_memory import (
    read_preferences,
    read_venue_preferences,
    remember_venue_dislike,
    remember_venue_like,
    split_venue_preferences,
)
from src.wiki import WikiStore


# ---------------------------------------------------------------------------
# apply_exclusions: two match modes
# ---------------------------------------------------------------------------

class _Place:
    def __init__(self, name):
        self.name = name


class TestTwoMatchModes:

    def test_a_chain_rejection_takes_every_branch(self):
        places = [_Place("Knights Inn"), _Place("Knights Inn Suites"), _Place("Subway")]
        kept = apply_exclusions(places, {"Knights Inn"})
        assert [p.name for p in kept] == ["Subway"]

    def test_a_venue_rejection_leaves_the_rest_of_the_chain_alone(self):
        # ⚠️ The whole point. Substring here would remove every McDonald's
        # because one location was bad, which is a different and much larger
        # claim than the traveller made.
        places = [
            _Place("McDonald's"), _Place("McDonald's"), _Place("Subway"),
        ]
        kept = apply_exclusions(places, set(), exact_exclude={"mcdonald's"})
        assert [p.name for p in kept] == ["Subway"]

    def test_a_venue_rejection_does_not_match_a_longer_branch_name(self):
        places = [_Place("McDonald's & Sons Grill")]
        kept = apply_exclusions(places, set(), exact_exclude={"mcdonald's"})
        assert len(kept) == 1

    def test_both_modes_can_apply_at_once(self):
        places = [
            _Place("Starbucks"), _Place("Starbucks Reserve"), _Place("Subway"),
        ]
        kept = apply_exclusions(
            places, {"Starbucks"}, exact_exclude={"subway"},
        )
        assert kept == []


# ---------------------------------------------------------------------------
# Preference records: polarity, kind, and legacy defaults
# ---------------------------------------------------------------------------

class TestPreferenceRecords:

    def test_a_legacy_record_defaults_to_dislike_chain(self, tmp_path):
        # Pages written before polarity/kind existed carried only
        # {name, scope, meal}. They must keep reading as exclusions, or an
        # existing page's rejections stop being honoured overnight.
        wiki = WikiStore(tmp_path / "wiki")
        wiki.write_page(
            page_type="travel",
            slug="trip-preferences",
            title="Travel preferences",
            content="- Avoids Clean Juice\n",
            tags=["road-trip", "preferences"],
            metadata={
                "scope": "all-trips",
                "venue_preferences": [
                    {"name": "Clean Juice", "scope": "all", "meal": ""},
                ],
            },
            refresh_index=False,
        )
        records = read_venue_preferences(wiki)
        assert records == [
            {
                "name": "Clean Juice", "scope": "all", "meal": "",
                "polarity": "dislike", "kind": "chain", "regions": [],
            },
        ]

    def test_a_like_round_trips_and_writes_positive_prose(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        assert remember_venue_like(wiki, "Texas Roadhouse", meal="dinner")

        records = read_venue_preferences(wiki)
        assert {
            "name": "Texas Roadhouse", "scope": "meal", "meal": "dinner",
            "polarity": "like", "kind": "chain", "regions": [],
        } in records

        lines = read_preferences(wiki)
        assert any(line.startswith("Likes Texas Roadhouse for dinner") for line in lines)
        # ⚠️ No negation cue on a like line, so exclusions_from_preferences
        # can never treat it as a rejection.
        from src.plugins.skills.trip_memory import exclusions_from_preferences

        assert exclusions_from_preferences(lines, ["Texas Roadhouse"]) == set()

    def test_a_like_and_a_dislike_of_the_same_venue_coexist(self, tmp_path):
        # "I love Chili's, but never for breakfast" is a real shape of
        # statement, and the prose reader keys on polarity.
        wiki = WikiStore(tmp_path / "wiki")
        assert remember_venue_like(wiki, "Chili's")
        assert remember_venue_dislike(wiki, "Chili's", meal="breakfast")

        lines = read_preferences(wiki)
        assert any(line.startswith("Likes Chili's") for line in lines)
        assert any(line.startswith("Avoids Chili's for breakfast") for line in lines)

        chains, venues = split_venue_preferences(
            read_venue_preferences(wiki), polarity="like", meal="lunch",
        )
        assert chains == {"Chili's"} and venues == set()

    def test_split_separates_chains_from_venues(self, tmp_path):
        wiki = WikiStore(tmp_path / "wiki")
        remember_venue_dislike(wiki, "Clean Juice")
        remember_venue_dislike(wiki, "McDonald's", kind="venue")

        chains, venues = split_venue_preferences(
            read_venue_preferences(wiki), polarity="dislike",
        )
        assert chains == {"Clean Juice"}
        assert venues == {"McDonald's"}


# ---------------------------------------------------------------------------
# The preference bonus is bounded
# ---------------------------------------------------------------------------

class TestTheBonusIsANudge:

    def test_a_preferred_chain_earns_the_full_bonus(self):
        assert preference_bonus_for_name(
            "Chili's Grill & Bar", {"chili's"}, full_bonus_s=600.0,
        ) == 600.0

    def test_an_unrelated_venue_earns_nothing(self):
        assert preference_bonus_for_name(
            "Subway", {"chili's"}, full_bonus_s=600.0,
        ) == 0.0

    def test_a_venue_scoped_like_matches_whole_name_only(self):
        assert preference_bonus_for_name(
            "Joe's Diner", set(), exact_preferred={"Joe's Diner"},
        ) == 600.0
        assert preference_bonus_for_name(
            "Joe's Diner West", set(), exact_preferred={"Joe's Diner"},
        ) == 0.0


# ---------------------------------------------------------------------------
# Window-wide scoring: a liked chain at the next exit can win
# ---------------------------------------------------------------------------

class _FoodPlace:
    def __init__(self, name, distance_mi=0.3):
        self.name = name
        self.category = "food"
        self.subtype = "restaurant"
        self.distance_mi = distance_mi
        self.distance_m = distance_mi * 1609.344
        self.reachability_s = None
        self.lat = None
        self.lon = None


class _Exit:
    def __init__(self, number, places):
        self.highway = "i-80"
        self.exit_number = number
        self.state = "Pennsylvania"
        self.url = f"https://pit-stop.invalid/{number}"
        self._places = places

    def places_in(self, category):
        return list(self._places) if category == "food" else []

    def label(self):
        return f"I-80 exit {self.exit_number}, Pennsylvania"


def _meal_skill(monkeypatch, tmp_path, exits, **config):
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
    from tests.test_planner_config import _StubGeo, _StubRouting

    skill = RoadTripPlannerSkill(
        routing_service=_StubRouting(),
        geocoding_service=_StubGeo(),
        plan_store=TripPlanStore(":memory:"),
        wiki_store=WikiStore(tmp_path / "wiki"),
    )
    for key, value in config.items():
        setattr(skill._config, key, value)
    monkeypatch.setattr(skill, "_rejected_names", lambda: set())
    monkeypatch.setattr(skill, "_preference_lines", lambda: [])
    monkeypatch.setattr(
        skill, "_meal_preference_exclusions",
        lambda *args, **kwargs: (set(), set()),
    )
    monkeypatch.setattr(
        skill, "_meal_preference_likes",
        lambda *args, **kwargs: (set(), set()),
    )
    monkeypatch.setattr(
        skill,
        "_exits_forward_from",
        lambda *args, **kwargs: list(exits),
    )
    import src.llm.route_places as route_places

    monkeypatch.setattr(route_places, "estimate_detour_s", lambda *a, **k: 0)
    return skill


def _request():
    return SimpleNamespace(
        meal="lunch", earliest_offset_s=4 * 3600, latest_offset_s=5 * 3600,
    )


class TestWindowWideScoring:

    def test_a_nearer_indifferent_venue_wins_without_a_preference(
        self, monkeypatch, tmp_path,
    ):
        near = _Exit("161", [_FoodPlace("Subway")])
        far = _Exit("162", [_FoodPlace("Chili's Grill & Bar")])
        skill = _meal_skill(
            monkeypatch, tmp_path,
            [(4.5 * 3600, near), (4.6 * 3600, far)],
        )
        found = skill._find_venue_for_meal(_request(), trip_plan=SimpleNamespace(route=None))
        assert found["name"] == "Subway"

    def test_a_preferred_chain_one_exit_later_beats_an_indifferent_nearby(
        self, monkeypatch, tmp_path,
    ):
        # Exit 161 is at the ideal time; Chili's is 6 minutes later. Without
        # the preference the nearer, on-time venue wins. With it, the bonus
        # (600s) outweighs the 360s time slip and the liked chain takes the
        # stop — the exact "bubble up, don't force" behaviour.
        near = _Exit("161", [_FoodPlace("Subway")])
        far = _Exit("162", [_FoodPlace("Chili's Grill & Bar")])
        exits = [(4.5 * 3600, near), (4.6 * 3600, far)]

        without = _meal_skill(monkeypatch, tmp_path, exits)
        assert without._find_venue_for_meal(
            _request(), trip_plan=SimpleNamespace(route=None),
        )["name"] == "Subway"

        with_pref = _meal_skill(
            monkeypatch, tmp_path, exits, preferred_meal_chains=["Chili's"],
        )
        assert with_pref._find_venue_for_meal(
            _request(), trip_plan=SimpleNamespace(route=None),
        )["name"] == "Chili's Grill & Bar"

    def test_the_bonus_cannot_drag_the_car_past_the_slide_window(
        self, monkeypatch, tmp_path,
    ):
        # A liked chain 50 minutes further on: the time slip dwarfs any
        # reasonable bonus, so the nearby venue still wins. An unbounded
        # preference would have chosen the far one.
        near = _Exit("161", [_FoodPlace("Subway")])
        far = _Exit("199", [_FoodPlace("Chili's Grill & Bar")])
        skill = _meal_skill(
            monkeypatch, tmp_path,
            [(4.5 * 3600, near), (5.3 * 3600, far)],
            preferred_meal_chains=["Chili's"],
        )
        assert skill._find_venue_for_meal(
            _request(), trip_plan=SimpleNamespace(route=None),
        )["name"] == "Subway"


class TestRepeatAvoidanceIsSoft:

    def test_a_repeat_of_the_last_meal_is_demoted(self, monkeypatch, tmp_path):
        # Yesterday's (or the previous meal's) venue is right at the ideal
        # time; a different chain is one exit later. The repeat penalty sends
        # the stop to the other chain rather than booking the same table
        # twice in a row.
        same = _Exit("161", [_FoodPlace("Subway")])
        other = _Exit("162", [_FoodPlace("McDonald's")])
        skill = _meal_skill(
            monkeypatch, tmp_path,
            [(4.5 * 3600, same), (4.6 * 3600, other)],
        )
        found = skill._find_venue_for_meal(
            _request(),
            trip_plan=SimpleNamespace(route=None),
            used_venues=[normalise_name("Subway")],
        )
        assert found["name"] == "McDonald's"

    def test_a_repeat_still_wins_when_it_is_the_only_option(
        self, monkeypatch, tmp_path,
    ):
        # ⚠️ Soft, never a filter: a rural exit whose only sit-down option is
        # the chain we just had still gets it. A plan with no lunch is worse
        # than a plan with a familiar one.
        only = _Exit("161", [_FoodPlace("Subway")])
        skill = _meal_skill(monkeypatch, tmp_path, [(4.5 * 3600, only)])
        found = skill._find_venue_for_meal(
            _request(),
            trip_plan=SimpleNamespace(route=None),
            used_venues=[normalise_name("Subway")],
        )
        assert found is not None
        assert found["name"] == "Subway"

    def test_an_earlier_meal_is_penalised_less_than_the_last_one(
        self, monkeypatch, tmp_path,
    ):
        assert (
            _skill_repeat_penalty("subway", ["burger king", "subway"])
            > _skill_repeat_penalty("subway", ["subway", "burger king"])
        )


def _skill_repeat_penalty(name: str, used: list[str]) -> float:
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    return RoadTripPlannerSkill._repeat_penalty_s(name, used)


# ---------------------------------------------------------------------------
# Config and the action surface
# ---------------------------------------------------------------------------

class TestConfigAndActions:

    def test_preferred_chains_default_empty_and_missing_is_empty(self):
        from src.config import RoadTripPlannerConfig

        assert RoadTripPlannerConfig.from_mapping({}).preferred_meal_chains == []
        assert RoadTripPlannerConfig.from_mapping(
            {"preferred_meal_chains": ["Chili's", "  ", 3]},
        ).preferred_meal_chains == ["Chili's"]
        assert RoadTripPlannerConfig.from_mapping(
            {"preferred_meal_chains": ["Chili's"]},
        ).preferred_meal_bonus_s == 600.0

    def test_the_like_action_is_in_the_dispatch_table_and_the_schema(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo, _StubRouting

        skill = RoadTripPlannerSkill(
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
            plan_store=TripPlanStore(":memory:"),
        )
        assert "remember_meal_like" in skill._action_handlers()
        schema = skill.get_tool_schema().parameters["properties"]
        assert "remember_meal_like" in schema["action"]["enum"]
        assert schema["kind"]["enum"] == ["chain", "venue"]

    def test_the_like_action_persists_through_the_wiki(self, tmp_path):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo, _StubRouting

        wiki = WikiStore(tmp_path / "wiki")
        skill = RoadTripPlannerSkill(
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
            plan_store=TripPlanStore(":memory:"),
            wiki_store=wiki,
        )
        result = skill.execute(
            action="remember_meal_like", name="Texas Roadhouse", meal="dinner",
        )
        assert result["success"] is True, result["output"]
        assert {
            "name": "Texas Roadhouse", "scope": "meal", "meal": "dinner",
            "polarity": "like", "kind": "chain", "regions": [],
        } in read_venue_preferences(wiki)

    def test_the_dislike_action_accepts_a_venue_scope(self, tmp_path):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo, _StubRouting

        wiki = WikiStore(tmp_path / "wiki")
        skill = RoadTripPlannerSkill(
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
            plan_store=TripPlanStore(":memory:"),
            wiki_store=wiki,
        )
        result = skill.execute(
            action="remember_meal_dislike", name="McDonald's", kind="venue",
        )
        assert result["success"] is True, result["output"]
        records = read_venue_preferences(wiki)
        assert any(
            r["name"] == "McDonald's" and r["kind"] == "venue" for r in records
        )
