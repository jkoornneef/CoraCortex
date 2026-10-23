"""Category policy + render surfacing — plan D1/§7 and §5 (step 6)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm import route_places  # noqa: E402
from src.llm.exits import ATTRIBUTION_TEXT  # noqa: E402
from src.llm.place_ranking import CATEGORY_LABELS  # noqa: E402


def test_anchor_categories_follow_d1():
    # restArea joins; attraction and park are NOT default/anchor categories.
    assert route_places.CATEGORIES == ("food", "restArea", "lodging")
    assert "attraction" not in route_places.CATEGORIES
    assert "park" not in route_places.CATEGORIES


def test_headings_cover_the_new_categories():
    options = route_places.CategoryOptions(category="restArea", options=[],
                                           anchor_offset_s=0.0)
    assert options.heading == "Rest areas"
    assert route_places.CategoryOptions(
        category="gas", options=[], anchor_offset_s=0.0
    ).heading == "Fuel stops"


def test_ranking_labels_cover_new_categories():
    assert CATEGORY_LABELS["restArea"]
    assert CATEGORY_LABELS["gas"]
    assert CATEGORY_LABELS["park"]


def test_restarea_anchor_uses_default_fraction():
    # No explicit ANCHOR_FRACTIONS entry: anchor_offset_s falls back to
    # mid-drive, which is where a bathroom break is wanted often enough.
    offset, at_dest = route_places.anchor_offset_s(
        "restArea", total_drive_s=8 * 3600.0, last_day_end_offset_s=8 * 3600.0,
    )
    assert offset == 4 * 3600.0 and not at_dest


def test_overnight_shortlist_is_food_and_lodging_only():
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    assert RoadTripPlannerSkill._OVERNIGHT_SUGGEST_CATEGORIES == ("food", "lodging")
    assert "attraction" not in RoadTripPlannerSkill._OVERNIGHT_SUGGEST_CATEGORIES


def test_view_vocabulary_reaches_restarea_and_gas():
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    categories = dict(RoadTripPlannerSkill._VIEW_CATEGORIES)
    assert "restArea" in categories and "gas" in categories
    assert "bathroom" in categories["restArea"]
    assert "gas" in categories["gas"]
    # The words must also hold plugin mode open.
    assert "bathroom" in RoadTripPlannerSkill._VIEW_CUES
    assert "rest area" in RoadTripPlannerSkill._VIEW_CUES
    assert "fuel" in RoadTripPlannerSkill._VIEW_CUES


# -- detour render (stay offers) -------------------------------------------

def test_stay_label_surfaces_detour_when_ge_a_minute():
    from src.llm.exits import Exit, ExitPlace
    from src.llm.stay_proposals import _option_from

    exit_ = Exit(highway="i-95", state="Virginia", exit_number="133")
    scored = ExitPlace(name="Hampton Inn", category="lodging",
                       distance_mi=0.4, reachability_s=180)
    option = _option_from(scored, "1", exit_)
    assert option["label"].endswith("3 min off the highway")
    # Sub-minute cost: no suffix (noise, not information).
    tiny = ExitPlace(name="Ramp Motel", category="lodging",
                     distance_mi=0.05, reachability_s=None)
    assert "off the highway" not in _option_from(tiny, "2", exit_)["label"]


# -- attribution (D2) -------------------------------------------------------

def test_attribution_covers_both_sources_and_geodata():
    assert "ODbL" in ATTRIBUTION_TEXT
    assert "OpenStreetMap" in ATTRIBUTION_TEXT
    assert "geoBoundaries" in ATTRIBUTION_TEXT
    assert "CC-BY-4.0" in ATTRIBUTION_TEXT
