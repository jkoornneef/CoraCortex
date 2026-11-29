from __future__ import annotations

from pathlib import Path

from src.plugins.orchestrators.vacation.discovery_excursions import (
    cluster_discovery_places,
    filter_discovery_places,
    parse_discovery_request,
    places_from_search_results,
    resolve_place,
    travel_feasibility,
)
from src.plugins.orchestrators.vacation.models import (
    DiscoveryPlace,
    ExcursionStatus,
    Trip,
)
from src.plugins.orchestrators.vacation.store import TripStore


class SearchResult:
    def __init__(self, title: str, url: str = "", snippet: str = "", engine: str = "test"):
        self.title = title
        self.url = url
        self.snippet = snippet
        self.engine = engine


def test_parse_discovery_request_extracts_location_category_and_limit():
    request = parse_discovery_request(
        "Top 10 beaches in Aruba",
        destination="Caribbean",
        ports=["Aruba"],
    )

    assert request == {
        "location": "Aruba",
        "category": "beach",
        "limit": 10,
    }


def test_search_places_are_source_backed_and_ranked():
    places = places_from_search_results(
        trip_id="trip-1",
        location_key="aruba",
        category="beach",
        results=[
            SearchResult("Eagle Beach", "https://example.com/eagle", "A beach listing"),
            SearchResult("Baby Beach", "https://example.com/baby", "A beach listing"),
        ],
        limit=10,
    )

    assert [place.rank for place in places] == [1, 2]
    assert all(place.source_urls for place in places)
    assert all(place.status == ExcursionStatus.NOT_DECIDED for place in places)


def test_discarded_and_category_filtered_places_are_excluded():
    beach = DiscoveryPlace(
        place_id="b1",
        trip_id="trip-1",
        location_key="aruba",
        name="Eagle Beach",
        category="beach",
        status=ExcursionStatus.DISCARDED,
    )
    fort = DiscoveryPlace(
        place_id="f1",
        trip_id="trip-1",
        location_key="aruba",
        name="Fort Zoutman",
        category="fort",
        status=ExcursionStatus.KEPT,
    )

    assert filter_discovery_places(
        [beach, fort],
        excluded_categories=["beach"],
    ) == [fort]


def test_discovery_places_persist_and_are_isolated_by_trip(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip_a = Trip(trip_id="trip-a", name="Aruba")
    trip_b = Trip(trip_id="trip-b", name="Grenada")
    store.save_trip(trip_a)
    store.save_trip(trip_b)

    place_a = DiscoveryPlace(
        place_id="place-a",
        trip_id="trip-a",
        location_key="aruba",
        name="Eagle Beach",
        category="beach",
        status=ExcursionStatus.KEPT,
    )
    place_b = DiscoveryPlace(
        place_id="place-b",
        trip_id="trip-b",
        location_key="grenada",
        name="Fort George",
        category="fort",
        status=ExcursionStatus.NOT_DECIDED,
    )
    store.save_discovery_place(place_a)
    store.save_discovery_place(place_b)

    loaded_a = store.get_trip("trip-a")
    loaded_b = store.get_trip("trip-b")
    assert loaded_a is not None
    assert loaded_b is not None
    assert [place.place_id for place in store.list_discovery_places("trip-a")] == ["place-a"]
    assert [place.place_id for place in store.list_discovery_places("trip-b")] == ["place-b"]

    updated = store.set_discovery_place_status(
        "place-a",
        ExcursionStatus.DISCARDED,
        reason="User does not want beaches",
    )
    assert updated is not None
    assert updated.status == ExcursionStatus.DISCARDED
    assert updated.model_extra["status_history"][-1]["reason"] == "User does not want beaches"


def test_template_alternative_filter_excludes_previous_place_name():
    old_beach = DiscoveryPlace(
        place_id="old-beach",
        trip_id="trip-new",
        location_key="st-maarten",
        name="Old Beach",
        category="beach",
    )
    new_beach = DiscoveryPlace(
        place_id="new-beach",
        trip_id="trip-new",
        location_key="st-maarten",
        name="New Beach",
        category="beach",
    )

    assert filter_discovery_places(
        [old_beach, new_beach],
        excluded_names=["Old Beach"],
    ) == [new_beach]


def test_status_transition_matrix_for_keep_discard_defer_reinstate(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-matrix", name="Matrix")
    places = [
        DiscoveryPlace(
            place_id="place-kept",
            trip_id="trip-matrix",
            location_key="grenada",
            name="Fort George",
            category="fort",
        ),
        DiscoveryPlace(
            place_id="place-discarded",
            trip_id="trip-matrix",
            location_key="grenada",
            name="Grand Anse Beach",
            category="beach",
        ),
    ]
    trip.discovery_places = places
    store.save_trip(trip)
    for place in places:
        store.save_discovery_place(place)

    for place_id, status, reason in (
        ("place-kept", ExcursionStatus.KEPT, "Interested in this fort"),
        ("place-kept", ExcursionStatus.DEFERRED, "Review later"),
        ("place-discarded", ExcursionStatus.DISCARDED, "No beaches"),
        ("place-discarded", ExcursionStatus.INTERESTED, "Reconsidered beach"),
    ):
        updated = store.set_discovery_place_status(place_id, status, reason=reason)
        assert updated is not None
        assert updated.status == status
        assert updated.model_extra["status_history"][-1]["reason"] == reason

    assert store.get_discovery_place("place-kept").status == ExcursionStatus.DEFERRED
    assert store.get_discovery_place("place-discarded").status == ExcursionStatus.INTERESTED


def test_status_reinstatement_restores_interested_status(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    place = DiscoveryPlace(
        place_id="place-1",
        trip_id="trip-1",
        location_key="grenada",
        name="Fort George",
        category="fort",
    )
    store.save_discovery_place(place)

    discarded = store.set_discovery_place_status(
        "place-1",
        ExcursionStatus.DISCARDED,
    )
    reinstated = store.set_discovery_place_status(
        "place-1",
        ExcursionStatus.INTERESTED,
        reason="Reinstated by user",
    )

    assert discarded is not None
    assert reinstated is not None
    assert reinstated.status == ExcursionStatus.INTERESTED
    assert len(reinstated.model_extra["status_history"]) == 2


def test_coordinate_resolution_rejects_wrong_and_null_island_results():
    class Resolved:
        def __init__(self, lat, lon, display_name):
            self.lat = lat
            self.lon = lon
            self.display_name = display_name

    class WrongGeocoder:
        @staticmethod
        def resolve(query):
            return Resolved(43.0, -79.0, "Wholly Unrelated Place, Ontario")

    class NullIslandGeocoder:
        @staticmethod
        def resolve(query):
            return Resolved(0.0, 0.0, "Fort George")

    place = DiscoveryPlace(
        place_id="p-coordinate",
        trip_id="t1",
        location_key="grenada",
        name="Fort George",
    )

    wrong = resolve_place(place, WrongGeocoder())
    assert wrong.lat is None
    assert wrong.lon is None
    assert wrong.model_extra["coordinate_status"] == "rejected"

    null_island = resolve_place(place, NullIslandGeocoder())
    assert null_island.lat is None
    assert null_island.lon is None
    assert null_island.model_extra["coordinate_status"] == "rejected"


def test_coordinate_clusters_group_nearby_resolved_places():
    places = [
        DiscoveryPlace(
            place_id="near-1",
            trip_id="t1",
            location_key="grenada",
            name="Fort George",
            rank=1,
            lat=12.050,
            lon=-61.750,
        ),
        DiscoveryPlace(
            place_id="near-2",
            trip_id="t1",
            location_key="grenada",
            name="The Carenage",
            rank=2,
            lat=12.052,
            lon=-61.752,
        ),
        DiscoveryPlace(
            place_id="far",
            trip_id="t1",
            location_key="grenada",
            name="Grand Etang",
            rank=3,
            lat=12.250,
            lon=-61.700,
        ),
    ]

    clusters = cluster_discovery_places(
        places,
        origin_lat=12.049,
        origin_lon=-61.749,
        radius_miles=8.0,
    )

    assert len(clusters) == 2
    assert {place.name for place in clusters[0]} == {"Fort George", "The Carenage"}
    assert all("distance_from_start_miles" in place.model_extra for place in clusters[0])


def test_missing_coordinates_or_routing_are_not_guessed():
    place = DiscoveryPlace(
        place_id="p1",
        trip_id="t1",
        location_key="st-john",
        name="Windy Hill Greathouse Ruins",
        lat=None,
        lon=None,
    )

    result = travel_feasibility(
        place,
        origin_lat=18.335,
        origin_lon=-64.798,
        routing_service=None,
    )
    assert result["feasible"] is None
    assert result["status"] == "unavailable"
    assert "coordinates" in result["reason"]


def test_discovery_intent_extractor_is_structured():
    from src.plugins.orchestrators.vacation.extractor import TripExtractor
    from src.plugins.orchestrators.vacation.prompts import parse_discovery_request_prompt
    from src.plugins.orchestrators.vacation.models import Trip

    trip = Trip(trip_id="trip-prompt", name="Aruba", destination="Aruba")
    prompt = parse_discovery_request_prompt(trip, "Top 10 beaches in Aruba")
    assert "Top 10 beaches in Aruba" in prompt
    assert "Do not invent attractions" in prompt

    parsed = TripExtractor.parse_discovery_request({
        "location": "Aruba",
        "category": "beach",
        "limit": "10",
        "starting_point": None,
        "status_action": None,
        "place_names": [],
    })
    assert parsed["location"] == "Aruba"
    assert parsed["category"] == "beach"
    assert parsed["limit"] == 10


def test_parse_ports_response_keeps_explicit_port_windows():
    from src.plugins.orchestrators.vacation.extractor import TripExtractor

    parsed = TripExtractor.parse_ports_response({
        "ports_of_call": ["St. John"],
        "dates_at_port": {"St. John": "2027-06-10"},
        "port_windows": {
            "St. John": {
                "date": "2027-06-10",
                "arrival_at": "2027-06-10T09:00:00+00:00",
                "departure_at": "2027-06-10T16:00:00+00:00",
                "latest_return_at": "2027-06-10T15:30:00+00:00",
            }
        },
        "is_confirmed": True,
    })

    assert parsed["port_windows"]["St. John"]["arrival_at"].startswith("2027-06-10")
    assert parsed["port_windows"]["St. John"]["latest_return_at"].startswith("2027-06-10")


def test_port_window_rejects_return_after_deadline():
    class Route:
        total_duration_s = 3600
        total_distance_m = 16093
        provider = "test"

    class Routing:
        @staticmethod
        def route(origin, destination):
            return Route()

    place = DiscoveryPlace(
        place_id="p2",
        trip_id="t1",
        location_key="grenada",
        name="Grand Etang",
        lat=12.1,
        lon=-61.7,
        estimated_duration_min=120,
    )
    result = travel_feasibility(
        place,
        origin_lat=12.0,
        origin_lon=-61.75,
        arrival_at="2027-06-10T09:00:00+00:00",
        latest_return_at="2027-06-10T11:00:00+00:00",
        dwell_minutes=120,
        routing_service=Routing(),
    )

    assert result["feasible"] is False
    assert result["estimated_return_at"].startswith("2027-06-10")


def test_workspace_discovery_html_and_options(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-ui", name="Grenada", destination="Grenada")
    place = DiscoveryPlace(
        place_id="place-ui",
        trip_id="trip-ui",
        location_key="grenada",
        name="Fort George",
        category="fort",
        rank=1,
        status=ExcursionStatus.KEPT,
        source_names=["Official tourism"],
        source_urls=["https://example.com/fort-george"],
    )
    trip.discovery_places = [place]
    store.save_trip(trip)
    store.save_discovery_place(place)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    choices, choice_map = planner.get_discovery_options()
    html = planner.get_discovery_html()

    assert choices == ["1. Fort George (kept)"]
    assert choice_map == {"1. Fort George (kept)": "place-ui"}
    assert "Fort George" in html
    assert "Kept" in html
    assert "example.com/fort-george" in html


def test_workspace_discovery_status_actions(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-action", name="Aruba", destination="Aruba")
    place = DiscoveryPlace(
        place_id="place-action",
        trip_id="trip-action",
        location_key="aruba",
        name="Eagle Beach",
        category="beach",
    )
    trip.discovery_places = [place]
    store.save_trip(trip)
    store.save_discovery_place(place)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    keep = planner.handle_workspace_action(
        "keep_discovery",
        {"place_id": "place-action", "reason": "User chose it"},
    )
    assert keep["success"] is True
    assert store.get_discovery_place("place-action").status == ExcursionStatus.KEPT

    discard = planner.handle_workspace_action(
        "discard_discovery",
        {"place_id": "place-action", "reason": "User rejected it"},
    )
    assert discard["success"] is True
    assert store.get_discovery_place("place-action").status == ExcursionStatus.DISCARDED

    reinstate = planner.handle_workspace_action(
        "reinstate_discovery",
        {"place_id": "place-action", "reason": "User reconsidered"},
    )
    assert reinstate["success"] is True
    assert store.get_discovery_place("place-action").status == ExcursionStatus.INTERESTED


def test_research_handler_uses_scoped_web_discovery(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    class WebSkill:
        def __init__(self):
            self.queries = []

        def execute(self, query):
            self.queries.append(query)
            return type("Response", (), {
                "empty": False,
                "results": [
                    SearchResult(
                        "Fort Zoutman",
                        "https://example.com/fort-zoutman",
                        "Historic fort",
                    )
                ],
            })()

    class Geocoder:
        @staticmethod
        def resolve(query):
            return type("Place", (), {
                "lat": 12.5,
                "lon": -70.0,
                "display_name": f"Fort Zoutman, Aruba",
            })()

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-research",
        name="Aruba cruise",
        destination="Aruba",
        ports_of_call=["Aruba"],
    )
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip
    planner._geocoding_service = Geocoder()
    planner._routing_service = None

    web = WebSkill()
    response = planner._handle_research(
        "Top forts in Aruba",
        lambda prompt, system="": '{"location":"Aruba","category":"fort","limit":10}',
        lambda query: [],
        type("Registry", (), {"get": lambda self, name: web})(),
        "2027-01-01T00:00:00+00:00",
    )

    assert "Fort Zoutman" in response.message
    assert web.queries


def test_map_payload_includes_discovery_states_and_discarded_count(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    class FakePlace:
        def __init__(self, lat: float, lon: float, display_name: str):
            self.lat = lat
            self.lon = lon
            self.display_name = display_name

    class FakeGeocoder:
        @staticmethod
        def resolve(query):
            if "St. John" in str(query):
                return FakePlace(18.335, -64.798, "St. John ferry terminal")
            if "Windy Hill" in str(query):
                return FakePlace(18.360, -64.730, "Windy Hill Greathouse Ruins")
            return FakePlace(18.340, -64.800, "Fort Christian")

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-map",
        name="St. John",
        destination="St. John",
        ports_of_call=["St. John"],
    )
    trip.discovery_places = [
        DiscoveryPlace(
            place_id="kept-place",
            trip_id="trip-map",
            location_key="st-john",
            name="Fort Christian",
            category="historic",
            rank=1,
            status=ExcursionStatus.KEPT,
            lat=18.340,
            lon=-64.800,
            source_names=["Test source"],
            source_urls=["https://example.com/fort-christian"],
        ),
        DiscoveryPlace(
            place_id="deferred-place",
            trip_id="trip-map",
            location_key="st-john",
            name="Windy Hill Greathouse Ruins",
            category="historic",
            rank=2,
            status=ExcursionStatus.DEFERRED,
            lat=18.360,
            lon=-64.730,
            source_names=["Test source"],
            source_urls=["https://example.com/windy-hill"],
        ),
        DiscoveryPlace(
            place_id="discarded-place",
            trip_id="trip-map",
            location_key="st-john",
            name="A discarded beach",
            category="beach",
            rank=3,
            status=ExcursionStatus.DISCARDED,
            lat=18.310,
            lon=-64.790,
        ),
    ]
    store.save_trip(trip)
    for place in trip.discovery_places:
        store.save_discovery_place(place)

    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip
    planner._geocoding_service = FakeGeocoder()

    payload = planner.get_map_payload()

    assert payload["discarded_count"] == 1
    assert any(node["kind"] == "start" for node in payload["nodes"])
    assert any(
        node["kind"] == "excursion_kept" and node["label"] == "Fort Christian"
        for node in payload["nodes"]
    )
    assert any(
        node["kind"] == "excursion_deferred"
        for node in payload["nodes"]
    )
    assert not any(
        node["label"] == "A discarded beach"
        for node in payload["nodes"]
    )


def test_discovery_place_typed_serialization_round_trip():
    place = DiscoveryPlace(
        place_id="place-roundtrip",
        trip_id="trip-roundtrip",
        location_key="saint-martin",
        name="Fort Amsterdam",
        category="fort",
        rank=4,
        status=ExcursionStatus.KEPT,
        lat=18.020,
        lon=-63.060,
        source_urls=["https://example.com/fort-amsterdam"],
        source_names=["Official source"],
        observed_at="2026-11-28T12:00:00+00:00",
        estimated_duration_min=45,
        admission_text="Admission unknown",
        opening_hours_text="Hours unknown",
        model_extra={"port_feasibility": {"feasible": None}},
    )

    restored = DiscoveryPlace.from_dict(place.to_dict())

    assert restored.place_id == place.place_id
    assert restored.trip_id == place.trip_id
    assert restored.status == ExcursionStatus.KEPT
    assert restored.lat == 18.020
    assert restored.source_urls == ["https://example.com/fort-amsterdam"]
    assert restored.model_extra["port_feasibility"]["feasible"] is None


def test_category_discard_reinstate_and_one_trip_isolation(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-st-thomas", name="St. Thomas", destination="St. Thomas")
    beach = DiscoveryPlace(
        place_id="st-thomas-beach",
        trip_id="trip-st-thomas",
        location_key="st-thomas",
        name="Magens Bay",
        category="beach",
        rank=1,
    )
    fort = DiscoveryPlace(
        place_id="st-thomas-fort",
        trip_id="trip-st-thomas",
        location_key="st-thomas",
        name="Fort Christian",
        category="fort",
        rank=2,
    )
    trip.discovery_places = [beach, fort]
    store.save_trip(trip)
    store.save_discovery_place(beach)
    store.save_discovery_place(fort)

    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    response = planner._maybe_handle_discovery_status(
        "discard beaches",
        None,
    )
    assert response is not None
    assert "Discarded 1 beach" in response.message
    assert store.get_discovery_place("st-thomas-beach").status == ExcursionStatus.DISCARDED

    reinstated = planner.reinstate_discovery_place("st-thomas-beach")
    assert reinstated is not None
    assert reinstated.status == ExcursionStatus.INTERESTED

    other_trip = Trip(trip_id="trip-aruba", name="Aruba", destination="Aruba")
    store.save_trip(other_trip)
    assert store.list_discovery_places("trip-aruba") == []
    assert store.list_discovery_places("trip-st-thomas")


def test_offline_st_thomas_chat_discards_beaches_and_keeps_fort(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    class WebSkill:
        def __init__(self):
            self.queries = []

        def execute(self, query):
            self.queries.append(query)
            return type("Response", (), {
                "empty": False,
                "results": [
                    SearchResult("Magens Bay", "https://example.com/magens-bay", "Beach"),
                    SearchResult("Fort Christian", "https://example.com/fort-christian", "Historic fort"),
                ],
            })()

    class Geocoder:
        @staticmethod
        def resolve(query):
            return type("Place", (), {
                "lat": 18.35,
                "lon": -64.95,
                "display_name": f"{query}, St. Thomas",
            })()

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-chat",
        name="St. Thomas cruise",
        destination="St. Thomas",
        ports_of_call=["St. Thomas"],
    )
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip
    planner._geocoding_service = Geocoder()
    planner._routing_service = None
    web = WebSkill()
    registry = type("Registry", (), {"get": lambda self, name: web})()

    discovery = planner._handle_research(
        "Top 10 beaches in St. Thomas",
        lambda prompt, system="": '{"location":"St. Thomas","category":"beach","limit":10}',
        lambda query: [],
        registry,
        "2027-01-01T00:00:00+00:00",
    )
    assert "Magens Bay" in discovery.message

    discard = planner._maybe_handle_discovery_status("discard beaches", registry)
    assert discard is not None
    beaches = [
        place for place in store.list_discovery_places(trip.trip_id)
        if place.category == "beach"
    ]
    assert beaches and all(place.status == ExcursionStatus.DISCARDED for place in beaches)


def test_ferry_scenario_keeps_nearby_site_and_discards_opposite_side(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-ferry",
        name="St. John ferry",
        destination="St. John",
        ports_of_call=["St. John"],
        model_extra={
            "port_windows": {
                "St. John": {
                    "arrival_at": "2027-06-10T09:00:00+00:00",
                    "latest_return_at": "2027-06-10T15:30:00+00:00",
                }
            }
        },
    )
    nearby = DiscoveryPlace(
        place_id="nearby-fort",
        trip_id="trip-ferry",
        location_key="st-john",
        name="Fort Christian",
        category="historic",
        rank=1,
        lat=18.340,
        lon=-64.800,
        estimated_duration_min=45,
    )
    opposite = DiscoveryPlace(
        place_id="opposite-ruins",
        trip_id="trip-ferry",
        location_key="st-john",
        name="Windy Hill Greathouse Ruins",
        category="ruins",
        rank=2,
        lat=18.360,
        lon=-64.730,
        estimated_duration_min=90,
    )
    trip.discovery_places = [nearby, opposite]
    store.save_trip(trip)
    store.save_discovery_place(nearby)
    store.save_discovery_place(opposite)

    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    kept = planner.set_discovery_status(
        "nearby-fort",
        ExcursionStatus.KEPT,
        reason="Closer to the ferry",
    )
    discarded = planner.set_discovery_status(
        "opposite-ruins",
        ExcursionStatus.DISCARDED,
        reason="Opposite side of the island",
    )

    assert kept is not None
    assert kept.status == ExcursionStatus.KEPT
    assert discarded is not None
    assert discarded.status == ExcursionStatus.DISCARDED
    payload = planner.get_map_payload()
    assert not any(
        node["label"] == "Windy Hill Greathouse Ruins"
        for node in payload["nodes"]
    )


def test_hallucinated_place_and_source_are_not_rendered_as_facts(tmp_path: Path):
    from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-hallucination", name="Grenada", destination="Grenada")
    unknown = DiscoveryPlace(
        place_id="unknown-place",
        trip_id="trip-hallucination",
        location_key="grenada",
        name="",
        category="fort",
        rank=1,
        lat=None,
        lon=None,
        source_urls=[],
        source_names=[],
    )
    trip.discovery_places = [unknown]
    store.save_trip(trip)

    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip
    rendered = planner._render_discovery_list(trip, "Grenada")

    assert "Unknown" not in rendered
    assert "Source: " not in rendered
    assert "map:" not in rendered
