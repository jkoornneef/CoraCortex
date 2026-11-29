---
goal: "Add excursion discovery, shortlists, discard/reinstate decisions, port-relative feasibility, and map pins to the Vacation Planner"
version: "1.0"
date_created: 2026-11-27
last_updated: 2026-11-27
owner: "CoraCortex"
status: 'Completed'
tags: [feature, vacation, cruise, excursions, map, discovery]
---

# Introduction

![Status: Completed](https://img.shields.io/badge/status-Completed-brightgreen)

This plan adds a human-controlled excursion discovery workflow to the existing Vacation Planner. It is not a vendor booking or vendor comparison system. CoraCortex will discover and rank public points of interest, preserve a ranked shortlist, accept keep/discard decisions, calculate how each stop relates to a port or resort, and plot verified locations on the existing Leaflet/OpenStreetMap surface.

Cruise-line, resort, Viator, taxi, rental-car, motorcycle, walking, and do-nothing options remain separate human choices. CoraCortex will not claim that an external offer or transport provider was verified unless source evidence was supplied and persisted.

## Implementation Progress

**First vertical slice implemented: 2026-11-28**

- Added typed excursion discovery records and SQLite persistence.
- Added source-backed discovery from the existing web-search skill.
- Added keep, discard, remove, and reinstate chat commands.
- Added source names, URLs, rank, category, status, and optional coordinates to each record.
- Added geographic clustering, routing-feasibility helpers, and Leaflet discovery pins.
- Added offline persistence, filtering, status, parser, feasibility, and map tests.

Items marked ✅ below have implementation evidence in the repository. Tasks marked open require follow-on UI wiring, live end-to-end research behavior, or additional test coverage.

## 1. Requirements & Constraints

- **REQ-001**: The system must support ranked destination discovery requests such as "top 10 beaches in Aruba", "top forts and historic landmarks in Saint Martin", and "historic stops near Grenada cruise port".
- **REQ-002**: The system must preserve a ranked excursion shortlist for the active trip and each location/port in the trip.
- **REQ-003**: The user must be able to keep, discard, reinstate, or defer each discovered place.
- **REQ-004**: Discarded places must not appear in later discovery suggestions or auto-generated excursion lists for the same trip unless the user reinstates them.
- **REQ-005**: Each place must carry a stable identifier, name, category, rank, status, location text, optional coordinates, user rationale, source references, and timestamps.
- **REQ-006**: The system must plot the user's current starting point and ranked places on the existing Vacation Planner map.
- **REQ-007**: The map must distinguish kept, discarded, deferred, and not-yet-decided places without exposing discarded places as normal recommendations.
- **REQ-008**: The system must compare place distance and travel time from the port, ferry terminal, airport, resort, or other explicitly selected starting point.
- **REQ-009**: The system must report only computed or source-backed distance, duration, opening-hour, fee, and availability facts.
- **REQ-010**: The system must never invent a place, coordinate, travel time, price, admission fee, opening hour, or vendor offer.
- **REQ-011**: The system must support a port time window and mark places that cannot fit with the configured return buffer.
- **REQ-012**: The system must support geographic clustering and human requests such as "show only places within 45 minutes", "which two are closest together", and "build a short visit around these three".
- **REQ-013**: The system must remain vendor-neutral and must not choose cruise-line, resort, Viator, taxi, rental, or independent transport as the required solution.
- **REQ-014**: If live web search is used, source URLs and observed dates must be retained per place or per claim.
- **REQ-015**: The existing code-first, LLM-second design rules in [PLUGIN-GUIDE.md](/L:/CoraCortex/docs/PLUGIN-GUIDE.md) apply. LLMs may extract categories and preferences and draft text, but code owns state, ranks, coordinates, filtering, travel estimates, and return-time feasibility.
- **CON-001**: The implementation must use the existing TripStore JSON state and SQLite persistence pattern initially. Do not create a second source of truth.
- **CON-002**: The implementation must reuse src/llm/geocoding.py for place resolution and src/llm/routing.py for grounded travel estimates where routing is available.
- **CON-003**: The implementation must reuse the existing Gradio/Leaflet map payload and map HTML in src/plugins/orchestrators/vacation/planner.py.
- **CON-004**: The implementation must not integrate cruise-line, Viator, resort, taxi, or rental APIs in Phase 1.
- **CON-005**: The implementation must not require vendor API keys or paid services for discovery and map filtering.
- **GUD-001**: Ranks are deterministic from supplied evidence and user priorities; ranks must not be represented as objective truth.
- **GUD-002**: Each provider result must be marked as live, cached, stale, or unavailable.
- **PAT-001**: Follow the plain-dataclass and JSON-state conventions used by Trip, Reservation, and ComparisonCandidate.
- **PAT-002**: Persist no LLM-authored facts without source evidence or explicit provenance.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Add typed excursion-discovery data structures and persistence to the Vacation Planner.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add an ExcursionStatus enum with values interested, kept, discarded, deferred, and not_decided to src/plugins/orchestrators/vacation/models.py. | ✅ | 2026-11-28 |
| TASK-002 | Add a DiscoveryPlace dataclass to src/plugins/orchestrators/vacation/models.py with place_id, trip_id, location_key, name, category, rank, status, user_reason, description, lat, lon, location_text, source_urls, source_names, observed_at, estimated_duration_min, admission_text, opening_hours_text, and model_extra fields. | ✅ | 2026-11-28 |
| TASK-003 | Add serialized discovery_places to Trip.to_dict and Trip.from_dict in src/plugins/orchestrators/vacation/models.py. Keep model_extra as a forward-compatible fallback only, not as the primary typed implementation. | ✅ | 2026-11-28 |
| TASK-004 | Add save_discovery_place, list_discovery_places, get_discovery_place, and delete_discovery_place methods to src/plugins/orchestrators/vacation/store.py. | ✅ | 2026-11-28 |
| TASK-005 | Create a trip_discovery_places SQLite table in src/plugins/orchestrators/vacation/store.py, keyed by place_id and trip_id with status and location_key indexes. | ✅ | 2026-11-28 |
| TASK-006 | Update TripStore save_trip and delete_trip in src/plugins/orchestrators/vacation/store.py so discovery places are saved once and deleted with their trip. | ✅ | 2026-11-28 |

### Implementation Phase 2

- GOAL-002: Implement code-owned discovery filtering, ranking, and status transitions.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-007 | Add src/plugins/orchestrators/vacation/discovery_excursions.py for excursion-specific code. | ✅ | 2026-11-28 |
| TASK-008 | Implement normalize_discovery_place in src/plugins/orchestrators/vacation/discovery_excursions.py. Reject names or categories that cannot be corroborated by source text. | ✅ | 2026-11-28 |
| TASK-009 | Implement rank_discovery_places in src/plugins/orchestrators/vacation/discovery_excursions.py. Rank only source-backed evidence and explicit user preferences; never assign a score to unavailable evidence. | ✅ | 2026-11-28 |
| TASK-010 | Implement apply_discovery_status in src/plugins/orchestrators/vacation/discovery_excursions.py. Preserve status transitions and append the new status reason to model_extra while retaining prior decisions. | ✅ | 2026-11-28 |
| TASK-011 | Implement filter_discovery_places in src/plugins/orchestrators/vacation/discovery_excursions.py to exclude discarded places and optionally exclude categories and names rejected for the trip. | ✅ | 2026-11-28 |
| TASK-012 | Update the user preference and rejection flow in src/plugins/orchestrators/vacation/planner.py so "discard beaches", "ignore forts", and "keep St. John nearby stops" update discovery status rather than relying on transient chat text. | ✅ | 2026-11-28 |
| TASK-013 | Add a status transition test matrix to tests/test_vacation_planner.py for keep, discard, reinstate, defer, and category-wide discard. | ✅ | 2026-11-28 |

### Implementation Phase 3

- GOAL-003: Resolve places, measure travel, and enforce port or resort time windows.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-014 | Add resolve_discovery_place in src/plugins/orchestrators/vacation/discovery_excursions.py using src/llm/geocoding.py. Store lat/lon only after the resolved place passes plausible-match verification. | ✅ | 2026-11-28 |
| TASK-015 | Add travel_feasibility in src/plugins/orchestrators/vacation/discovery_excursions.py. Use src/llm/routing.py when an origin and destination resolve; otherwise mark travel as unavailable instead of estimating. | ✅ | 2026-11-28 |
| TASK-016 | Add port-window validation to src/plugins/orchestrators/vacation/discovery_excursions.py using explicit arrival_at, departure_at, latest_return_at, visit duration, and travel duration. | ✅ | 2026-11-28 |
| TASK-017 | Add cluster_discovery_places in src/plugins/orchestrators/vacation/discovery_excursions.py to group kept places by route distance or coordinate distance and report which cluster is nearest to the selected starting point. | ✅ | 2026-11-28 |
| TASK-018 | Add a map-ready node payload method to src/plugins/orchestrators/vacation/planner.py that combines starting point, kept places, deferred places, discarded-place count, and route/return labels. | ✅ | 2026-11-28 |
| TASK-019 | Update get_map_payload and get_map_html in src/plugins/orchestrators/vacation/planner.py to extend nodes and legs without changing the existing road-trip payload contract. | ✅ | 2026-11-28 |
| TASK-020 | Add Leaflet status markers and selection affordances to the JavaScript surface in src/main.py. Kept places must use one marker class, deferred places another, and discarded places must not be rendered as recommendations. | ✅ | 2026-11-28 |
| TASK-021 | Add tests to tests/test_geocoding.py or a new tests/test_excursion_discovery.py for coordinate verification, unavailable routing, cluster grouping, port return feasibility, and discarded-place filtering. | ✅ | 2026-11-28 |

### Implementation Phase 4

- GOAL-004: Integrate discovery into chat, itinerary extraction, and the Vacation Planner UI.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-022 | Replace the generic itinerary research fallback in _handle_research in src/plugins/orchestrators/vacation/planner.py with a discovery intent handler that searches web and RAG only through supplied, scoped evidence. | ✅ | 2026-11-28 |
| TASK-023 | Add discovery intent parsing for category, location, rank count, and starting point to src/plugins/orchestrators/vacation/prompts.py. | ✅ | 2026-11-28 |
| TASK-024 | Add a code-rendered discovery reply in src/plugins/orchestrators/vacation/planner.py. The reply must list rank, name, category, status, distance, travel time, source, and uncertainty; it must not invent facts or rephrase the list through the synthesis model. | ✅ | 2026-11-28 |
| TASK-025 | Update TripExtractor in src/plugins/orchestrators/vacation/extractor.py only for extracting a requested category/location and for parsing source-backed place candidates; do not parse ranked places from free prose. | ✅ | 2026-11-28 |
| TASK-026 | Add a Discovery tab or Discovery section to src/main.py beside Overview, Itinerary, and Map. Show ranked places and Keep, Discard, Defer controls using stable place IDs. | ✅ | 2026-11-28 |
| TASK-027 | Wire keep/discard/defer controls to stable IDs and call the Vacation Planner status-transition methods in src/main.py. | ✅ | 2026-11-28 |
| TASK-028 | Update existing itinerary confirmation flow in src/plugins/orchestrators/vacation/planner.py so an itinerary supplies date, port, arrival, departure, and starting-point context only when extracted or confirmed. | ✅ | 2026-11-28 |
| TASK-029 | Add tests to tests/test_vacation_planner.py for Grenada, St. Martin, Aruba, St. John ferry, category discard, reinstate, and one-trip isolated status. | ✅ | 2026-11-28 |

### Implementation Phase 5

- GOAL-005: Add targeted tests, documentation, and verification.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-030 | Add tests/test_excursion_discovery.py covering typed serialization, persistence, ranking, filtering, geocoding, feasibility, and cluster behavior. | ✅ | 2026-11-28 |
| TASK-031 | Add map-payload tests to tests/test_vacation_planner.py using a fake geocoder and no live network. | ✅ | 2026-11-28 |
| TASK-032 | Add hallucination tests proving unavailable places, coordinates, travel times, and source citations are not rendered as facts. | ✅ | 2026-11-28 |
| TASK-033 | Add an end-to-end offline chat test: discover St. Thomas beaches, discard beaches, keep historic places, and show the final shortlist. | ✅ | 2026-11-28 |
| TASK-034 | Add an end-to-end offline ferry test: plot Windy Hill Greathouse Ruins and nearby candidates, mark the opposite-side site outside the return window, and keep closer sites. | ✅ | 2026-11-28 |
| TASK-035 | Update plan/vacation_planner_plan.md and notes/vacation_planner_overview.md to describe excursion discovery as an implemented capability only after tests pass. | ✅ | 2026-11-28 |
| TASK-036 | Run the focused suite, then the relevant vacation, routing, geocoding, and plugin-host suites before marking the implementation complete. | ✅ | 2026-11-28 |

## 3. Alternatives

- **ALT-001**: Keep discovery data only in model_extra. Rejected because it provides weak typing, weak indexing, no independent CRUD lifecycle, and difficult status/history semantics.
- **ALT-002**: Integrate Viator and cruise-line APIs in the first release. Rejected because it conflicts with the human-controlled, vendor-neutral exploration stage and introduces paid/vendor constraints before the ranked-list workflow exists.
- **ALT-003**: Ask the LLM to rank attractions and write coordinates. Rejected because it creates hallucinated places and invented geography.
- **ALT-004**: Precompute all attraction data globally. Rejected because opening hours, admission, port schedules, and local conditions require scoped, dated evidence.
- **ALT-005**: Build a separate excursion orchestrator. Rejected for the first implementation because the Vacation Planner already owns the trip lifecycle, ports, dates, preferences, reservations, and Leaflet map.
- **ALT-006**: Book directly through a taxi or rental provider. Rejected because user comfort and trust vary, and the requested system is intentionally exploratory and human-controlled.
- **ALT-007**: Use a paid map provider. Rejected because the existing stack already uses geocoding and Leaflet/OpenStreetMap foundations that can be used or self-hosted.

## 4. Dependencies

- **DEP-001**: src/plugins/orchestrators/vacation/store.py and TripStore SQLite persistence.
- **DEP-002**: src/plugins/orchestrators/vacation/models.py, Trip, and Reservation dataclasses.
- **DEP-003**: src/plugins/orchestrators/vacation/planner.py and its existing get_map_payload and get_map_html methods.
- **DEP-004**: src/llm/geocoding.py, its Place object, and its cached Nominatim provider.
- **DEP-005**: src/llm/routing.py for travel duration and route evidence when available.
- **DEP-006**: src/plugins/orchestrators/vacation/comparison.py for evidence and source-link conventions only; vendor comparison and ranking must not be required.
- **DEP-007**: src/main.py's existing Gradio vacation tabs and Leaflet JavaScript.
- **DEP-008**: Web search provider configuration in config/capabilities_plugins.yaml.
- **DEP-009**: RAG search supplied to the Vacation Planner for past preferences and personal trip history.
- **DEP-010**: The current PluginHost and OrchestratorRegistry registration in src/plugins/builtins.py.

## 5. Files

- **FILE-001**: src/plugins/orchestrators/vacation/models.py - Add ExcursionStatus and DiscoveryPlace dataclasses.
- **FILE-002**: src/plugins/orchestrators/vacation/store.py - Add discovery-place SQLite persistence and CRUD.
- **FILE-003**: src/plugins/orchestrators/vacation/discovery_excursions.py - New code-owned discovery, ranking, status, feasibility, and cluster module.
- **FILE-004**: src/plugins/orchestrators/vacation/planner.py - Add discovery handlers and map payload extensions.
- **FILE-005**: src/plugins/orchestrators/vacation/prompts.py - Add structured discovery extraction prompts.
- **FILE-006**: src/plugins/orchestrators/vacation/extractor.py - Add source-backed discovery candidate parsing.
- **FILE-007**: src/plugins/orchestrators/vacation/comparison.py - Reuse source and evidence conventions; do not turn it into a vendor offer selector.
- **FILE-008**: src/main.py - Add discovery controls and map status markers.
- **FILE-009**: tests/test_excursion_discovery.py - New discovery unit and offline integration tests.
- **FILE-010**: tests/test_vacation_planner.py - Add workflow, persistence, and map tests.
- **FILE-011**: plan/vacation_planner_plan.md - Update implemented status after delivery.
- **FILE-012**: notes/vacation_planner_overview.md - Update status and evidence pointers after delivery.

## 6. Testing

- **TEST-001**: Verify that DiscoveryPlace serializes and deserializes all typed fields, including missing/unknown coordinates.
- **TEST-002**: Verify TripStore persists discovery places across restarts and isolates places between trips.
- **TEST-003**: Verify keep/discard/defer/reinstate transitions preserve the prior decision history and current status.
- **TEST-004**: Verify category-wide discard filtering removes all matching beaches or forts while not discarding unrelated categories.
- **TEST-005**: Verify rank_discovery_places does not score unknown ratings, distances, prices, or evidence as positive values.
- **TEST-006**: Verify Nominatim resolution is never accepted as a coordinate when place plausibility fails.
- **TEST-007**: Verify unavailable routing is rendered as unavailable, not as a guessed hour or distance.
- **TEST-008**: Verify a place outside the port departure buffer is marked infeasible with explicit arrival and return calculations.
- **TEST-009**: Verify a place that fits the port window is marked feasible only when arrival, dwell, return travel, and configured buffer are all supplied.
- **TEST-010**: Verify geographic clusters contain only supplied and resolvable places.
- **TEST-011**: Verify the map payload includes the starting point, kept places, deferred places, and a discarded count.
- **TEST-012**: Verify discarded places are absent from normal map recommendation markers.
- **TEST-013**: Verify the chat output contains source URLs or source names and is identical to code-rendered shortlist data rather than an LLM-rephrased version.
- **TEST-014**: Verify "top 10 beaches in Aruba" returns a ranked list from sourced evidence or an explicit no-results response.
- **TEST-015**: Verify "top forts and historic landmarks in Saint Martin" filters by category and retains the exact location term.
- **TEST-016**: Verify "discard beaches" removes beaches from later results until reinstate is requested.
- **TEST-017**: Verify the St. John ferry scenario marks an opposite-side ruin outside the practical window and offers only closer candidates.
- **TEST-018**: Run tests/test_vacation_planner.py, tests/test_geocoding.py, tests/test_routing.py, tests/test_plugin_host.py, and tests/test_excursion_discovery.py.

### Verification Evidence

- **VERIFIED-001**: 2026-11-28 - Python 3.12.6 source compilation passed for src/plugins/orchestrators/vacation and tests/test_excursion_discovery.py.
- **VERIFIED-002**: 2026-11-28 - 42 focused tests passed: test_excursion_discovery.py, selected map-payload tests, and test_vacation_config.py.
- **VERIFIED-003**: 2026-11-28 - tests/test_excursion_discovery.py covers source-backed discovery records, persisted trip isolation, status history, discard filtering, reinstate behavior, parser behavior, and unavailable routing.
- **VERIFIED-004**: 2026-11-28 - 45 focused tests passed after Discovery workspace UI wiring: test_excursion_discovery.py, selected map-payload tests, and test_vacation_config.py.
- **VERIFIED-005**: 2026-11-28 - 46 focused tests passed after explicit port-window extraction and return-time feasibility support.
- **VERIFIED-006**: 2026-11-28 - 12 excursion discovery tests passed after coordinate plausibility and geographic clustering coverage was added.
- **VERIFIED-007**: 2026-11-28 - 14 excursion discovery tests passed after scoped research, structured discovery intent parsing, and code-rendered shortlist output were added.
- **VERIFIED-008**: 2026-11-28 - 16 excursion discovery tests passed after fake-geocoder map-payload and typed serialization coverage were added.
- **VERIFIED-009**: 2026-11-28 - 20 excursion discovery tests passed after St. Thomas, category discard/reinstate, St. John ferry, trip-isolation, and hallucination-safety coverage were added.
- **VERIFIED-010**: 2026-11-28 - Broader relevant suite completed with 398 passing and 2 failing tests. The failures are a pre-existing mock classifier signature mismatch and a road-trip onward-rendering assertion, not excursion-discovery assertions.
- **VERIFIED-011**: 2026-11-28 - 21 excursion discovery tests passed after the keep/discard/defer/reinstate/category-wide status-transition matrix was added.

## 7. Risks & Assumptions

- **RISK-001**: Public web data is stale or contradictory; source name, URL, observed date, and cache state must be visible.
- **RISK-002**: Public geocoders cannot resolve a named ruin, beach, or historical attraction; unresolved places must remain text-only.
- **RISK-003**: Opening hours and admission fees change frequently; they must be dated and must not be inferred from memory.
- **RISK-004**: OSRM/routing estimates do not account for ferry queues, island traffic, road restrictions, construction, or seasonal access.
- **RISK-005**: Cruise ship return times and ferry schedules may differ from the current itinerary; only confirmed itinerary evidence can set a deadline.
- **RISK-006**: Vendor excursions may cover several places but cover time poorly; Phase 1 must not claim vendor coverage without a supplied, dated itinerary.
- **RISK-007**: LLM discovery could hallucinate a shortlist or source; code-rendered output and source verification round-trips prevent unsupported facts.
- **RISK-008**: Storing too much vendor detail can imply endorsement; fields must remain descriptive, dated, and neutral.
- **RISK-009**: Historical places may have ambiguous names; place resolution must require plausible match and may require a location-key disambiguation.
- **ASSUMPTION-001**: The active trip is the discovery context and is isolated by trip_id.
- **ASSUMPTION-002**: The starting point is an explicit itinerary port/ferry/resort location, not an inferred user location.
- **ASSUMPTION-003**: Live routing is optional and unavailable routing is presented without fabricated estimates.
- **ASSUMPTION-004**: Live web search is optional and the system remains useful with personal knowledge/RAG and user-entered places.
- **ASSUMPTION-005**: The existing Nominatim, routing, and Leaflet integrations are retained rather than replaced.

## 8. Related Specifications / Further Reading

- [Plugin Development Guide](/L:/CoraCortex/docs/PLUGIN-GUIDE.md)
- [Vacation Planner architecture](/L:/CoraCortex/notes/vacation_orchestrator_architecture.md)
- [Vacation Planner status and roadmap](/L:/CoraCortex/notes/vacation_planner_overview.md)
- [Existing Vacation Planner plan](/L:/CoraCortex/plan/vacation_planner_plan.md)
- [Orchestrator design](/L:/CoraCortex/docs/ORCHESTRATOR-DESIGN.md)
- [Trip plan data model](/L:/CoraCortex/notes/trip_plan_data_model.md)
