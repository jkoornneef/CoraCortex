---
goal: "Add reusable vacation trip templates with selective copy and fresh discovery"
version: "1.0"
date_created: 2026-11-28
last_updated: 2026-11-28
owner: "CoraCortex"
status: 'Completed'
tags: [feature, vacation, trip-template, cruise, road-trip, copy, discovery]
---

# Introduction

![Status: Completed](https://img.shields.io/badge/status-Completed-brightgreen)

This plan adds a "Start with a previous trip" workflow that creates a new vacation draft from reusable structure and preferences. It is a template copy, not a booking copy and not an exact itinerary clone. The source trip remains unchanged.

Examples supported by the plan:

- Reuse a 2026 Cape Canaveral cruise's drive, pre-cruise overnight, port, and travel-party preferences for a 2027 cruise with different dates.
- Reuse a Miami embarkation pattern even when the cruise line, ship, number of days, or ports change.
- Keep a previously liked beach for a repeated port while marking other ports as "find alternatives" or "stay on ship."
- Reuse resort, flight, or road-trip preferences without copying old reservations, confirmation numbers, prices, or calendar commitments.

## 1. Requirements & Constraints

- **REQ-001**: The Trips tab must offer "Start from scratch" and "Start with a previous trip."
- **REQ-002**: Selecting a source trip must open a preview before any new trip is created.
- **REQ-003**: Creation must always generate a new trip_id and must not mutate or replace the source trip.
- **REQ-004**: The source trip must remain unchanged after template creation, including status, dates, reservations, bookings, discovery places, and model_extra.
- **REQ-005**: The new trip must copy only explicitly selected reusable sections.
- **REQ-006**: Reusable sections must include at least trip type, travel party, transport mode, origin/start location, pre-cruise or pre-departure overnight pattern, embarkation location pattern, route structure, trip preferences, and port-stop structure.
- **REQ-007**: The new trip must not copy old reservations, confirmation numbers, paid/booked/deferred statuses, prices, flights, rental cars, hotels, restaurant bookings, cruise cabins, ship assignments, or calendar events.
- **REQ-008**: The new trip must not automatically copy old DiscoveryPlace records as new discovery candidates.
- **REQ-009**: Previously liked, kept, discarded, or deferred excursion decisions must be available as reviewable suggestions, not as confirmed plans.
- **REQ-010**: The template preview must let the user choose per port: keep liked excursion, find alternatives, stay on ship, or decide later.
- **REQ-011**: The template preview must let the user change or remove ports, embarkation location, cruise line, ship, duration, destination, and dates before creation.
- **REQ-012**: Hotels, restaurants, flights, rental cars, excursions, and cruise products must remain freshly discovered or manually entered for the new trip.
- **REQ-013**: Existing resort, road-trip, and flight planning behavior must receive the template copy through existing data fields and existing discovery workflows.
- **REQ-014**: The system must clear copied trip state that belongs to a specific itinerary, including ports_of_call, excursions, bookings, reservations, packing_list_doc, and road_trip_id unless the corresponding section is explicitly retained.
- **REQ-015**: The system must set the new trip to initial_planning unless the template workflow explicitly produces a selected later state; default status is active.
- **REQ-016**: New trips must record template provenance in model_extra without exposing source-only fields as general trip facts.
- **REQ-017**: Chat must support a natural-language request to start from a named or most-recent previous trip and must ask for missing source selection.
- **REQ-018**: Workspace actions must expose preview and create operations separately so invalid or cancelled previews cannot create a trip.
- **REQ-019**: Selecting or previewing a template must not change the currently selected trip.
- **REQ-020**: Creating the template must make the new trip selected and must refresh every Vacation workspace surface.
- **SEC-001**: Template creation must copy source data only after obtaining the source trip ID from the persisted TripStore.
- **SEC-002**: Template creation must reject unknown, cancelled, and deleted source trip IDs.
- **SEC-003**: No raw source booking text or source reservation confirmation number may enter the new trip.
- **CON-001**: Trip persistence remains in src/plugins/orchestrators/vacation/store.py and src/plugins/orchestrators/vacation/models.py.
- **CON-002**: The implementation must not copy SQLite rows or JSON wholesale.
- **CON-003**: The implementation must not copy linked RoadTripPlan SQLite documents or calendar events unless a separate explicit road-trip reuse operation is selected.
- **CON-004**: Existing create_trip, switch_trip, activate_trip, archive, cancel, pause, resume, and delete behavior must remain unchanged.
- **CON-005**: The implementation must use uuid4 for the new trip_id.
- **GUD-001**: "Use trip as template" is the user-facing label; "Copy trip" must not imply exact cloning.
- **GUD-002**: The UI must state which sections it will copy and which sections it will rediscover or leave blank.
- **GUD-003**: Every inherited place or excursion decision must have visible source-trip attribution.
- **GUD-004**: LLM calls may extract user choices and text, but code owns which fields are copied and which are excluded.
- **PAT-001**: Template provenance keys use lowercase snake_case.
- **PAT-002**: Status remains a lowercase string in JSON and SQLite.
- **PAT-003**: A new trip is never created until the preview is accepted.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Define deterministic template data and copy semantics.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add a TemplateSection enum or equivalent typed set to src/plugins/orchestrators/vacation/models.py. Sections must include travel_preferences, start_location, transport_pattern, overnight_pattern, embarkation_pattern, route_pattern, cruise_pattern, port_pattern, and excursion_decisions. | | |
| TASK-002 | Add a dataclass named TripTemplateRequest to src/plugins/orchestrators/vacation/models.py. It must contain source_trip_id, name, destination, start_date, end_date, status, and template_sections: list[str]. It must also contain trip_type, travel_party, transport_mode, start_location, ports_of_call, and port_decisions fields in model_extra-compatible plain types. | | |
| TASK-003 | Add TripTemplatePreview and TripTemplateResult dataclasses or equivalent plain structures to src/plugins/orchestrators/vacation/models.py. Preview must contain source, copied_sections, new_candidates, exclusions, and is_ready fields. Result must contain trip_id and selected boolean. | | |
| TASK-004 | Define an explicit copy allowlist and exclusion list in src/plugins/orchestrators/vacation/planner.py. The allowlist must be code-owned and independent of the source object's model_extra values. | | |
| TASK-005 | Define allowed model_extra template keys in src/plugins/orchestrators/vacation/planner.py. Suggested keys are origin, additional_info, preferences, cuisine_preferences, accommodation_preferences, trip_pace, and return_route_pattern. Repeated keys must be copied only when template_sections includes travel_preferences or transport_pattern. | | |

### Implementation Phase 2

- GOAL-002: Implement preview and creation in TripStore and VacationPlannerOrchestrator.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-006 | Add build_trip_template_preview(source_trip_id, requested_sections=None) to src/plugins/orchestrators/vacation/planner.py. It must load the source with self._store.get_trip, reject missing/cancelled/deleted sources, and return a preview without changing _trip or trip_selection. | | |
| TASK-007 | Add create_trip_from_template(source_trip_id, request) to src/plugins/orchestrators/vacation/planner.py. It must call build_trip_template_preview, validate requested dates, name, destination, section names, and port decisions, and then create a new Trip. | | |
| TASK-008 | Implement the copy in new code rather than by copying the source dataclass or calling save_trip on the source object. The new Trip must receive new trip_id and fresh created_at/updated_at metadata; source timestamps must not be copied. | | |
| TASK-009 | Copy only trip_type, travel_party, transport_mode, destination, start_location, and allowed model_extra keys named in TASK-004/TASK-005. Destination may be copied only if user explicitly retains or replaces it in the request. | | |
| TASK-010 | Initialize the new Trip with phase=initial_planning, status=request.status constrained to active or paused, ports_of_call from the request, excursions=[] by default, bookings=[], reservations=[], discovery_places=[], packing_list_doc=None, road_trip_id=None, and itinerary_raw=None. | | |
| TASK-011 | For every requested port_decision, store a code-owned entry in model_extra["template_port_decisions"] containing port, action, source_place_id, source_place_name, and source_trip_id. Valid actions are keep_liked, alternatives, stay_ship, and decide_later. | | |
| TASK-012 | Set model_extra["template_source"] to an object containing source_trip_id, source_name, copied_at ISO UTC, and template_sections. Set model_extra["created_from"] to "trip_template_ui" or "trip_template_chat" according to the entry point. | | |
| TASK-013 | Save the new trip, set it as selected, set self._trip to the new trip, and return the trip through the existing store and planner patterns. | | |
| TASK-014 | Add create_trip_from_template handling to src/plugins/orchestrators/vacation/planner.py.handle_workspace_action and preview_trip_template handling to the same method. | | |
| TASK-015 | Add an action result contract: preview success returns preview payload, preview failure returns success=false and a named error; creation success returns trip_id and selected=true; creation failure returns success=false and no trip_id. | | |

### Implementation Phase 3

- GOAL-003: Add a safe two-step Vacation workspace flow.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-016 | Add "+ Add Trip" behavior in src/main.py that shows a Start from scratch or Start with previous trip choice before opening the existing trip details form. | | |
| TASK-017 | Add a source-trip dropdown to src/main.py populated from TripStore history through planner.get_trip_options or a new template-specific method. Only persisted source trips may be selectable. | | |
| TASK-018 | Add a template preview panel in src/main.py with source trip name, copied sections, excluded fields, proposed dates, destination, port list, and per-port actions. The panel must use code-rendered text and existing trip values rather than free-form LLM prose. | | |
| TASK-019 | Add UI controls for sections: reuse drive/route, reuse overnight pattern, reuse embarkation pattern, reuse travel preferences, reuse cruise/transport pattern, and reuse port structure. | | |
| TASK-020 | Add UI controls for each port: keep liked excursion, find alternatives, stay on ship, or decide later. Ports may be removed and new ports may be entered as text. | | |
| TASK-021 | Wire preview and create buttons to separate handle_workspace_action calls. Preview must call preview_trip_template; Create from template must call create_trip_from_template only after a successful preview. | | |
| TASK-022 | Add a Cancel button that closes the preview/editor without changing the selected trip. | | |
| TASK-023 | Update vacation_trip_create or replace it with a template-aware form only if existing Gradio output contracts remain valid. Switching/create actions must refresh overview, itinerary, discovery, map, reservations, checklist, and comparison surfaces. | | |

### Implementation Phase 4

- GOAL-004: Add chat intent and confirmation behavior.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-024 | In src/plugins/orchestrators/vacation/planner.py.handle_message, recognize create/start/plan requests containing a previous trip name or phrases including "last trip," "previous trip," "use as template," "copy trip," or "start with." | | |
| TASK-025 | When source trip selection is ambiguous or missing, return OrchestratorResponse needs_input=True with a persisted source-trip choice; do not create a trip. | | |
| TASK-026 | For an identified source, render a concise preview reply naming source, retained sections, changed/blank fields, and proposed rediscovery scope. Ask for explicit confirm, edit, or cancel. | | |
| TASK-027 | Maintain pending template state in a planner field separate from existing pending deletion, archive, hotel, meal, discovery, or overnight choices. Store source_trip_id, proposed request, and response_turn state only. | | |
| TASK-028 | Add only explicit confirmation values such as "create template," "yes, create it," or a workspace Create action to call create_trip_from_template. Any unrelated typed text must fall through to normal planner handling or edit the pending request without copying. | | |
| TASK-029 | Add a "start fresh" response that cancels template state and invokes the existing create_trip flow. | | |
| TASK-030 | Keep preview and pending state isolated by conversation so a second conversation cannot confirm or read another conversation's template. | | |

### Implementation Phase 5

- GOAL-005: Integrate port decisions with discovery and itinerary surfaces.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-031 | Render model_extra["template_port_decisions"] in the Discovery or Itinerary workspace view as source-attributed choices. Never render a source decision as a new confirmed booking or kept reservation. | ✅ | 2026-11-28 |
| TASK-032 | For action=keep_liked, use source place name and source place ID only as a preference seed. Discovery must find current, source-backed candidates and must preserve an explicit human confirm step. | ✅ | 2026-11-28 |
| TASK-033 | For action=alternatives, exclude or demote the previously chosen source place in discovery ranking and find alternative candidates for the selected port. | ✅ | 2026-11-28 |
| TASK-034 | For action=stay_ship, create no excursion discovery candidate for that port and record the explicit ship-day choice in model_extra. | ✅ | 2026-11-28 |
| TASK-035 | For action=decide_later, show the port without a recommendation and do not add a DiscoveryPlace or reservation. | ✅ | 2026-11-28 |
| TASK-036 | Exclude source trip DiscoveryPlace records from direct copying, but use only user-kept or user-liked records as reviewable preference seeds. | ✅ | 2026-11-28 |
| TASK-037 | If a linked road_trip_id is retained, reuse only the route pattern. Do not copy or select the old road-trip plan or its stop IDs until a separate road-trip reuse operation is implemented. | ✅ | 2026-11-28 |

### Implementation Phase 6

- GOAL-006: Add tests and verification.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-038 | Add unit tests in tests/test_vacation_lifecycle.py for template preview and creation with a new trip_id. | ✅ | 2026-11-28 |
| TASK-039 | Add unit tests in tests/test_vacation_planner.py for chat missing-source, named-source, preview, confirm, edit, cancel, and start-fresh flows. | ✅ | 2026-11-28 |
| TASK-040 | Add workspace action tests in tests/test_vacation_lifecycle.py for preview-only, create-only, preview-then-create, and failed validation behavior. | ✅ | 2026-11-28 |
| TASK-041 | Add a full UI-to-store test with the existing Gradio callback pattern or the smallest browser-independent equivalent. | ✅ | 2026-11-28 |
| TASK-042 | Run focused pytest for tests/test_vacation_lifecycle.py and tests/test_vacation_planner.py. | ✅ | 2026-11-28 |
| TASK-043 | Run relevant existing tests for excursion discovery and road-trip wiring if template behavior touches discovery or route IDs. | ✅ | 2026-11-28 |
| TASK-044 | Run the smallest existing Vacation Planner test command that covers lifecycle, discovery, and template behavior before completion. | ✅ | 2026-11-28 |

## 3. Alternatives

- **ALT-001**: Exact copy of the complete Trip JSON. Rejected because old bookings, prices, confirmation numbers, statuses, cabin details, and calendar facts would become false or unsafe context.
- **ALT-002**: Copy source reservations and mark them tentative. Rejected because confirmation numbers and vendor commitments must never be inherited accidentally.
- **ALT-003**: Copy source DiscoveryPlace rows unchanged. Rejected because places and opening information may be stale and statuses belong to the old trip.
- **ALT-004**: Automatically carry every old excursion. Rejected because repeated ports and changed cruise preferences require independent decisions.
- **ALT-005**: Start all new trips blank. Rejected because previous-trip structure and learned preferences significantly reduce setup.
- **ALT-006**: Create a separate template database. Rejected because TripStore and Trip.model_extra can preserve provenance and template decisions with the existing lifecycle model.
- **ALT-007**: Copy old road-trip plan rows automatically. Rejected because road-trip plans may contain dated stops and calendar links; route structure can be reused only through new discovery.
- **ALT-008**: Let the LLM decide copy fields. Rejected because code must enforce the allowlist and exclusions.

## 4. Dependencies

- **DEP-001**: src/plugins/orchestrators/vacation/models.py.
- **DEP-002**: src/plugins/orchestrators/vacation/store.py.
- **DEP-003**: src/plugins/orchestrators/vacation/planner.py.
- **DEP-004**: src/plugins/orchestrators/vacation/discovery_excursions.py.
- **DEP-005**: src/plugins/orchestrators/vacation/discovery.py.
- **DEP-006**: src/plugins/orchestrators/vacation/comparison.py.
- **DEP-007**: src/main.py's Vacation Expert workspace.
- **DEP-008**: tests/test_vacation_lifecycle.py.
- **DEP-009**: tests/test_vacation_planner.py.
- **DEP-010**: tests/test_excursion_discovery.py.
- **DEP-011**: tests/test_vacation_stay_choice.py.
- **DEP-012**: Existing TripStatus, Reservation, ReservationStatus, DiscoveryPlace, and ExcursionStatus enums.

## 5. Files

- **FILE-001**: src/plugins/orchestrators/vacation/models.py - Add template request, preview/result types, and template section definitions.
- **FILE-002**: src/plugins/orchestrators/vacation/planner.py - Add preview, copy allowlist, new-trip creation, workspace actions, chat intent, and pending-template state.
- **FILE-003**: src/plugins/orchestrators/vacation/store.py - Use existing get_trip/list_trips/save_trip APIs; no new template table is required for the initial implementation.
- **FILE-004**: src/plugins/orchestrators/vacation/discovery_excursions.py - Consume template port decisions for keep, alternatives, ship-day, and defer behavior.
- **FILE-005**: src/main.py - Add source selection, preview panel, section controls, port choices, and create/cancel callbacks.
- **FILE-006**: tests/test_vacation_lifecycle.py - Test store/policy/template lifecycle behavior.
- **FILE-007**: tests/test_vacation_planner.py - Test chat/workspace/template behavior.
- **FILE-008**: tests/test_excursion_discovery.py - Test template port decisions do not become accidental bookings or direct copies.
- **FILE-009**: plan/feature-vacation-trip-template-1.md - This implementation plan.
- **FILE-010**: src/llm/plan_render.py - Normalize route-boundary start labels to `(onward)` when no overnight stop exists.
- **FILE-011**: src/plugins/skills/road_trip_planner.py - Persist only explicit overnight boundary labels and normalize dict summary start labels.
- **FILE-012**: tests/test_vacation_planner.py - Accept current action-classifier keyword arguments and retain the `(onward)` road-trip rendering contract.

## 6. Testing

- **TEST-001**: Create a source trip with reservations, bookings, discovery places, road_trip_id, and packing_list_doc. Preview it. Assert source fields remain unchanged and no trip_selection change occurs.
- **TEST-002**: Create a template. Assert a uuid4 trip_id is produced and differs from the source ID.
- **TEST-003**: Assert the new trip has phase initial_planning and status active or paused according to the request.
- **TEST-004**: Assert ports_of_call equals the edited request, and old source ports are not included unless retained or re-entered.
- **TEST-005**: Assert excursions=[], bookings=[], reservations=[], discovery_places=[], packing_list_doc=None, road_trip_id=None, and itinerary_raw=None in the default template.
- **TEST-006**: Assert no source reservation, confirmation_number, source booking, old price, or source raw_text is present in the new trip.
- **TEST-007**: Assert allowed trip_type, travel_party, transport_mode, and allowed model_extra preferences are copied only for selected sections.
- **TEST-008**: Assert destination/start_date/end_date use the new request values rather than source values.
- **TEST-009**: Assert model_extra["template_source"]["source_trip_id"] equals the source and model_extra["template_port_decisions"] contains only valid actions.
- **TEST-010**: For keep_liked, assert the source place is not copied as a DiscoveryPlace and is represented only as a preference seed.
- **TEST-011**: For alternatives, assert source place ID/name is used only for demotion or exclusion, and no source place record is copied.
- **TEST-012**: For stay_ship, assert no DiscoveryPlace is created for that port and ship-day choice is recorded.
- **TEST-013**: For decide_later, assert no DiscoveryPlace or reservation is created for that port.
- **TEST-014**: Assert selecting or previewing a source trip does not change currently selected trip.
- **TEST-015**: Assert accepting creation selects the new trip and refreshes all Vacation surfaces.
- **TEST-016**: Assert cancelled/deleted/missing source IDs fail preview and creation.
- **TEST-017**: Assert unknown template section names and invalid port actions fail validation.
- **TEST-018**: Assert chat "start fresh" calls create_trip and does not carry template provenance or source decisions.
- **TEST-019**: Assert chat confirmation without a pending template returns a safe needs-input or missing-template response.
- **TEST-020**: Assert cancelling the preview leaves both source and selected trip unchanged.
- **TEST-021**: Assert the source trip remains unchanged after template creation in TripStore and in the in-memory planner.
- **TEST-022**: Assert an existing create_trip workflow still works without a source template.
- **TEST-023**: Assert switching trips after template creation continues to use existing selection behavior.
- **TEST-024**: Assert old route or road-trip IDs are not activated unless a separate route-retention operation explicitly selects them.

### Verification Evidence

- **VERIFIED-001**: 2026-11-28 - 16 focused lifecycle/template tests passed in tests/test_vacation_lifecycle.py.
- **VERIFIED-002**: 2026-11-28 - Pylance reports no syntax or diagnostic errors in models.py, planner.py, src/main.py, or test_vacation_lifecycle.py.
- **VERIFIED-003**: 2026-11-28 - The broad tests/test_vacation_planner.py run completed with 163 passing tests and 2 failures.
- **VERIFIED-004**: 2026-11-28 - The remaining broad-suite failures are isolated to an existing action-classifier test stub signature mismatch and an existing road-trip "onward" rendering expectation.
- **VERIFIED-005**: 2026-11-28 - 39 focused lifecycle and excursion-discovery tests passed after per-port template decision integration.
- **VERIFIED-006**: 2026-11-28 - 42 focused lifecycle and excursion-discovery tests passed after chat edit/cancel/start-fresh and workspace preview/create coverage.
- **VERIFIED-007**: 2026-11-28 - 43 focused lifecycle and excursion-discovery tests passed after multi-port UI/chat integration.
- **VERIFIED-008**: 2026-11-28 - 165 tests passed in tests/test_vacation_planner.py after road-trip boundary-label and classifier compatibility fixes.

## 7. Risks & Assumptions

- **RISK-001**: Reusing model_extra without an allowlist could copy stale booking or itinerary data. Mitigation: copy named keys only through TASK-004 and TASK-005.
- **RISK-002**: Reusing a source place as a kept excursion could be mistaken for a confirmed or current offer. Mitigation: mark all kept results as preference seeds requiring fresh discovery and confirmation.
- **RISK-003**: A repeated island could incorrectly inherit an old stay-on-ship choice. Mitigation: port decisions are per new trip and require explicit user review.
- **RISK-004**: Cruise line or port changes could leave copied overnight or route assumptions inaccurate. Mitigation: preview every reusable route/embarkation section and leave fields editable.
- **RISK-005**: Road-trip IDs could accidentally activate an old plan. Mitigation: road_trip_id remains blank unless a separate future operation explicitly retains a route.
- **RISK-006**: Chat and workspace pending state could confirm the wrong trip. Mitigation: pending template state is separate and source_trip_id is validated again at creation.
- **RISK-007**: Users could expect old hotel/restaurant names to remain. Mitigation: UI must show that bookings are excluded and candidates will be rediscovered.
- **RISK-008**: Large model_extra objects could contain unrecognized source facts. Mitigation: copy no unknown keys and preserve unknown source data only on the source trip.
- **RISK-009**: The preview could become stale before creation. Mitigation: reload the source trip immediately during creation and reject missing/invalid source IDs.
- **ASSUMPTION-001**: Source trip history is available through TripStore.list_trips.
- **ASSUMPTION-002**: Initial implementation may store template provenance and port decisions in Trip.model_extra.
- **ASSUMPTION-003**: Cruise, resort, and flight vacations share enough of Trip and Reservation models for section-based reuse.
- **ASSUMPTION-004**: A user will explicitly confirm template creation after preview.
- **ASSUMPTION-005**: Fresh discovery is expected to replace hotels, restaurants, flights, rental cars, and excursion candidates.

## 8. Related Specifications / Further Reading

- [Vacation lifecycle and multi-trip implementation plan](/L:/CoraCortex/plan/feature-vacation-lifecycle-multitrip-1.md)
- [Excursion discovery implementation plan](/L:/CoraCortex/plan/feature-excursion-discovery-1.md)
- [Vacation Planner overview](/L:/CoraCortex/notes/vacation_planner_overview.md)
- [CoraCortex plugin design guide](/L:/CoraCortex/docs/PLUGIN-GUIDE.md)
