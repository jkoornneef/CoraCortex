---
goal: "Add Vacation Planner cancellation, pause, resume, archive, delete, and multi-trip switching"
version: "1.0"
date_created: 2026-11-28
last_updated: 2026-11-28
owner: "CoraCortex"
status: 'Completed'
tags: [feature, vacation, lifecycle, archive, cancellation, multi-trip]
---

# Introduction

![Status: Completed](https://img.shields.io/badge/status-Completed-brightgreen)

This plan adds lifecycle and multi-trip management to the Vacation Planner. A trip can be active, paused, cancelled, or completed/archived. Active planning trips remain independently selectable. The system does not delete trips automatically after their dates.

Pause means planning is intentionally deferred. Resume changes the same trip back to active. Cancel means the trip will not happen and keeps a cancellaton record. Archive means completed travel or planning is retained in history. Delete requires explicit confirmation and permanently removes trip-linked data.

## 1. Requirements & Constraints

- **REQ-001**: The system must support active, paused, cancelled, post_trip, and completed trip statuses.
- **REQ-002**: Cancelled, paused, and completed trips must remain in trip history unless explicitly deleted.
- **REQ-003**: The system must not automatically delete or archive a trip when its end date passes.
- **REQ-004**: The system must offer cancellation, pause, resume, archive, and confirmed delete actions in chat and the Vacation workspace.
- **REQ-005**: Cancellation and archive must preserve trip data, reservations, discovery places, notes, and source evidence.
- **REQ-006**: Cancellation must stop scheduled active check-ins and future reminder side effects for the cancelled trip.
- **REQ-007**: Pause must stop scheduling future reminder side effects until the trip is resumed.
- **REQ-008**: Resume must restore the trip to active without deleting or rewriting its existing plan.
- **REQ-009**: Delete must require explicit confirmation and permanently remove the trip, check-ins, reservations, and discovery places.
- **REQ-010**: The user must be able to view active, paused, cancelled, post_trip, and completed trips.
- **REQ-011**: The user must be able to switch the selected trip through chat or the Vacation workspace.
- **REQ-012**: Multiple trips may have status active at the same time.
- **REQ-013**: The TripStore must persist the selected trip independently of the one most recently updated.
- **REQ-014**: Switching trips must refresh overview, itinerary, discovery, map, reservations, checklist, and comparison surfaces.
- **REQ-015**: A cancelled or deleted trip must not become the selected or active trip.
- **SEC-001**: Delete actions must not execute on a first request; a second explicit confirmation is required.
- **SEC-002**: Workspace delete actions must require confirmed=true.
- **CON-001**: Trip state remains in src/plugins/orchestrators/vacation/store.py and its existing SQLite tables.
- **CON-002**: The lifecycle actions must use the existing TripStore and VacationPlannerOrchestrator patterns.
- **CON-003**: The existing archive behavior must remain a non-destructive retention action.
- **GUD-001**: Cancellation is not archive: cancelled is a decision about a trip that will not occur.
- **GUD-002**: Pause is not archive: paused is a temporary or long-term deferment with resumability.
- **GUD-003**: Archive is for completed or finished planning history.
- **PAT-001**: Status values remain lowercase strings in persisted JSON and SQLite.
- **PAT-002**: User-facing lifecycle replies must name the action and retention result explicitly.

## 2. Implementation Steps

### Production Completion

- GOAL-005: Complete lifecycle UI and recovery behavior.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-025 | Add Activate/Restore support for paused, cancelled, and completed trips in src/plugins/orchestrators/vacation/planner.py. | ✅ | 2026-11-28 |
| TASK-026 | Add create_trip to src/plugins/orchestrators/vacation/planner.py and src/main.py's Trips tab. | ✅ | 2026-11-28 |
| TASK-027 | Add status filters and a Create/Activate/Restore trip workflow to src/main.py. | ✅ | 2026-11-28 |
| TASK-028 | Add explicit cancel/archive/delete confirmations that identify retained or removed data. | ✅ | 2026-11-28 |
| TASK-029 | Add browser-independent UI refresh tests and chat restore/create tests to tests/test_vacation_lifecycle.py. | ✅ | 2026-11-28 |

### Implementation Phase 1

- GOAL-001: Add typed lifecycle states and a persisted selected-trip pointer.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add TripStatus enum with active, paused, cancelled, post_trip, and completed values to src/plugins/orchestrators/vacation/models.py. | ✅ | 2026-11-28 |
| TASK-002 | Replace ad hoc status assumptions with TripStatus parsing in Trip.to_dict and Trip.from_dict; keep unknown values as active for backwards compatibility only. | ✅ | 2026-11-28 |
| TASK-003 | Add trip_selection SQLite table in src/plugins/orchestrators/vacation/store.py with one singleton selection row. | ✅ | 2026-11-28 |
| TASK-004 | Add get_selected_trip, set_selected_trip, clear_selected_trip, and get_active_trip precedence in src/plugins/orchestrators/vacation/store.py. | ✅ | 2026-11-28 |
| TASK-005 | Allow status=active, status=paused, status=cancelled, status=post_trip, and status=completed in TripStore.list_trips. | ✅ | 2026-11-28 |

### Implementation Phase 2

- GOAL-002: Implement lifecycle operations in the Vacation Planner.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-006 | Add pause_trip, resume_trip, cancel_trip, archive_trip, and delete_trip methods to src/plugins/orchestrators/vacation/planner.py. | ✅ | 2026-11-28 |
| TASK-007 | Add switch_trip(trip_id) to select a specific persisted trip and set planner _trip to the selected Trip. | ✅ | 2026-11-28 |
| TASK-008 | Add get_trip_options and get_trip_history_html code-owned renderers to src/plugins/orchestrators/vacation/planner.py. | ✅ | 2026-11-28 |
| TASK-009 | Add cancel, pause, resume, archive, and delete intent handling in VacationPlannerOrchestrator.handle_message. | ✅ | 2026-11-28 |
| TASK-010 | Implement a pending deletion confirmation state; “delete trip” asks for explicit confirmation and only then calls delete_trip. | ✅ | 2026-11-28 |
| TASK-011 | Add cancellation and pause handling to scheduled check-ins so no future reminders are fired for those statuses. | ✅ | 2026-11-28 |
| TASK-012 | Preserve all trip-linked reservations, discovery places, and notes during pause, cancel, resume, and archive. | ✅ | 2026-11-28 |

### Implementation Phase 3

- GOAL-003: Add trip switching and lifecycle controls to the Vacation Expert UI.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-013 | Add a Trip tab or trip selector to src/main.py vacation workspace. | ✅ | 2026-11-28 |
| TASK-014 | Add active/paused/cancelled/completed trip labels and dropdown choices sorted by trip date and updated date. | ✅ | 2026-11-28 |
| TASK-015 | Add Switch Trip, Pause, Resume, Cancel, Archive, and Delete controls to src/main.py. | ✅ | 2026-11-28 |
| TASK-016 | Require a second Delete confirmation control or confirmed checkbox before invoking delete. | ✅ | 2026-11-28 |
| TASK-017 | Extend _expert_workspace_refresh outputs so switching trips refreshes every vacation surface. | ✅ | 2026-11-28 |
| TASK-018 | Add lifecycle action handling to planner.handle_workspace_action. | ✅ | 2026-11-28 |

### Implementation Phase 4

- GOAL-004: Add tests for lifecycle, confirmation, switching, and retention.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-019 | Add tests/test_vacation_lifecycle.py for pause, resume, cancel, archive, confirmed delete, and unconfirmed delete. | ✅ | 2026-11-28 |
| TASK-020 | Add multi-trip store tests for selected-trip persistence and switching. | ✅ | 2026-11-28 |
| TASK-021 | Add chat tests for cancel trip, pause trip, resume trip, archive trip, and delete confirmation. | ✅ | 2026-11-28 |
| TASK-022 | Add UI refresh tests proving switching changes overview and trip-linked data. | ✅ | 2026-11-28 |
| TASK-023 | Add retention tests proving cancel/archive/pause retain reservations and discovery places. | ✅ | 2026-11-28 |
| TASK-024 | Add check-in tests proving cancelled and paused trips do not schedule future reminders. | ✅ | 2026-11-28 |

## 3. Alternatives

- **ALT-001**: Store one active trip and reject creating a second. Rejected because the user needs February and October 2027 trips planned concurrently.
- **ALT-002**: Delete an automatically inactive trip after its date. Rejected because post-trip review and history must remain available.
- **ALT-003**: Use post_trip status as cancellation. Rejected because cancellation and completed travel are materially different decisions.
- **ALT-004**: Add a separate trip archive table. Rejected because the existing TripStore JSON/status model already supports history.
- **ALT-005**: Delete immediately from chat. Rejected because destructive actions require explicit confirmation.
- **ALT-006**: Treat paused trips as completed. Rejected because pause is resumable and must preserve active planning context.

## 4. Dependencies

- **DEP-001**: src/plugins/orchestrators/vacation/store.py.
- **DEP-002**: src/plugins/orchestrators/vacation/models.py.
- **DEP-003**: src/plugins/orchestrators/vacation/planner.py.
- **DEP-004**: src/main.py's Vacation Expert workspace.
- **DEP-005**: src/plugins/orchestrators/vacation/dependencies.py and check-in scheduling.
- **DEP-006**: tests/test_vacation_planner.py.
- **DEP-007**: tests/test_vacation_lifecycle.py.

## 5. Files

- **FILE-001**: src/plugins/orchestrators/vacation/models.py - Add TripStatus and lifecycle-safe status parsing.
- **FILE-002**: src/plugins/orchestrators/vacation/store.py - Add selection persistence and lifecycle filtering.
- **FILE-003**: src/plugins/orchestrators/vacation/planner.py - Add lifecycle and multi-trip operations.
- **FILE-004**: src/main.py - Add trip selector and lifecycle controls.
- **FILE-005**: tests/test_vacation_lifecycle.py - Add lifecycle and multi-trip tests.
- **FILE-006**: tests/test_vacation_planner.py - Add chat and existing lifecycle regression tests.
- **FILE-007**: plan/feature-vacation-lifecycle-multitrip-1.md - This implementation plan.

## 6. Testing

- **TEST-001**: Verify pause preserves reservations and discovery places and changes status to paused.
- **TEST-002**: Verify resume changes paused back to active.
- **TEST-003**: Verify cancel changes status to cancelled and retains trip data.
- **TEST-004**: Verify archive changes status to completed and sets archived=true.
- **TEST-005**: Verify delete without confirmation returns false/no deletion.
- **TEST-006**: Verify delete with confirmation removes trip, check-ins, reservations, and discovery places.
- **TEST-007**: Verify cancelled and paused trips do not fire future check-ins.
- **TEST-008**: Verify two active trips can exist and switch by trip_id.
- **TEST-009**: Verify selected trip persists across Planner and TripStore reload.
- **TEST-010**: Verify cancelled/deleted trips cannot become selected.
- **TEST-011**: Verify switching trips refreshes all Vacation workspace surfaces.
- **TEST-012**: Verify trip dates alone do not archive or delete a trip.

### Verification Evidence

- **VERIFIED-001**: 2026-11-28 - 6 lifecycle/store tests passed for pause, resume, cancel, archive, confirmed delete, retention, and check-ins.
- **VERIFIED-002**: 2026-11-28 - 8 lifecycle chat/workspace tests passed for trip listing, switching, chat lifecycle actions, and refresh behavior.
- **VERIFIED-003**: 2026-11-28 - 11 lifecycle tests passed for status filtering, Create Trip, Activate/Restore, paused/cancelled restore, retention, and check-ins.
- **VERIFIED-004**: 2026-11-28 - Chat cancellation and archiving now use explicit two-step confirmation and delete uses confirmed=True or chat confirmation.
- **VERIFIED-005**: 2026-11-28 - Patched the 16-output _expert_workspace_refresh contract in src/main.py; Gradio returned HTTP 200 and the too-many-output mismatch was removed.

## 7. Risks & Assumptions

- **RISK-001**: Existing code treats status as arbitrary strings; enum migration must preserve unknown statuses safely.
- **RISK-002**: The existing get_active_trip query can switch to the wrong trip; selection persistence is required.
- **RISK-003**: Delete confirmation can be bypassed by UI or stale chat state; both chat and UI must enforce confirmation.
- **RISK-004**: Paused/cancelled trips may still appear in get_active_trip unless status filtering is corrected.
- **RISK-005**: Deleting a selected trip must select another active trip or return no active trip.
- **ASSUMPTION-001**: Multiple active trips are allowed.
- **ASSUMPTION-002**: Paused trips are selectable and can be resumed later.
- **ASSUMPTION-003**: Cancelled and archived trips remain in history.
- **ASSUMPTION-004**: Trip deletion is permanent and not recoverable.

## 8. Related Specifications / Further Reading

- [Vacation Planner implementation plan](/L:/CoraCortex/plan/vacation_planner_plan.md)
- [Excursion discovery plan](/L:/CoraCortex/plan/feature-excursion-discovery-1.md)
- [Vacation orchestrator overview](/L:/CoraCortex/notes/vacation_planner_overview.md)
- [TripStore](/L:/CoraCortex/src/plugins/orchestrators/vacation/store.py)
- [Vacation Planner orchestrator](/L:/CoraCortex/src/plugins/orchestrators/vacation/planner.py)
