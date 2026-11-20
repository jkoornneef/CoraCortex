---
goal: Add Cora, Calendar, and Experts UI workspaces with isolated conversation state
version: 1.0
date_created: 2026-11-18
last_updated: 2026-11-18
owner: CoraCortex
status: 'Completed'
tags: [feature, ui, routing, orchestrator, conversation-state]
---

# Introduction

![Status: Completed](https://img.shields.io/badge/status-Completed-brightgreen)

This plan introduces three explicit workspaces: Cora for normal conversation and RAG/web/code-assisted answers, Calendar for direct calendar operations, and Experts for stateful orchestrator workflows. It removes the need for normal Cora chat to select from every registered orchestrator.

The implementation preserves code-first behavior: Expert selection is explicit, the selected orchestrator owns subsequent turns in its workspace, and the LLM assists only with language understanding and research inside the orchestrator's state machine.

## 1. Requirements & Constraints

- **REQ-001**: Replace the top-level `Chat` tab label with `Cora`.
- **REQ-002**: Keep `Knowledge Base`, `Dashboard`, and `Calendar` tabs, and preserve their existing behavior.
- **REQ-003**: Add a top-level `Experts` tab.
- **REQ-004**: The Experts tab must include a context switcher containing all enabled registered orchestrators.
- **REQ-005**: Exactly one Expert may be active in the Experts tab at a time.
- **REQ-006**: Switching the active Expert must preserve the prior Expert's conversation history and workflow state.
- **REQ-007**: Switching away from the Experts tab must not deactivate or erase the active Expert or its state.
- **REQ-008**: Cora, Calendar, and each Expert domain must use separate conversation identities.
- **REQ-009**: Normal Cora conversation must not silently activate an orchestrator.
- **REQ-010**: Cora may offer an explicit Expert-opening action, but the user or UI must perform the switch.
- **REQ-011**: An active Expert must bypass normal Cora `ActionClassifier` routing and call the selected orchestrator first.
- **REQ-012**: The selected orchestrator must retain veto and mode-clearing behavior for messages that are not its own.
- **REQ-013**: Expert completion or explicit exit must clear only that Expert workspace's active sticky state.
- **REQ-014**: No personality names or personality-selection semantics are part of this feature.
- **REQ-015**: Plugin and orchestrator registration must remain data-driven through the existing registries and host.
- **CON-001**: Follow `docs/PLUGIN-GUIDE.md` code-first design rules for all orchestrator changes.
- **CON-002**: Do not feed code-rendered itinerary or workflow answers back to an LLM for rephrasing.
- **CON-003**: Do not add browser or network escalation to test-only paths.
- **CON-004**: Preserve existing channel behavior outside the Gradio UI unless a task explicitly extends API or channel routing.
- **GUD-001**: Workspaces own context; mode switching does not merge histories.
- **GUD-002**: Explicit UI state is authoritative over implicit orchestrator markers.
- **GUD-003**: Normal Cora routing remains RAG-first for personal facts, web-second for public/realtime facts, and code-first for utilities.
- **GUD-004**: Sticky routing is rejected, not timed, when the current plugin or orchestrator disowns a message.
- **PAT-001**: Use `OrchestratorRegistry.list_all()` and `OrchestratorRegistry.get()` for available Expert domains.
- **PAT-002**: Use `Conversation` objects in `src/conversation/state.py` for durable per-workspace state.
- **PAT-003**: Use existing plugin-mode publishing and clearing helpers in `src/main.py`.

## 2. Implementation Steps

### Implementation Phase 1: Define workspace identity and state contracts

- GOAL-001: Establish separate, deterministic conversation identities for Cora and each Expert before changing the UI.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add a workspace identity enum or constants for Cora and Expert domains in `src/conversation/state.py` or a nearby dedicated module. The initial Cora ID suffix must be `gradio-cora`; Expert IDs must use `gradio-expert:<orchestrator_name>`. | ✅ | 2026-11-18 |
| TASK-002 | Add `Conversation` fields, or an equivalent existing-state extension, that identify `workspace_type` and `workspace_target` without changing the existing `conversation_id` format contract. | ✅ | 2026-11-18 |
| TASK-003 | Update Gradio responder entry points in `src/main.py` to pass `gradio-cora` or `gradio-expert:<orchestrator_name>` as `channel_conversation_id` instead of always using `gradio-main`. The resolved store identity remains `<profile_id>:<channel>:<channel_conversation_id>`. | ✅ | 2026-11-18 |
| TASK-004 | Verify that Cora, Vacation, Shopping, Road Trip, and future Expert conversations resolve to distinct `Conversation` records. | ✅ | 2026-11-18 |

### Implementation Phase 2: Add Cora and Experts UI surfaces

- GOAL-002: Present Cora and Experts as separate top-level workspaces with an explicit Expert context switcher.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-005 | Rename the existing `Chat` tab to `Cora` in `src/main.py` at the Gradio tab assembly block beginning near line 4244. | ✅ | 2026-11-18 |
| TASK-006 | Update Cora tab heading and placeholder copy so it describes general conversation, personal knowledge, and web questions rather than Expert workflows. | ✅ | 2026-11-18 |
| TASK-007 | Add an `Experts` top-level tab to `src/main.py`. | ✅ | 2026-11-18 |
| TASK-008 | Add a Dropdown or radio-style context switcher labelled `Expert` to the Experts tab. Choices must come from enabled `OrchestratorRegistry.list_all()` entries. | ✅ | 2026-11-18 |
| TASK-009 | Add a visible active-domain header in the Experts tab. The header must include the active Expert name and an Exit/Done control. | ✅ | 2026-11-18 |
| TASK-010 | Build the Experts chat surface as a separate chatbot/composer/activity/choice component set, not by sharing Cora chatbot state. | ✅ | 2026-11-18 |
| TASK-011 | Preserve the existing Cora chat component, activity pane, choice picker, copy, retry, undo, and wiki behavior. | ✅ | 2026-11-18 |
| TASK-012 | Keep the existing `Calendar` tab at the top level and do not add Expert routing inside it. | ✅ | 2026-11-18 |

### Implementation Phase 3: Route Expert turns through the selected orchestrator

- GOAL-003: Make explicit Expert selection authoritative while preserving active-mode veto behavior.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-013 | Store the Experts-tab active orchestrator name in Gradio `gr.State` and mirror it into the selected Expert `Conversation` so exactly one Expert is active. Restore the value when revisiting the Experts tab; do not use a process-global active-expert variable. | ✅ | 2026-11-18 |
| TASK-014 | When an Experts-tab turn is submitted, resolve the selected Expert conversation and call `OrchestratorRegistry.get(selected_name)` directly. | ✅ | 2026-11-18 |
| TASK-015 | Route the turn through `OrchestratorPlugin.handle_message(...)` without calling `ActionClassifier.classify(...)`. | ✅ | 2026-11-18 |
| TASK-016 | Preserve `can_handle(...)`, pending-choice, and `not_mine` veto behavior for active Experts. | ✅ | 2026-11-18 |
| TASK-017 | If an active Expert rejects the message, clear only that Expert's sticky state and display a visible message explaining the context switch or ask the user to choose another context. Do not fall through to Cora with Expert state silently applied. | ✅ | 2026-11-18 |
| TASK-018 | If no Expert is selected, render a neutral Expert-domain picker state and do not classify or execute a workflow. | ✅ | 2026-11-18 |
| TASK-019 | If the selected orchestrator is removed or disabled, remove it from the switcher and clear the stale selection safely. | ✅ | 2026-11-18 |

### Implementation Phase 4: Narrow normal Cora routing

- GOAL-004: Prevent normal Cora chat from performing global orchestrator activation while retaining lightweight capabilities.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-020 | In normal Cora routing, remove registered orchestrators from the default `ActionClassifier` activation decision. | ✅ | 2026-11-18 |
| TASK-021 | Retain RAG, web, hybrid, greeting, statement, and utility routing in the normal Cora path. | ✅ | 2026-11-18 |
| TASK-022 | Retain lightweight SkillPlugin routing for code-backed capabilities already appropriate for Cora. | ✅ | 2026-11-18 |
| TASK-023 | Optionally return an explicit `suggest_expert` field or UI action from Cora only. The field must not activate an Expert automatically. | ✅ | 2026-11-18 |
| TASK-024 | Add a Cora action button or message affordance that switches to the suggested Expert after explicit user confirmation. | ✅ | 2026-11-18 |

### Implementation Phase 5: Isolate, restore, and exit Expert state

- GOAL-005: Make switching reliable across tabs and sessions.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-025 | Store Expert selection and sticky state on the selected Expert's `Conversation`, not in a module-global active-expert variable. | ✅ | 2026-11-18 |
| TASK-026 | Replace or supplement the existing process-global UI mode publishing with workspace-scoped mode rendering. | ✅ | 2026-11-18 |
| TASK-027 | When switching tabs, leave Cora and Expert conversation histories and `PluginMode` records intact. | ✅ | 2026-11-18 |
| TASK-028 | When switching Experts, suspend or deactivate the prior orchestrator instance as required by `OrchestratorRegistry`, while preserving its persisted workflow store and UI conversation. | ✅ | 2026-11-18 |
| TASK-029 | Add explicit `Done` and `Exit` commands for each active Expert. Exit must clear only that Expert's sticky state and remain on the Experts tab in the no-selection state. | ✅ | 2026-11-18 |
| TASK-030 | Add a `Switch Expert` action that changes only the active Expert selection and does not combine histories. | ✅ | 2026-11-18 |

### Implementation Phase 6: Validation and focused tests

- GOAL-006: Prove routing, isolation, and UI state behavior without real browser or network side effects.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-031 | Add unit tests for Cora, Calendar, and one or more Expert conversation identity uniqueness. | ✅ | 2026-11-18 |
| TASK-032 | Add tests proving switching Experts preserves each Expert's prior history and workflow state. | ✅ | 2026-11-18 |
| TASK-033 | Add tests proving normal Cora chat never activates a registered orchestrator implicitly. | ✅ | 2026-11-18 |
| TASK-034 | Add tests proving the Expert UI-selected name bypasses `ActionClassifier.classify(...)` and calls `handle_message(...)`. | ✅ | 2026-11-18 |
| TASK-035 | Add tests proving an Expert veto clears its own state and does not clear Cora or another Expert state. | ✅ | 2026-11-18 |
| TASK-036 | Add tests proving disabled or unregistered orchestrators are absent from and safely handled by the Expert switcher. | ✅ | 2026-11-18 |
| TASK-037 | Add tests proving explicit Exit clears only the selected Expert sticky state. | ✅ | 2026-11-18 |
| TASK-038 | Add tests for Cora personal-future lookup routing to RAG before any Expert suggestion. | ✅ | 2026-11-18 |
| TASK-039 | Add tests for utilities returning code-owned answers without an orchestrator activation. | ✅ | 2026-11-18 |
| TASK-040 | Run `python -m py_compile` on every touched Python file before the focused test suite. | ✅ | 2026-11-18 |
| TASK-041 | Run `git diff --check` and inspect `git diff` for accidental unrelated changes. | ✅ | 2026-11-18 |

## 3. Alternatives

- **ALT-001**: Normal/Expert radio toggle inside Cora chat. Rejected because it mixes two conversation contracts and can lose or confuse active context.
- **ALT-002**: Automatically activating orchestrators from Cora marker phrases. Rejected as the main routing mechanism because it recreates global ambiguity and plugin-scaling pressure.
- **ALT-003**: Separate top-level tab for every orchestrator. Rejected because it creates UI proliferation as orchestrators grow.
- **ALT-004**: A single shared Expert chat with domain state swapped underneath. Rejected because switching domains could mix histories and workflow context.
- **ALT-005**: Keep a global single active orchestrator process-wide. Rejected because it does not isolate concurrent conversations or separate workspace state.

## 4. Dependencies

- **DEP-001**: Existing `OrchestratorRegistry` and enabled orchestrator registrations.
- **DEP-002**: Existing `ConversationService`, `ConversationStore`, and `ConversationRegistry` abstractions.
- **DEP-003**: Existing `OrchestratorPlugin.handle_message(...)`, `can_handle(...)`, `get_context(...)`, and lifecycle methods.
- **DEP-004**: Existing Gradio tab and component wiring in `src/main.py`.
- **DEP-005**: Existing plugin-mode state in `src/conversation/state.py` and publishing helpers in `src/main.py`.
- **DEP-006**: Existing test doubles and fake model infrastructure in `tests/test_phase_b_integration.py` and related routing tests.

## 5. Files

- **FILE-001**: `src/main.py`: top-level tabs, Cora chat wiring, Expert switcher, Expert chat wiring, and routing entry points.
- **FILE-002**: `src/conversation/state.py`: workspace identity and per-conversation sticky state contracts.
- **FILE-003**: `src/conversation/service.py`: workspace-aware responder and conversation resolution behavior.
- **FILE-004**: `src/conversation/store.py`: persistence boundaries and workspace conversation lookup support.
- **FILE-005**: `src/plugins/orchestrators/registry.py`: enabled domain enumeration and activation support.
- **FILE-006**: `src/plugins/orchestrators/base.py`: optional confirmation that workspace selection and plugin ownership remain compatible.
- **FILE-007**: `src/query/action_classifier.py`: remove or suppress normal Cora orchestrator activation; retain normal Cora routes.
- **FILE-008**: `src/query/utility_lookup.py`: remain code-owned and outside orchestrator routing.
- **FILE-009**: `src/ui/chat_pane.py`: reuse or parameterize the existing chat/activity layout for Cora and Experts.
- **FILE-010**: `tests/test_plugin_mode.py`: add isolation and veto coverage.
- **FILE-011**: `tests/test_routing_regressions.py`: add Cora-versus-Expert routing regressions.
- **FILE-012**: `tests/test_phase_b_integration.py`: add workspace routing and classifier boundary coverage.
- **FILE-013**: `plan/feature-expert-workspaces-1.md`: this implementation plan.

## 6. Testing

- **TEST-001**: Unit-test Cora and Expert IDs as distinct conversation identities.
- **TEST-002**: Unit-test Expert switcher choices from registered enabled orchestrators only.
- **TEST-003**: Unit-test switching Vacation -> Shopping -> Vacation preserves separate histories and workflow state.
- **TEST-004**: Unit-test Cora lookup does not activate Shopping, Vacation, or Road Trip.
- **TEST-005**: Unit-test selected Expert handling bypasses classifier and invokes only `handle_message(...)`.
- **TEST-006**: Unit-test an Expert `not_mine` response clears no unrelated workspace state.
- **TEST-007**: Unit-test unregistered, disabled, stale, or removed Experts.
- **TEST-008**: Unit-test explicit Expert Exit without timeout or prose parsing.
- **TEST-009**: Unit-test personal future lookup through Cora routes RAG before Expert suggestion.
- **TEST-010**: Unit-test utility questions remain code-owned.
- **TEST-011**: Run focused test files without launching Chromium or making real network requests.
- **TEST-012**: Run relevant existing plugin-mode tests and routing regressions.

## 7. Risks & Assumptions

- **RISK-001**: Existing Gradio handlers assume one `gradio-main` conversation. Separate IDs require careful responder and choice-picker updates.
- **RISK-002**: A process-global active orchestrator could conflict with per-workspace Expert state. The implementation must remove or avoid using that singleton for Gradio routing.
- **RISK-003**: Switching Experts may display stale `PluginMode` or choice controls. Workspace-scoped state and UI repainting must be explicit.
- **RISK-004**: Long-lived persisted workflow state may survive after UI Exit unless lifecycle semantics distinguish cancellation, completion, pause, and resume.
- **RISK-005**: Adding an Expert chat surface by copying Cora handlers could duplicate routing behavior and cause side-effect races. Shared non-LLM services should stay centralized.
- **ASSUMPTION-001**: One active Expert is enough for the initial implementation.
- **ASSUMPTION-002**: The existing orchestrator registry is authoritative for enabled Expert domains.
- **ASSUMPTION-003**: Cora and Experts need separate conversation histories at the UI and store levels.
- **ASSUMPTION-004**: Calendar remains a direct operational tab rather than an Expert orchestrator.
- **ASSUMPTION-005**: Future expert implementations can add registry entries without changing the top-level UI tab structure.

## 8. Related Specifications / Further Reading

- [PLUGIN-GUIDE.md](../docs/PLUGIN-GUIDE.md)
- [ORCHESTRATOR-DESIGN.md](../docs/ORCHESTRATOR-DESIGN.md)
- [generic_plugin_interface.md](generic_plugin_interface.md)
- [src/conversation/state.py](../src/conversation/state.py)
- [src/plugins/orchestrators/base.py](../src/plugins/orchestrators/base.py)
- [src/plugins/orchestrators/registry.py](../src/plugins/orchestrators/registry.py)
- [src/query/action_classifier.py](../src/query/action_classifier.py)
