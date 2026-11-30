"""Phase 3 tests for explicit Expert workspace routing."""

from types import SimpleNamespace

from src.conversation import ConversationService, ConversationStore
from src.main import PersonalAssistant, expert_selection_ui_state


def test_expert_selection_ui_state():
    empty = expert_selection_ui_state(None)
    assert empty["chat_visible"] is False
    assert empty["textbox_visible"] is False
    assert empty["upload_visible"] is False

    selected = expert_selection_ui_state("vacation_planner")
    assert selected["title"] == "Vacation Planner"
    assert selected["chat_visible"] is True
    assert selected["textbox_visible"] is True
    assert selected["upload_visible"] is True


class FakeOrchestratorRegistry:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self.active_name = None

    def get(self, name):
        return self.orchestrator if name == self.orchestrator.name else None

    def activate(self, name):
        if name != self.orchestrator.name:
            return None
        self.active_name = name
        return self.orchestrator

    def deactivate(self):
        previous = self.active_name
        self.active_name = None
        return previous


class TestExpertRouting:
    def test_expert_chat_dispatches_without_action_classifier(self, tmp_path):
        seen = {}

        orchestrator = SimpleNamespace(
            name="vacation_planner",
            phase="planning",
            can_handle=lambda message, history: True,
            handle_message=lambda message, history, **kwargs: (
                seen.update({"message": message, "history": history})
                or SimpleNamespace(message="Vacation Expert response", needs_input=True)
            ),
        )
        registry = SimpleNamespace(
            orchestrator_registry=FakeOrchestratorRegistry(orchestrator),
            skill_registry=SimpleNamespace(),
        )
        store = ConversationStore(tmp_path / "conversations.db")

        assistant = object.__new__(PersonalAssistant)
        assistant.registry = registry
        assistant.rag_search = SimpleNamespace(search=lambda *args, **kwargs: [])
        assistant.llm_lock = SimpleNamespace(
            claim_user_priority=lambda **kwargs: None,
            clear_user_priority=lambda: None,
        )
        assistant.action_classifier = SimpleNamespace(
            classify=lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("ActionClassifier must not run in an Expert workspace")
            )
        )
        assistant.conversation_service = ConversationService(store, lambda q, h: "unused")

        answer = assistant.expert_chat("Show the itinerary", [], "vacation_planner")

        assert answer == "Vacation Expert response"
        assert seen["message"] == "Show the itinerary"
        assert registry.orchestrator_registry.active_name == "vacation_planner"
        messages = store.list_messages("owner:gradio:gradio-expert:vacation_planner")
        assert [message.role for message in messages] == ["user", "assistant"]

    def test_expert_turn_returns_structured_choice(self, tmp_path):
        choice = {
            "kind": "overnight",
            "question": "Where should we stay?",
            "options": [{"ref": "keep", "label": "Keep it"}],
        }

        orchestrator = SimpleNamespace(
            name="road_trip_planner",
            phase="planning",
            pending_choice=choice,
            can_handle=lambda message, history: True,
            handle_message=lambda message, history, **kwargs: SimpleNamespace(
                message="Choose a stay",
                needs_input=True,
                needs_choice=choice,
            ),
        )
        registry = SimpleNamespace(
            orchestrator_registry=FakeOrchestratorRegistry(orchestrator),
            skill_registry=SimpleNamespace(),
        )
        store = ConversationStore(tmp_path / "conversations.db")

        assistant = object.__new__(PersonalAssistant)
        assistant.registry = registry
        assistant.rag_search = SimpleNamespace(search=lambda *args, **kwargs: [])
        assistant.llm_lock = SimpleNamespace(
            claim_user_priority=lambda **kwargs: None,
            clear_user_priority=lambda: None,
        )
        assistant.action_classifier = SimpleNamespace(
            classify=lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("ActionClassifier must not run in an Expert workspace")
            )
        )
        assistant.conversation_service = ConversationService(store, lambda q, h: "unused")

        answer, returned_choice = assistant.expert_chat_with_choice(
            "Where can we stay?", [], "road_trip_planner"
        )

        assert answer == "Choose a stay"
        assert returned_choice == choice

    def test_expert_can_handle_veto_clears_only_expert(self, tmp_path):
        orchestrator = SimpleNamespace(
            name="shopping_coordinator",
            phase="shopping",
            can_handle=lambda message, history: False,
            handle_message=lambda message, history, **kwargs: None,
        )
        registry = SimpleNamespace(
            orchestrator_registry=FakeOrchestratorRegistry(orchestrator),
            skill_registry=SimpleNamespace(),
        )
        store = ConversationStore(tmp_path / "conversations.db")

        assistant = object.__new__(PersonalAssistant)
        assistant.registry = registry
        assistant.rag_search = SimpleNamespace(search=lambda *args, **kwargs: [])
        assistant.llm_lock = SimpleNamespace(
            claim_user_priority=lambda **kwargs: None,
            clear_user_priority=lambda: None,
        )
        assistant.conversation_service = ConversationService(store, lambda q, h: "unused")

        answer = assistant.expert_chat("weather in Tampa", [], "shopping_coordinator")

        assert "outside the Shopping Coordinator Expert context" in answer
        assert registry.orchestrator_registry.active_name is None

    def test_switching_experts_preserves_separate_state(self, tmp_path):
        vacation_store = ConversationStore(tmp_path / "vacation.db")
        shopping_store = ConversationStore(tmp_path / "shopping.db")

        vacation_id = vacation_store.get_or_create_conversation(
            "owner", "gradio", "gradio-expert:vacation_planner"
        )
        shopping_id = shopping_store.get_or_create_conversation(
            "owner", "gradio", "gradio-expert:shopping_coordinator"
        )

        vacation_store.add_message(vacation_id, "user", "show the trip", "gradio")
        shopping_store.add_message(shopping_id, "user", "find a laptop", "gradio")

        assert vacation_store.list_messages(vacation_id)[0].content == "show the trip"
        assert shopping_store.list_messages(shopping_id)[0].content == "find a laptop"
        assert vacation_id != shopping_id

    def test_exit_clears_only_selected_expert_state(self):
        from src.conversation.state import ConversationRegistry

        registry = ConversationRegistry()
        vacation = registry.get_or_create(
            "owner:gradio:gradio-expert:vacation_planner",
            channel_conversation_id="gradio-expert:vacation_planner",
        )
        shopping = registry.get_or_create(
            "owner:gradio:gradio-expert:shopping_coordinator",
            channel_conversation_id="gradio-expert:shopping_coordinator",
        )
        vacation.enter_expert("vacation_planner")
        shopping.enter_expert("shopping_coordinator")

        vacation.exit_expert("vacation_planner")

        assert vacation.expert_active_name is None
        assert shopping.expert_active_name == "shopping_coordinator"

    def test_unregistered_expert_is_rejected_before_dispatch(self, tmp_path):
        assistant = object.__new__(PersonalAssistant)
        assistant.registry = SimpleNamespace(
            orchestrator_registry=SimpleNamespace(
                get=lambda name: None,
            ),
        )

        answer = assistant.expert_chat("Plan it", [], "unknown_expert")

        assert "not available" in answer
