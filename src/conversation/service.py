from __future__ import annotations

import inspect
import logging
from collections.abc import Callable

from .state import Conversation, ConversationRegistry
from .store import ConversationStore, Message

logger = logging.getLogger(__name__)

# A responder may take the modern 3-argument form (query, history, state) or
# the legacy 2-argument form.  Both are supported: the state-carrying form
# is what lets SkillSession and TimeState reach the LLM, but third-party and
# test responders written against the old signature must keep working, so the
# arity is detected once at construction rather than assumed.
Responder = Callable[..., str]

#: Keys of a history entry that the chat-completions API accepts.  Anything
#: else (``_model``) is CoraCortex bookkeeping and must be stripped before
#: the payload is built — an unrecognised key is a 400, not a warning.
_API_KEYS = frozenset({
    "role", "content", "tool_calls", "tool_call_id", "name",
})


def _responder_arity(fn: Callable[..., str]) -> int:
    """Number of positional parameters *fn* accepts (2 or 3)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # builtins / C callables
        return 3
    positional = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return 3  # *args can take the state
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return 3 if positional >= 3 else 2


class ConversationService:
    """Route channel messages through one durable personal conversation."""

    def __init__(self, store: ConversationStore, responder: Responder,
                 state_registry: ConversationRegistry | None = None):
        self.store = store
        self.responder = responder
        # Optional LLM resource lock — notifies when user is active
        self._resource_lock = None
        # Per-conversation SkillSession / TimeState.  Created here rather
        # than in the responder so two turns of the same conversation share
        # one SkillSession (which is what makes the TTL mean anything).
        self.state = state_registry or ConversationRegistry()
        self._responder_takes_state = _responder_arity(responder) >= 3
        # Tool exchange handed over by the responder for this turn, drained by
        # ``_persist_tool_turns``.  Instance state on purpose: it is consumed
        # within one ``handle_message`` call and never read across turns.
        self._pending_tool_turns: tuple[list, str | None] | None = None
        # Fallback attribution for channels that cannot name the model.
        self._answering_model: str | None = None

    def set_resource_lock(self, lock) -> None:
        """Inject the LLM resource lock for user-activity notification."""
        self._resource_lock = lock

    def set_answering_model(self, model: str | None) -> None:
        """Record which model answers turns, when it is known up front.

        Channel adapters have no idea which route a message will land on —
        that is decided inside the pipeline — so they cannot pass ``model`` to
        :meth:`handle_message`.  Setting it once here covers every channel
        without each having to guess.

        ``None`` (the default) leaves attribution unknown, which is recorded
        as NULL rather than guessed: a wrong attribution would make
        reconciliation strip turns that were actually fine.
        """
        self._answering_model = model or None

    def handle_message(
        self,
        *,
        profile_id: str,
        channel: str,
        channel_conversation_id: str,
        content: str,
        external_message_id: str | None = None,
        model: str | None = None,
        responder_override: Responder | None = None,
    ) -> dict:
        """Handle one inbound message.

        ``model`` is ``"provider/model"`` for the model that will answer, when
        the caller knows it.  It is recorded on the assistant message so a
        later turn can detect a model switch and reconcile.  Falls back to
        :meth:`set_answering_model`.  ``None`` throughout means unknown —
        recorded as NULL, never guessed, because a wrong model attribution
        would make reconciliation strip the wrong turns.
        """
        model = model or self._answering_model
        content = content.strip()
        if not content:
            raise ValueError("Message content cannot be empty")

        existing = self.store.find_message(channel, external_message_id)
        if existing is not None:
            return self._result(existing.conversation_id, existing, duplicate=True)

        conversation_id = self.store.get_or_create_conversation(
            profile_id, channel, channel_conversation_id
        )
        user_message = self.store.add_message(
            conversation_id,
            "user",
            content,
            channel,
            external_message_id,
        )

        # Notify resource lock that user is active — background tasks pause.
        # NOTE: We do NOT call claim_user_priority() here because the
        # responder (LLM call) already uses resource_lock.acquire() via
        # ModelRouter.generate(). Calling claim_user_priority() first would
        # set _user_active, causing acquire() to block until the idle
        # timeout fires — a self-inflicted 120s deadlock.  Instead,
        # claim_user_priority() is called by the web UI *after* the user
        # actively types, not by every handle_message() invocation.

        # Structured history, not a flattened string.  Each entry carries the
        # same ``role``/``content`` a flattened entry did, plus, when known,
        # the model that produced it and — for a tool exchange — the
        # ``tool_calls`` envelope and ``tool_call_id``.
        #
        # ``_model`` is private to CoraCortex and must never reach the API.
        # It is stripped in exactly one place (``llm_call``), which is also
        # where the incoming model is known and reconciliation happens — the
        # service cannot decide, because it does not know which model will
        # answer.
        #
        # The key is *omitted* when the model is unknown rather than set to
        # None.  A ``_model: None`` would be indistinguishable from "the
        # tool-turn list is empty" to every consumer, and it would change the
        # shape of every history entry for callers that never care which
        # model answered.
        history = []
        for message, produced_by in self._history_rows(conversation_id):
            entry = {k: v for k, v in message.items() if k in _API_KEYS}
            if produced_by:
                entry["_model"] = produced_by
            history.append(entry)
        responder = responder_override or self.responder
        responder_takes_state = (
            _responder_arity(responder) >= 3
            if responder_override is not None
            else self._responder_takes_state
        )
        if responder_takes_state:
            state = self.state.get_or_create(
                conversation_id,
                profile_id=profile_id,
                channel=channel,
                channel_conversation_id=channel_conversation_id,
            )
            answer = responder(content, history, state)
        else:
            # Legacy 2-arg responder: no per-conversation state crosses the
            # boundary, so the response gets a now-only time header and no
            # skill session — exactly the behaviour before Phase 1.
            answer = responder(content, history)
        # Record which model answered.  Without this a later model switch is
        # invisible: reconciliation would have no way to tell "this tool turn
        # is stale" from "this tool turn is current".  ``None`` means the
        # caller did not say, which is honest rather than a guess.
        assistant_message = self.store.add_message(
            conversation_id,
            "assistant",
            answer,
            "assistant",
            model=model,
        )
        self._persist_tool_turns(conversation_id, model)
        return {
            "conversation_id": conversation_id,
            "message_id": assistant_message.message_id,
            "answer": assistant_message.content,
            "duplicate": False,
            "user_message_id": user_message.message_id,
        }

    def note_tool_exchange(self, messages: list, model: str | None) -> None:
        """Hand the service a turn's tool exchange to persist.

        Called by the responder (which is the only layer that sees
        ``llm_call``'s ``history_out``) immediately before it returns.  Kept
        as a separate call rather than widening the responder's return type,
        which every existing responder and test depends on being a string.

        Only the *tool* portion is stored: the assistant's final text is
        already persisted by ``handle_message``, and storing the envelope
        separately would duplicate it.
        """
        if not messages:
            return
        self._pending_tool_turns = (list(messages), model)

    def _persist_tool_turns(self, conversation_id: str, model: str | None) -> None:
        """Write any tool exchange recorded by :meth:`note_tool_exchange`."""
        pending = getattr(self, "_pending_tool_turns", None)
        self._pending_tool_turns = None
        if not pending:
            return

        messages, turn_model = pending
        turn_model = turn_model or model
        written = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role != "tool":
                # The assistant envelope is rebuilt from the stored text
                # message; only the tool results need their own rows.
                continue
            self.store.add_message(
                conversation_id,
                "tool",
                str(message.get("content") or ""),
                "tool",
                model=turn_model,
                tool_call_id=message.get("tool_call_id"),
                tool_name=message.get("name"),
            )
            written += 1

        if written:
            logger.info(
                "[conversation] Persisted %d tool result(s) for %s under %s",
                written, conversation_id, turn_model or "an unknown model",
            )

    def _history_rows(self, conversation_id: str) -> list[tuple[dict, str | None]]:
        """``(api-shaped dict, model)`` for every stored message, oldest first.

        Kept as a pair rather than folded into one dict so the model never
        has to be smuggled through a key the API would reject.
        """
        rows = self.store.list_messages(conversation_id)
        return [(row.to_message_dict(), row.model) for row in rows]

    def _result(self, conversation_id: str, message: Message, duplicate: bool) -> dict:
        messages = self.store.list_messages(conversation_id)
        answer = next(
            (
                item.content
                for item in messages
                if item.message_id > message.message_id and item.role == "assistant"
            ),
            "",
        )
        return {
            "conversation_id": conversation_id,
            "message_id": message.message_id,
            "answer": answer,
            "duplicate": duplicate,
            "user_message_id": message.message_id,
        }
