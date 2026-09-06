"""Tests for Phase 7 architecture contracts, registry, and channel adapter."""

from __future__ import annotations

import pytest

from src.core.contracts import (
    ChatMessage,
    ChannelRequest,
    DocumentChunk,
    DocumentMeta,
    Evidence,
    EvidenceType,
    MessageRole,
    TaskResult,
    TaskStatus,
    ToolCall,
    ToolResult,
    WikiFact,
)
from src.core.registry import AppRegistry
from src.channels.base import ChannelAdapter
from src.channels.web import WebChatAdapter


# ---------------------------------------------------------------------------
# Contracts — DocumentMeta
# ---------------------------------------------------------------------------

class TestDocumentMeta:
    def test_defaults(self):
        m = DocumentMeta(file_path="/a.md", file_name="a.md", source_type="markdown")
        assert m.file_path == "/a.md"
        assert m.language == "en"
        assert m.created_at  # auto-filled

    def test_frozen(self):
        m = DocumentMeta(file_path="/a.md", file_name="a.md", source_type="markdown")
        with pytest.raises(AttributeError):
            m.file_path = "/b.md"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Contracts — DocumentChunk
# ---------------------------------------------------------------------------

class TestDocumentChunk:
    def test_basic(self):
        c = DocumentChunk(chunk_id="abc:0", document_path="/a.md", content="hello")
        assert c.chunk_id == "abc:0"
        assert c.index == 0
        assert c.metadata == {}


# ---------------------------------------------------------------------------
# Contracts — Evidence
# ---------------------------------------------------------------------------

class TestEvidence:
    def test_rag_evidence(self):
        e = Evidence(evidence_id="7:2", content="some fact", evidence_type=EvidenceType.RAG)
        assert e.evidence_id == "7:2"
        assert e.evidence_type == EvidenceType.RAG

    def test_wiki_evidence(self):
        e = Evidence(
            evidence_id="wiki:travel:aruba",
            content="trip details",
            evidence_type=EvidenceType.WIKI,
            source_title="Aruba",
        )
        assert e.evidence_type == EvidenceType.WIKI

    def test_web_evidence(self):
        e = Evidence(evidence_id="web:0", content="weather", evidence_type=EvidenceType.WEB)
        assert e.evidence_type == EvidenceType.WEB


# ---------------------------------------------------------------------------
# Contracts — ToolCall / ToolResult
# ---------------------------------------------------------------------------

class TestToolCallResult:
    def test_tool_call(self):
        tc = ToolCall(name="web_search", arguments={"query": "weather"}, call_id="c1")
        assert tc.name == "web_search"
        assert tc.arguments["query"] == "weather"

    def test_tool_result_success(self):
        tr = ToolResult(call_id="c1", name="web_search", output="sunny", success=True)
        assert tr.success is True
        assert tr.error == ""

    def test_tool_result_failure(self):
        tr = ToolResult(call_id="c1", name="web_search", success=False, error="timeout")
        assert tr.success is False
        assert tr.error == "timeout"


# ---------------------------------------------------------------------------
# Contracts — WikiFact
# ---------------------------------------------------------------------------

class TestWikiFact:
    def test_auto_timestamps(self):
        wf = WikiFact(slug="aruba", title="Aruba", page_type="travel", content="Trip was fun")
        assert wf.created_at
        assert wf.updated_at

    def test_frozen(self):
        wf = WikiFact(slug="x", title="X", page_type="t", content="c")
        with pytest.raises(AttributeError):
            wf.slug = "y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Contracts — TaskResult
# ---------------------------------------------------------------------------

class TestTaskResult:
    def test_completed(self):
        tr = TaskResult(task_id="t1", status=TaskStatus.COMPLETED, duration_seconds=1.5)
        assert tr.status == TaskStatus.COMPLETED
        assert tr.timestamp  # auto-filled

    def test_failed(self):
        tr = TaskResult(
            task_id="t1", status=TaskStatus.FAILED,
            error="boom", error_type="ValueError",
        )
        assert tr.error == "boom"
        assert tr.error_type == "ValueError"


# ---------------------------------------------------------------------------
# Contracts — ChatMessage
# ---------------------------------------------------------------------------

class TestChatMessage:
    def test_user_message(self):
        msg = ChatMessage(role=MessageRole.USER, content="hello")
        assert msg.role == MessageRole.USER
        assert msg.content == "hello"

    def test_assistant_message(self):
        msg = ChatMessage(role=MessageRole.ASSISTANT, content="hi there", channel="web")
        assert msg.channel == "web"


# ---------------------------------------------------------------------------
# Contracts — ChannelRequest
# ---------------------------------------------------------------------------

class TestChannelRequest:
    def test_basic(self):
        req = ChannelRequest(
            profile_id="owner",
            channel="web",
            channel_conversation_id="c1",
            content="hello",
        )
        assert req.profile_id == "owner"
        assert req.channel == "web"
        assert req.external_message_id is None


# ---------------------------------------------------------------------------
# AppRegistry
# ---------------------------------------------------------------------------

class TestAppRegistry:
    def test_register_and_get_handler(self):
        reg = AppRegistry()
        handler_cls = type("PDFHandler", (), {})
        reg.register_handler([".pdf"], handler_cls)
        assert reg.get_handler(".pdf") is handler_cls
        assert reg.get_handler("pdf") is handler_cls  # without dot
        assert reg.get_handler(".txt") is None

    def test_register_and_get_skill(self):
        reg = AppRegistry()
        skill = type("FakeSkill", (), {"name": "fake"})
        reg.register_skill("fake", skill)
        assert reg.get_skill("fake") is skill
        assert reg.get_skill("nope") is None

    def test_register_and_get_channel(self):
        reg = AppRegistry()
        adapter = type("FakeChannel", (), {"channel": "email"})
        reg.register_channel("email", adapter)
        assert reg.get_channel("email") is adapter
        assert reg.get_channel("slack") is None


# ---------------------------------------------------------------------------
# ChannelAdapter base
# ---------------------------------------------------------------------------

class TestChannelAdapter:
    def test_web_chat_adapter_is_channel_adapter(self):
        assert issubclass(WebChatAdapter, ChannelAdapter)

    def test_cannot_instantiate_base_directly(self):
        with pytest.raises(TypeError):
            ChannelAdapter(None, "owner")  # type: ignore[arg-type]

    def test_subclass_must_implement_handle(self):
        class Incomplete(ChannelAdapter):
            channel = "test"

        with pytest.raises(TypeError):
            Incomplete(None, "owner")  # type: ignore[arg-type]

    def test_concrete_subclass_works(self):
        class FakeConversationService:
            def handle_message(self, **kwargs):
                return {"answer": "ok", "conversation_id": "c1", "message_id": 1}

        class TestAdapter(ChannelAdapter):
            channel = "test"

            def handle(self, payload):
                return self.conversation_service.handle_message(
                    profile_id=self.profile_id,
                    channel=self.channel,
                    channel_conversation_id="c1",
                    content=payload.get("message", ""),
                )

        svc = FakeConversationService()
        adapter = TestAdapter(svc, profile_id="owner")
        result = adapter.handle({"message": "hello"})
        assert result["answer"] == "ok"
        assert adapter.profile_id == "owner"
