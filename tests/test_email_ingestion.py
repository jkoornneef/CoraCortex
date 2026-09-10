"""
Tests for email ingestion pipeline.

Covers:
- Email metadata extraction (email_metadata.py)
- Email-specific thread chunking (chunking.py)
- Email operations skill (plugins/skills/email_ops.py)
"""

from __future__ import annotations

import tempfile
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.email_metadata import (
    EmailMetadata,
    build_thread_metadata,
    extract_email_metadata,
    extract_metadata_from_bytes,
    extract_metadata_from_file,
)
from src.ingestion.chunking import chunk_email_thread, chunk_text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_email_bytes(
    subject: str = "Test Subject",
    sender: str = "alice@example.com",
    to: str = "bob@example.com",
    body: str = "Hello, world!",
    cc: str = "",
    in_reply_to: str = "",
    message_id: str = "<msg-001@example.com>",
    references: str = "",
) -> bytes:
    """Create a simple test email as bytes."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if message_id:
        msg["Message-ID"] = message_id
    if references:
        msg["References"] = references
    msg.set_content(body)
    return msg.as_bytes()


def _make_email_file(
    tmpdir: Path,
    filename: str = "test.eml",
    **kwargs,
) -> Path:
    """Write a test email to a temporary .eml file and return its path."""
    path = tmpdir / filename
    path.write_bytes(_make_email_bytes(**kwargs))
    return path


def _format_thread_markdown(messages: list[dict]) -> str:
    """Format a list of email dicts as a concatenated thread Markdown."""
    sections = []
    for m in messages:
        sections.append(f"# {m.get('subject', '(no subject)')}")
        sections.append("## Headers")
        sections.append(f"**From:** {m.get('sender', '')}")
        sections.append(f"**To:** {m.get('to', '')}")
        if m.get("date"):
            sections.append(f"**Date:** {m['date']}")
        if m.get("in_reply_to"):
            sections.append(f"**In-Reply-To:** {m['in_reply_to']}")
        sections.append("")
        sections.append("## Body")
        sections.append(m.get("body", ""))
        sections.append("")
    return "\n".join(sections)


# ===========================================================================
# Tests: EmailMetadata dataclass
# ===========================================================================

class TestEmailMetadata:
    """Test EmailMetadata data model."""

    def test_defaults(self):
        meta = EmailMetadata()
        assert meta.message_id == ""
        assert meta.sender == ""
        assert meta.recipients_to == []
        assert meta.is_reply is False
        assert meta.thread_depth == 0

    def test_is_reply(self):
        meta = EmailMetadata(in_reply_to="<parent@example.com>")
        assert meta.is_reply is True

    def test_recipients_all_deduplication(self):
        meta = EmailMetadata(
            recipients_to=["a@x.com", "b@x.com"],
            recipients_cc=["b@x.com", "c@x.com"],
            recipients_bcc=["c@x.com", "d@x.com"],
        )
        all_rcpt = meta.recipients_all
        assert all_rcpt == ["a@x.com", "b@x.com", "c@x.com", "d@x.com"]

    def test_to_dict(self):
        meta = EmailMetadata(
            message_id="<m1>",
            subject="Hello",
            sender="a@x.com",
            recipients_to=["b@x.com"],
        )
        d = meta.to_dict()
        assert d["message_id"] == "<m1>"
        assert d["subject"] == "Hello"
        assert d["sender"] == "a@x.com"
        assert d["recipients_to"] == "b@x.com"
        assert d["thread_depth"] == 0

    def test_to_vector_metadata(self):
        meta = EmailMetadata(
            message_id="<m1>",
            subject="Hello",
            thread_participants=["a@x.com", "b@x.com"],
        )
        vm = meta.to_vector_metadata()
        assert vm["message_id"] == "<m1>"
        # Lists are joined by format_recipients with ", "
        assert vm["thread_participants"] == "a@x.com, b@x.com"


# ===========================================================================
# Tests: extract_email_metadata
# ===========================================================================

class TestExtractEmailMetadata:
    """Test metadata extraction from email bytes/files."""

    def test_extract_from_bytes(self):
        raw = _make_email_bytes(
            subject="Test",
            sender="alice@example.com",
            to="bob@example.com",
            body="Hello body",
            message_id="<msg-001@example.com>",
        )
        meta = extract_metadata_from_bytes(raw)
        assert meta.subject == "Test"
        assert meta.sender == "alice@example.com"
        assert "bob@example.com" in meta.recipients_to
        assert meta.message_id == "<msg-001@example.com>"
        # Email parsing may include a trailing newline from the MIME part
        assert meta.body_length >= len("Hello body")
        assert meta.body_preview == "Hello body"
        assert meta.source_type == "email"

    def test_extract_from_file(self, tmp_path):
        path = _make_email_file(
            tmp_path,
            subject="File Test",
            sender="a@x.com",
            body="File body content",
        )
        meta = extract_metadata_from_file(path)
        assert meta.subject == "File Test"
        assert meta.sender == "a@x.com"
        assert meta.file_path == str(path)

    def test_extract_reply_metadata(self):
        raw = _make_email_bytes(
            subject="Re: Discussion",
            sender="bob@example.com",
            to="alice@example.com",
            body="My reply",
            in_reply_to="<original@example.com>",
            message_id="<reply-001@example.com>",
            references="<original@example.com>",
        )
        meta = extract_email_metadata(raw)
        assert meta.is_reply is True
        assert meta.in_reply_to == "<original@example.com>"
        assert meta.thread_id == "<original@example.com>"
        assert meta.thread_depth >= 1

    def test_body_preview_truncation(self):
        long_body = "x" * 500
        raw = _make_email_bytes(body=long_body)
        meta = extract_metadata_from_bytes(raw)
        assert len(meta.body_preview) <= 200
        # Email parsing may include a trailing newline from the MIME part
        assert meta.body_length >= 500

    def test_thread_participants(self):
        raw = _make_email_bytes(sender="alice@example.com")
        meta = extract_email_metadata(raw)
        assert "alice@example.com" in meta.thread_participants


# ===========================================================================
# Tests: build_thread_metadata
# ===========================================================================

class TestBuildThreadMetadata:
    """Test thread-level metadata aggregation."""

    def test_empty_messages(self):
        result = build_thread_metadata([])
        assert result == {}

    def test_single_message(self):
        meta = EmailMetadata(
            message_id="<m1>",
            thread_id="<m1>",
            sender="alice@x.com",
            recipients_to=["bob@x.com"],
            subject="Hello",
            date="2026-01-01",
        )
        result = build_thread_metadata([meta])
        assert result["thread_id"] == "<m1>"
        assert result["message_count"] == 1
        assert "alice@x.com" in result["participant_list"]
        assert "bob@x.com" in result["participant_list"]
        assert result["subject"] == "Hello"

    def test_thread_of_three(self):
        messages = [
            EmailMetadata(
                message_id="<m1>", thread_id="<m1>",
                sender="alice@x.com", recipients_to=["bob@x.com"],
                subject="Re: Plans", date="2026-01-03",
            ),
            EmailMetadata(
                message_id="<m2>", thread_id="<m1>",
                sender="bob@x.com", recipients_to=["alice@x.com"],
                subject="Re: Plans", date="2026-01-02",
            ),
            EmailMetadata(
                message_id="<m3>", thread_id="<m1>",
                sender="alice@x.com", recipients_to=["bob@x.com"],
                subject="Plans", date="2026-01-01",
            ),
        ]
        result = build_thread_metadata(messages)
        assert result["message_count"] == 3
        assert set(result["participant_list"]) == {"alice@x.com", "bob@x.com"}
        assert result["date_range"] == "2026-01-01 – 2026-01-03"

    def test_has_attachments(self):
        messages = [
            EmailMetadata(message_id="<m1>", thread_id="<m1>", has_attachments=False),
            EmailMetadata(message_id="<m2>", thread_id="<m1>", has_attachments=True),
        ]
        result = build_thread_metadata(messages)
        assert result["has_attachments"] is True


# ===========================================================================
# Tests: chunk_email_thread
# ===========================================================================

class TestChunkEmailThread:
    """Test email-specific thread chunking."""

    def test_single_message(self):
        text = _format_thread_markdown([
            {"subject": "Hello", "sender": "a@x.com", "to": "b@x.com", "body": "Hi there!"},
        ])
        chunks = chunk_email_thread(text, chunk_size=500)
        assert len(chunks) == 1
        assert "# Hello" in chunks[0]

    def test_multiple_messages_fit(self):
        """Multiple small messages should stay together in one chunk."""
        text = _format_thread_markdown([
            {"subject": "Re: Plans", "sender": "a@x.com", "to": "b@x.com", "body": "Short reply"},
            {"subject": "Re: Plans", "sender": "b@x.com", "to": "a@x.com", "body": "Short reply 2"},
        ])
        chunks = chunk_email_thread(text, chunk_size=1000)
        assert len(chunks) == 1
        assert "# Re: Plans" in chunks[0]

    def test_messages_split_across_chunks(self):
        """When combined messages exceed chunk_size, split into multiple chunks."""
        long_body = "Word " * 200  # ~1000 chars
        text = _format_thread_markdown([
            {"subject": "Re: Big thread", "sender": "a@x.com", "to": "b@x.com", "body": long_body},
            {"subject": "Re: Big thread", "sender": "b@x.com", "to": "a@x.com", "body": long_body},
        ])
        chunks = chunk_email_thread(text, chunk_size=800)
        assert len(chunks) >= 2
        # Both messages should be represented
        all_text = "\n".join(chunks)
        assert "a@x.com" in all_text
        assert "b@x.com" in all_text

    def test_single_oversized_message(self):
        """A single email exceeding chunk_size should be split internally."""
        huge_body = "Line " * 500  # ~2500 chars
        text = _format_thread_markdown([
            {"subject": "Huge email", "sender": "a@x.com", "to": "b@x.com", "body": huge_body},
        ])
        chunks = chunk_email_thread(text, chunk_size=1000)
        assert len(chunks) >= 2
        # First chunk should have full headers
        assert "# Huge email" in chunks[0]
        assert "## Headers" in chunks[0]

    def test_empty_text(self):
        assert chunk_email_thread("") == []
        assert chunk_email_thread("   ") == []

    def test_invalid_chunk_size(self):
        with pytest.raises(ValueError):
            chunk_email_thread("test", chunk_size=0)

    def test_fallback_to_generic_chunker(self):
        """Text without email structure falls back to generic chunking."""
        plain_text = "# Not an email\n\nJust some markdown content.\n\n## Section\n\nMore content."
        chunks = chunk_email_thread(plain_text, chunk_size=200)
        assert len(chunks) >= 1
        assert "Not an email" in chunks[0]


# ===========================================================================
# Tests: EmailOpsSkill (mocked IMAP)
# ===========================================================================

class TestEmailOpsSkill:
    """Test the email operations skill with mocked IMAP."""

    def _make_skill(self):
        """Create an EmailOpsSkill with a mock config."""
        from src.config import EmailConfig
        from src.plugins.skills.email_ops import EmailOpsSkill
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="test@test.com",
            imap_password="pass",
            smtp_host="smtp.test.com",
            smtp_port=587,
            smtp_username="test@test.com",
            smtp_password="pass",
        )
        return EmailOpsSkill(config=config)

    def test_unknown_action(self):
        skill = self._make_skill()
        result = skill.execute(action="nonexistent")
        assert result["success"] is False
        assert "Unknown action" in result["output"]

    def test_search_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.search.return_value = [
            {"uid": 1, "subject": "Hello", "sender": "a@x.com", "date": "2026-01-01", "flags": []},
            {"uid": 2, "subject": "World", "sender": "b@x.com", "date": "2026-01-02", "flags": ["\\Seen"]},
        ]
        skill._ops = mock_ops
        result = skill.execute(action="search", criteria="ALL")
        assert result["success"] is True
        assert "2 messages" in result["output"]
        assert "Hello" in result["output"]
        mock_ops.search.assert_called_once_with("ALL")

    def test_search_empty(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.search.return_value = []
        skill._ops = mock_ops
        result = skill.execute(action="search", criteria="FROM", args=["nobody@x.com"])
        assert result["success"] is True
        assert "No messages" in result["output"]

    def test_read_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.read.return_value = {
            "uid": 42,
            "subject": "Test Read",
            "sender": "a@x.com",
            "recipients_to": ["b@x.com"],
            "recipients_cc": [],
            "date": "2026-06-01",
            "body": "Read this body.",
            "flags": [],
            "has_attachments": False,
            "message_id": "<m1>",
        }
        skill._ops = mock_ops
        result = skill.execute(action="read", uid=42)
        assert result["success"] is True
        assert "Test Read" in result["output"]
        assert "Read this body." in result["output"]
        mock_ops.read.assert_called_once_with(42)

    def test_read_not_found(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.read.return_value = {}
        skill._ops = mock_ops
        result = skill.execute(action="read", uid=999)
        assert result["success"] is False
        assert "not found" in result["output"].lower() or "No message" in result["output"]

    def test_send_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.send.return_value = True
        skill._ops = mock_ops
        result = skill.execute(
            action="send",
            to="bob@example.com",
            subject="Hello",
            body="Test body",
        )
        assert result["success"] is True
        assert "sent" in result["output"].lower()
        mock_ops.send.assert_called_once()

    def test_send_missing_to(self):
        skill = self._make_skill()
        result = skill.execute(action="send", subject="Hi", body="test")
        assert result["success"] is False
        assert "required" in result["output"].lower()

    def test_send_missing_subject(self):
        skill = self._make_skill()
        result = skill.execute(action="send", to="a@x.com", body="test")
        assert result["success"] is False
        assert "required" in result["output"].lower()

    def test_reply_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.read.return_value = {
            "uid": 10,
            "subject": "Re: Plans",
            "sender": "alice@x.com",
            "message_id": "<orig@x.com>",
        }
        mock_ops.send.return_value = True
        skill._ops = mock_ops
        result = skill.execute(action="reply", uid=10, body="My reply")
        assert result["success"] is True
        assert "sent" in result["output"].lower()
        mock_ops.send.assert_called_once()

    def test_reply_missing_uid(self):
        skill = self._make_skill()
        result = skill.execute(action="reply", body="test")
        assert result["success"] is False

    def test_move_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.move.return_value = True
        skill._ops = mock_ops
        result = skill.execute(action="move", uid=5, dest_folder="Archive")
        assert result["success"] is True
        assert "moved" in result["output"].lower()
        mock_ops.move.assert_called_once_with(5, "Archive")

    def test_delete_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.delete.return_value = True
        skill._ops = mock_ops
        result = skill.execute(action="delete", uid=7, use_trash=True)
        assert result["success"] is True
        assert "trashed" in result["output"].lower()
        mock_ops.delete.assert_called_once_with(7, use_trash=True)

    def test_folders_action(self):
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.get_folders.return_value = ["INBOX", "Sent", "Trash"]
        skill._ops = mock_ops
        result = skill.execute(action="folders")
        assert result["success"] is True
        assert "INBOX" in result["output"]
        assert "Sent" in result["output"]

    def test_action_exception_handling(self):
        """Skill should catch exceptions and return failure."""
        skill = self._make_skill()
        mock_ops = MagicMock()
        mock_ops.search.side_effect = ConnectionError("IMAP down")
        skill._ops = mock_ops
        result = skill.execute(action="search", criteria="ALL")
        assert result["success"] is False
        assert "IMAP down" in result["output"]


# ===========================================================================
# Tests: Email-specific chunking integration with generic processor
# ===========================================================================

class TestEmailChunkingIntegration:
    """Test that email content flows through the correct chunker."""

    def test_generic_chunker_for_non_email(self):
        """Non-email content should use generic chunk_text."""
        md = "# Title\n\nSome content.\n\n## Section\n\nMore content."
        chunks = chunk_text(md, chunk_size=200)
        assert len(chunks) >= 1

    def test_email_chunker_preserves_headers(self):
        """Email chunking should keep headers with their body."""
        text = _format_thread_markdown([
            {
                "subject": "Important Update",
                "sender": "boss@company.com",
                "to": "team@company.com",
                "date": "2026-09-01",
                "body": "Please review the attached report.",
            },
        ])
        chunks = chunk_email_thread(text, chunk_size=500)
        assert len(chunks) == 1
        # Headers and body should be in the same chunk
        assert "## Headers" in chunks[0]
        assert "## Body" in chunks[0]
        assert "boss@company.com" in chunks[0]
        assert "Please review" in chunks[0]

    def test_thread_preserves_reply_chain(self):
        """All messages in a short thread should be in the same chunk."""
        text = _format_thread_markdown([
            {"subject": "Re: Q3 Budget", "sender": "cfo@co.com", "to": "mgr@co.com", "body": "Approved."},
            {"subject": "Re: Q3 Budget", "sender": "mgr@co.com", "to": "cfo@co.com", "body": "Thanks!"},
            {"subject": "Q3 Budget", "sender": "mgr@co.com", "to": "cfo@co.com", "body": "Please approve."},
        ])
        chunks = chunk_email_thread(text, chunk_size=2000)
        assert len(chunks) == 1
        assert "Approved." in chunks[0]
        assert "Thanks!" in chunks[0]
        assert "Please approve." in chunks[0]
