"""
Tests for EmailIdleService (push-based email monitoring).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

from src.channels.email_idle import EmailIdleService
from src.config import EmailConfig
from src.ingestion.email_utils import ParsedEmail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_parsed_email(
    subject: str = "Test Subject",
    sender: str = "alice@test.com",
    body: str = "Hello",
    message_id: str = "<msg-001@test.com>",
) -> ParsedEmail:
    """Create a ParsedEmail for testing."""
    return ParsedEmail(
        subject=subject,
        sender=sender,
        recipients_to=["recipient@test.com"],
        body_plain=body,
        message_id=message_id,
    )


# ---------------------------------------------------------------------------
# Tests: EmailIdleService initialization
# ---------------------------------------------------------------------------

class TestEmailIdleServiceInit:
    """Test EmailIdleService initialization."""

    def test_init_default_cache(self):
        """Test initialization with default cache path."""
        config = EmailConfig(cache_path="./data/email_cache")
        service = EmailIdleService(config)

        assert service.config == config
        assert service._cache_path == Path("./data/email_cache")
        assert service.is_running is False

    def test_init_custom_cache(self):
        """Test initialization with custom cache path."""
        config = EmailConfig(cache_path="./data/default")
        service = EmailIdleService(config, cache_path="/tmp/custom")

        assert service._cache_path == Path("/tmp/custom")

    def test_init_with_callback(self):
        """Test initialization with custom callback."""
        config = EmailConfig()
        callback = MagicMock()
        service = EmailIdleService(config, on_message=callback)

        assert service._on_message == callback


# ---------------------------------------------------------------------------
# Tests: EmailIdleService.start/stop
# ---------------------------------------------------------------------------

class TestEmailIdleServiceLifecycle:
    """Test start/stop lifecycle."""

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_start(self, mock_manager_class):
        """Test starting the service."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        service = EmailIdleService(config)

        service.start()

        assert service.is_running is True
        mock_manager_class.assert_called_once()
        mock_manager_class.return_value.connect.assert_called_once()
        mock_manager_class.return_value.start_idle.assert_called_once()

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_stop(self, mock_manager_class):
        """Test stopping the service."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        service = EmailIdleService(config)

        service.start()
        service.stop()

        assert service.is_running is False
        mock_manager_class.return_value.stop_idle.assert_called_once()
        mock_manager_class.return_value.disconnect.assert_called_once()

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_start_already_running(self, mock_manager_class):
        """Test starting when already running."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        service = EmailIdleService(config)

        service.start()
        service.start()  # Second call should be no-op

        assert service.is_running is True
        # connect should only be called once
        mock_manager_class.return_value.connect.assert_called_once()

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_start_connection_error(self, mock_manager_class):
        """Test start fails on connection error."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        service = EmailIdleService(config)

        mock_manager_class.return_value.connect.side_effect = ConnectionError(
            "Connection failed"
        )

        with pytest.raises(ConnectionError):
            service.start()

        assert service.is_running is False


# ---------------------------------------------------------------------------
# Tests: EmailIdleService._on_new_message
# ---------------------------------------------------------------------------

class TestEmailIdleServiceMessage:
    """Test message handling."""

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_on_new_message_default(self, mock_manager_class, tmp_path):
        """Test default message handling (save to cache)."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            cache_path=str(tmp_path / "email_cache"),
        )
        service = EmailIdleService(config)
        service._running = True
        service._manager = mock_manager_class.return_value

        # Mock fetch_unseen to return a test message
        parsed = _make_parsed_email(
            subject="Test Message",
            message_id="<test-msg@test.com>",
        )
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {
                "uid": 1,
                "message_id": "<test-msg@test.com>",
                "parsed": parsed,
                "raw": b"raw email bytes",
            }
        ]
        mock_manager_class.return_value.is_connected = True

        # Trigger callback
        service._on_new_message(uid=1)

        # Check that email was saved to cache
        cache_dir = tmp_path / "email_cache"
        eml_files = list(cache_dir.glob("*.eml"))
        assert len(eml_files) == 1
        assert eml_files[0].read_bytes() == b"raw email bytes"

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_on_new_message_custom_callback(self, mock_manager_class):
        """Test custom message callback."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        callback = MagicMock()
        service = EmailIdleService(config, on_message=callback)
        service._running = True
        service._manager = mock_manager_class.return_value

        # Mock fetch_unseen
        parsed = _make_parsed_email(message_id="<msg@test.com>")
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {
                "uid": 1,
                "message_id": "<msg@test.com>",
                "parsed": parsed,
                "raw": b"raw",
            }
        ]
        mock_manager_class.return_value.is_connected = True

        service._on_new_message(uid=1)

        callback.assert_called_once_with(parsed, b"raw")


# ---------------------------------------------------------------------------
# Tests: EmailIdleService.fetch_and_process
# ---------------------------------------------------------------------------

class TestFetchAndProcess:
    """Test manual fetch and process."""

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_fetch_and_process(self, mock_manager_class, tmp_path):
        """Test manual fetch processes unseen messages."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            cache_path=str(tmp_path / "email_cache"),
        )
        service = EmailIdleService(config)

        # Mock fetch_unseen to return messages
        parsed1 = _make_parsed_email(
            subject="Message 1",
            message_id="<msg1@test.com>",
        )
        parsed2 = _make_parsed_email(
            subject="Message 2",
            message_id="<msg2@test.com>",
        )
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {"uid": 1, "message_id": "<msg1@test.com>", "parsed": parsed1, "raw": b"raw1"},
            {"uid": 2, "message_id": "<msg2@test.com>", "parsed": parsed2, "raw": b"raw2"},
        ]
        mock_manager_class.return_value.is_connected = True

        count = service.fetch_and_process()

        assert count == 2
        # Both messages should be cached
        cache_dir = tmp_path / "email_cache"
        eml_files = list(cache_dir.glob("*.eml"))
        assert len(eml_files) == 2


# ---------------------------------------------------------------------------
# Tests: EmailIdleService._is_chat_message routing
# ---------------------------------------------------------------------------

class TestIsChatMessage:
    """Test chat message routing logic."""

    def test_whitelist_and_trigger_match(self):
        """Message matches both whitelist and trigger -> chat."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        service = EmailIdleService(config)
        parsed = _make_parsed_email(sender="alice@test.com", subject="Cora search my inbox")
        assert service._is_chat_message(parsed) is True

    def test_whitelist_match_no_trigger(self):
        """Sender matches whitelist but subject missing trigger -> ingestion."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        service = EmailIdleService(config)
        parsed = _make_parsed_email(sender="alice@test.com", subject="Hello")
        assert service._is_chat_message(parsed) is False

    def test_trigger_match_no_whitelist(self):
        """Subject matches trigger but sender not in whitelist -> ingestion."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        service = EmailIdleService(config)
        parsed = _make_parsed_email(sender="bob@test.com", subject="Cora help")
        assert service._is_chat_message(parsed) is False

    def test_empty_whitelist_no_trigger(self):
        """No whitelist, no trigger -> nothing routes to chat."""
        config = EmailConfig()
        service = EmailIdleService(config)
        parsed = _make_parsed_email()
        assert service._is_chat_message(parsed) is False

    def test_trigger_only_no_whitelist(self):
        """Trigger pattern only (no whitelist) -> subject match routes to chat."""
        config = EmailConfig(trigger_pattern="cora")
        service = EmailIdleService(config)
        parsed = _make_parsed_email(subject="Cora, what's up?")
        assert service._is_chat_message(parsed) is True

    def test_trigger_case_insensitive(self):
        """Trigger matching is case-insensitive."""
        config = EmailConfig(trigger_pattern="cora")
        service = EmailIdleService(config)
        parsed = _make_parsed_email(subject="CORA Search My Inbox")
        assert service._is_chat_message(parsed) is True

    def test_whitelist_partial_match(self):
        """Whitelist matching is substring-based."""
        config = EmailConfig(whitelist=["goldencrater.com"])
        service = EmailIdleService(config)
        parsed = _make_parsed_email(sender="you@example.com")
        assert service._is_chat_message(parsed) is True

    def test_trigger_override_takes_precedence(self):
        """trigger_override takes precedence over config.trigger_pattern."""
        config = EmailConfig(trigger_pattern="old")
        service = EmailIdleService(config, trigger_override="new")
        parsed = _make_parsed_email(subject="new command")
        assert service._is_chat_message(parsed) is True
        parsed_no_match = _make_parsed_email(subject="old command")
        assert service._is_chat_message(parsed_no_match) is False

    def test_trigger_override_with_whitelist(self):
        """trigger_override works with whitelist."""
        config = EmailConfig(whitelist=["alice@test.com"])
        service = EmailIdleService(config, trigger_override="cora")
        parsed = _make_parsed_email(sender="alice@test.com", subject="Cora search")
        assert service._is_chat_message(parsed) is True
        # Wrong trigger
        parsed_bad = _make_parsed_email(sender="alice@test.com", subject="Hello")
        assert service._is_chat_message(parsed_bad) is False

    def test_whitelist_only_no_trigger(self):
        """Whitelist without trigger — all whitelisted messages route to chat."""
        config = EmailConfig(whitelist=["alice@test.com"])
        service = EmailIdleService(config)
        parsed = _make_parsed_email(sender="alice@test.com", subject="Any subject")
        assert service._is_chat_message(parsed) is True


# ---------------------------------------------------------------------------
# Tests: EmailIdleService routing callbacks
# ---------------------------------------------------------------------------

class TestMessageRouting:
    """Test that messages route to correct callbacks."""

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_chat_message_routes_to_on_chat(self, mock_manager_class):
        """Chat message triggers on_chat callback."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        chat_callback = MagicMock()
        ingest_callback = MagicMock()
        service = EmailIdleService(config, on_message=ingest_callback, on_chat=chat_callback)
        service._running = True
        service._manager = mock_manager_class.return_value

        parsed = _make_parsed_email(sender="alice@test.com", subject="Cora search")
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {"uid": 1, "message_id": "<msg@test.com>", "parsed": parsed, "raw": b"raw"}
        ]
        mock_manager_class.return_value.is_connected = True

        service._on_new_message(uid=1)

        chat_callback.assert_called_once_with(parsed, b"raw")
        ingest_callback.assert_not_called()

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_ingestion_message_routes_to_on_message(self, mock_manager_class):
        """Non-chat message triggers on_message callback."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        chat_callback = MagicMock()
        ingest_callback = MagicMock()
        service = EmailIdleService(config, on_message=ingest_callback, on_chat=chat_callback)
        service._running = True
        service._manager = mock_manager_class.return_value

        parsed = _make_parsed_email(sender="bob@test.com", subject="Hello")
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {"uid": 1, "message_id": "<msg@test.com>", "parsed": parsed, "raw": b"raw"}
        ]
        mock_manager_class.return_value.is_connected = True

        service._on_new_message(uid=1)

        ingest_callback.assert_called_once_with(parsed, b"raw")
        chat_callback.assert_not_called()

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_catchup_routes_correctly(self, mock_manager_class, tmp_path):
        """Startup catch-up routes messages correctly."""
        config = EmailConfig(
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
            imap_host="imap.test.com",
            imap_username="user@test.com",
            cache_path=str(tmp_path / "email_cache"),
        )
        service = EmailIdleService(config)
        service._running = True
        service._manager = mock_manager_class.return_value

        # One chat message, one ingestion message
        chat_msg = _make_parsed_email(sender="alice@test.com", subject="Cora search", message_id="<chat@test.com>")
        ingest_msg = _make_parsed_email(sender="bob@test.com", subject="Newsletter", message_id="<ingest@test.com>")

        mock_manager_class.return_value.fetch_unseen.return_value = [
            {"uid": 1, "message_id": "<chat@test.com>", "parsed": chat_msg, "raw": b"chat_raw"},
            {"uid": 2, "message_id": "<ingest@test.com>", "parsed": ingest_msg, "raw": b"ingest_raw"},
        ]
        mock_manager_class.return_value.is_connected = True

        count = service._catchup_unseen()

        assert count == 2
        # Both should be marked as seen
        assert mock_manager_class.return_value.mark_seen.call_count == 2


# ---------------------------------------------------------------------------
# Tests: EmailIdleService.startup catch-up
# ---------------------------------------------------------------------------

class TestStartupCatchup:
    """Test startup catch-up behavior."""

    @patch("src.channels.email_idle.IMAPClientManager")
    def test_start_performs_catchup(self, mock_manager_class):
        """start() fetches unseen messages before entering IDLE."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        service = EmailIdleService(config)

        # Mock fetch_unseen to return messages during catch-up
        mock_manager_class.return_value.fetch_unseen.return_value = [
            {"uid": 1, "message_id": "<msg1@test.com>",
             "parsed": _make_parsed_email(message_id="<msg1@test.com>"),
             "raw": b"raw1"},
        ]
        mock_manager_class.return_value.is_connected = True

        service.start()

        # Verify catch-up happened (fetch_unseen called before start_idle)
        mock_manager_class.return_value.fetch_unseen.assert_called()
        mock_manager_class.return_value.start_idle.assert_called_once()
        assert service.is_running is True


# ---------------------------------------------------------------------------
# Tests: EmailIdleService property
# ---------------------------------------------------------------------------

class TestIdleServiceProperty:
    """Test service properties."""

    def test_is_running_default(self):
        """Test is_running is False by default."""
        config = EmailConfig()
        service = EmailIdleService(config)
        assert service.is_running is False
