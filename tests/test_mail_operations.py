"""
Tests for EmailOperations and DualEmailConfig.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import EmailConfig, DualEmailConfig, _resolve_dual_email, _get_account_config


# ---------------------------------------------------------------------------
# Tests: EmailConfig basics
# ---------------------------------------------------------------------------

class TestEmailConfig:
    """Test EmailConfig dataclass."""

    def test_defaults(self):
        config = EmailConfig()
        assert config.cache_path == "./data/email_cache"
        assert config.mailbox == "INBOX"
        assert config.imap_port == 993
        assert config.smtp_port == 587
        assert config.whitelist == []
        assert config.trigger_pattern == ""

    def test_with_values(self):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            whitelist=["alice@test.com"],
            trigger_pattern="cora",
        )
        assert config.imap_host == "imap.test.com"
        assert config.whitelist == ["alice@test.com"]
        assert config.trigger_pattern == "cora"


# ---------------------------------------------------------------------------
# Tests: DualEmailConfig
# ---------------------------------------------------------------------------

class TestDualEmailConfig:
    """Test DualEmailConfig dataclass."""

    def test_default(self):
        dc = DualEmailConfig()
        assert dc.assistant_name == "Cora"
        assert dc.chat is None
        assert dc.is_dual_account is False

    def test_single_account_mode(self):
        ingest = EmailConfig(imap_host="imap.test.com")
        dc = DualEmailConfig(ingest=ingest)
        assert dc.chat is None
        assert dc.is_dual_account is False

    def test_dual_account_mode(self):
        ingest = EmailConfig(imap_host="imap.goldencrater.com")
        chat = EmailConfig(imap_host="imap.gmail.com")
        dc = DualEmailConfig(ingest=ingest, chat=chat)
        assert dc.is_dual_account is True

    def test_same_host_not_dual(self):
        ingest = EmailConfig(imap_host="imap.test.com")
        chat = EmailConfig(imap_host="imap.test.com")
        dc = DualEmailConfig(ingest=ingest, chat=chat)
        assert dc.is_dual_account is False

    def test_custom_assistant_name(self):
        dc = DualEmailConfig(assistant_name="Cora")
        assert dc.assistant_name == "Cora"


# ---------------------------------------------------------------------------
# Tests: Config resolution helpers
# ---------------------------------------------------------------------------

class TestConfigResolution:
    """Test _get_account_config and _resolve_dual_email."""

    def test_get_account_config_basic(self):
        data = {
            "imap_host": "imap.test.com",
            "imap_port": 993,
            "imap_username": "user@test.com",
            "whitelist": ["alice@test.com"],
        }
        config = _get_account_config(data)
        assert config.imap_host == "imap.test.com"
        assert config.whitelist == ["alice@test.com"]

    def test_resolve_dual_email_nested(self):
        data = {
            "assistant_name": "Cora",
            "account": {
                "imap_host": "imap.shared.com",
                "smtp_host": "smtp.shared.com",
            },
            "ingest": {
                "cache_path": "./data/ingest_cache",
            },
            "chat": {
                "whitelist": ["alice@test.com"],
            },
        }
        dc = _resolve_dual_email(data)
        assert dc.assistant_name == "Cora"
        assert dc.ingest.imap_host == "imap.shared.com"
        assert dc.ingest.cache_path == "./data/ingest_cache"
        assert dc.chat is not None
        assert dc.chat.whitelist == ["alice@test.com"]
        assert dc.chat.imap_host == "imap.shared.com"  # inherited

    def test_resolve_dual_email_flat_legacy(self):
        """Legacy flat format: plugins.email section."""
        data = {
            "cache_path": "./data/email_cache",
            "whitelist": ["alice@test.com"],
            "trigger_pattern": "cora",
        }
        dc = _resolve_dual_email(data)
        assert dc.ingest.cache_path == "./data/email_cache"
        assert dc.ingest.whitelist == ["alice@test.com"]
        assert dc.chat is None  # no chat section = single account

    def test_resolve_dual_email_no_chat(self):
        """No chat section: single account mode."""
        data = {
            "assistant_name": "Cora",
            "account": {
                "imap_host": "imap.test.com",
            },
        }
        dc = _resolve_dual_email(data)
        assert dc.chat is None
        assert dc.ingest.imap_host == "imap.test.com"


# ---------------------------------------------------------------------------
# Tests: EmailOperations (mocked IMAP)
# ---------------------------------------------------------------------------

class TestEmailOperations:
    """Test EmailOperations with mocked IMAP."""

    def test_init(self):
        config = EmailConfig(imap_host="imap.test.com")
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        assert ops.is_connected is False

    @patch("src.mail.operations.IMAPClient")
    def test_connect_success(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        assert ops.is_connected is True
        mock_imap_class.assert_called_once()

    def test_connect_no_host(self):
        config = EmailConfig(imap_host="")
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        with pytest.raises(ConnectionError, match="IMAP host not configured"):
            ops.connect()

    @patch("src.mail.operations.IMAPClient")
    def test_disconnect(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        ops.disconnect()
        assert ops.is_connected is False

    @patch("src.mail.operations.IMAPClient")
    def test_context_manager(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        with EmailOperations(config) as ops:
            assert ops.is_connected is True
        assert ops.is_connected is False

    @patch("src.mail.operations.IMAPClient")
    def test_search(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        # Mock search
        mock_client = mock_imap_class.return_value
        mock_client.search.return_value = [1, 2]
        mock_client.fetch.return_value = {
            1: {
                b"ENVELOPE": MagicMock(
                    subject=b"Test",
                    from_=(b"user@test.com",),
                    message_id=b"<msg@test.com>",
                    date=b"01-Jan-2025",
                ),
                b"FLAGS": (b"\\Seen",),
            },
            2: {
                b"ENVELOPE": MagicMock(
                    subject=b"Hello",
                    from_=(b"bob@test.com",),
                    message_id=b"<msg2@test.com>",
                    date=b"02-Jan-2025",
                ),
                b"FLAGS": (),
            },
        }
        results = ops.search("ALL")
        assert len(results) == 2
        assert results[0]["subject"] == "Test"

    @patch("src.mail.operations.IMAPClient")
    def test_move(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        result = ops.move(42, "Archive")
        assert result is True
        mock_imap_class.return_value.move.assert_called_once_with(42, "Archive")

    @patch("src.mail.operations.IMAPClient")
    def test_delete_trash(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        # Mock list_folders to return Trash
        mock_imap_class.return_value.list_folders.return_value = [
            (b"\\HasNoChildren", b"/", b"INBOX"),
            (b"\\HasNoChildren", b"/", b"Trash"),
        ]
        result = ops.delete(42, use_trash=True)
        assert result is True
        mock_imap_class.return_value.move.assert_called_once_with(42, "Trash")

    @patch("src.mail.operations.IMAPClient")
    def test_get_folders(self, mock_imap_class):
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        from src.mail.operations import EmailOperations
        ops = EmailOperations(config)
        ops.connect()
        mock_imap_class.return_value.list_folders.return_value = [
            (b"\\HasNoChildren", b"/", b"INBOX"),
            (b"\\HasNoChildren", b"/", b"Sent"),
        ]
        folders = ops.get_folders()
        assert "INBOX" in folders
        assert "Sent" in folders
