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
        # Role flags (symmetric with google/microsoft mail integrations)
        assert config.name == ""
        assert config.channel_enabled is False
        assert config.ingestion_enabled is True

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

    def test_same_object_not_dual(self):
        """chat is the SAME config object as ingest → single-account mode."""
        ingest = EmailConfig(imap_host="imap.test.com")
        dc = DualEmailConfig(ingest=ingest, chat=ingest)
        assert dc.is_dual_account is False

    def test_same_host_distinct_accounts_is_dual(self):
        """Two distinct accounts on the SAME host are still two accounts.

        (Identity-based, not host-based: e.g. two Gmail mailboxes.)
        """
        ingest = EmailConfig(imap_host="imap.test.com", imap_username="a@test.com")
        chat = EmailConfig(imap_host="imap.test.com", imap_username="b@test.com")
        dc = DualEmailConfig(ingest=ingest, chat=chat)
        assert dc.is_dual_account is True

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
        # Legacy no-chat: the ingest account also serves chat
        assert dc.ingest.channel_enabled is True
        assert dc.ingest.ingestion_enabled is True


# ---------------------------------------------------------------------------
# Tests: smtp_imap.email named-account format
# ---------------------------------------------------------------------------

class TestNamedAccountsResolution:
    """Test _resolve_dual_email with smtp_imap.email.accounts format."""

    @staticmethod
    def _single_account_data():
        return {
            "assistant_name": "Cora",
            "whitelist": ["alice@test.com"],
            "accounts": {
                "primary": {
                    "channel_enabled": True,
                    "ingestion_enabled": True,
                    "imap_host": "imap.test.com",
                    "imap_username": "me@test.com",
                },
            },
        }

    def test_single_account_both_flags(self):
        """One account with both flags → combined single-account mode."""
        dc = _resolve_dual_email(self._single_account_data())
        assert dc.ingest.name == "primary"
        assert dc.ingest.channel_enabled is True
        assert dc.ingest.ingestion_enabled is True
        assert dc.chat is dc.ingest          # same object = combined
        assert dc.is_dual_account is False
        assert dc.extra_ingest == []
        # Service-level whitelist applied to the channel (= primary) account
        assert dc.ingest.whitelist == ["alice@test.com"]

    def test_dual_accounts_split_flags(self):
        """Channel on one account, ingestion on another → dual mode."""
        data = {
            "assistant_name": "Cora",
            "whitelist": ["alice@test.com"],
            "accounts": {
                "chat": {
                    "channel_enabled": True,
                    "ingestion_enabled": False,
                    "imap_host": "imap.gmail.com",
                    "imap_username": "chat@gmail.com",
                },
                "archive": {
                    "channel_enabled": False,
                    "ingestion_enabled": True,
                    "imap_host": "imap.oldhost.com",
                },
            },
        }
        dc = _resolve_dual_email(data)
        assert dc.ingest.name == "archive"
        assert dc.ingest.ingestion_enabled is True
        assert dc.chat is not None
        assert dc.chat.name == "chat"
        assert dc.chat.channel_enabled is True
        assert dc.chat.ingestion_enabled is False
        assert dc.is_dual_account is True
        # Whitelist follows the channel account, not the ingest account
        assert dc.chat.whitelist == ["alice@test.com"]
        assert dc.ingest.whitelist == []

    def test_two_channel_accounts_rejected(self):
        """Only one account may be the communication channel."""
        data = {
            "accounts": {
                "a": {"channel_enabled": True, "imap_host": "imap.a.com"},
                "b": {"channel_enabled": True, "imap_host": "imap.b.com"},
            },
        }
        with pytest.raises(ValueError, match="channel_enabled"):
            _resolve_dual_email(data)

    def test_multiple_ingestion_accounts(self):
        """Any number of ingestion accounts; extras land in extra_ingest."""
        data = {
            "assistant_name": "Cora",
            "accounts": {
                "primary": {
                    "channel_enabled": True,
                    "ingestion_enabled": True,
                    "imap_host": "imap.primary.com",
                },
                "work": {
                    "ingestion_enabled": True,
                    "imap_host": "imap.work.com",
                },
                "archive": {
                    "ingestion_enabled": True,
                    "imap_host": "imap.archive.com",
                },
            },
        }
        dc = _resolve_dual_email(data)
        assert dc.ingest.name == "primary"
        assert dc.is_dual_account is False       # chat IS primary (same object)
        assert [a.name for a in dc.extra_ingest] == ["work", "archive"]
        assert [a.name for a in dc.ingestion_accounts] == [
            "primary", "work", "archive",
        ]
        assert [a.name for a in dc.all_accounts] == [
            "primary", "work", "archive",
        ]

    def test_channel_only_account(self):
        """Channel flag without ingestion → primary reuses the channel account."""
        data = {
            "accounts": {
                "chat": {
                    "channel_enabled": True,
                    "ingestion_enabled": False,
                    "imap_host": "imap.gmail.com",
                },
            },
        }
        dc = _resolve_dual_email(data)
        assert dc.ingest is dc.chat
        assert dc.ingest.ingestion_enabled is False
        assert dc.is_dual_account is False
        assert dc.ingestion_accounts == []

    def test_flags_default_when_omitted(self):
        """Omitted flags default to ingestion on, channel off."""
        data = {"accounts": {"notes": {"imap_host": "imap.test.com"}}}
        dc = _resolve_dual_email(data)
        assert dc.ingest.name == "notes"
        assert dc.ingest.channel_enabled is False
        assert dc.ingest.ingestion_enabled is True

    def test_assistant_name_propagates_to_all_accounts(self):
        data = {
            "assistant_name": "Cora",
            "accounts": {
                "a": {"ingestion_enabled": True},
                "b": {"ingestion_enabled": True},
            },
        }
        dc = _resolve_dual_email(data)
        for acct in dc.all_accounts:
            assert acct.assistant_name == "Cora"

    def test_empty_accounts(self):
        dc = _resolve_dual_email({"accounts": {}})
        assert dc.ingest.imap_host == ""
        assert dc.chat is None
        assert dc.is_dual_account is False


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
