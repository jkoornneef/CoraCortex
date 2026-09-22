"""
Tests for email transport layer (IMAPClient + smtplib).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import EmailConfig
from src.channels.email_transport import IMAPClientManager, send_email


# ---------------------------------------------------------------------------
# Tests: IMAPClientManager
# ---------------------------------------------------------------------------

class TestIMAPClientManager:
    """Test IMAPClientManager connection and IDLE."""

    def test_init(self):
        """Test manager initialization."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
        )
        manager = IMAPClientManager(config)
        assert manager.is_connected is False

    @patch("src.channels.email_transport.IMAPClient")
    def test_connect_success(self, mock_imap_class):
        """Test successful connection."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_port=993,
            imap_username="user@test.com",
            imap_password="pass",
            imap_use_ssl=True,
            mailbox="INBOX",
        )
        manager = IMAPClientManager(config)
        manager.connect()

        assert manager.is_connected is True
        mock_imap_class.assert_called_once()

    def test_connect_no_host(self):
        """Test connection failure without host."""
        config = EmailConfig(imap_host="", imap_username="user@test.com")
        manager = IMAPClientManager(config)

        with pytest.raises(ConnectionError, match="IMAP host not configured"):
            manager.connect()

    def test_connect_no_username(self):
        """Test connection failure without username."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="")
        manager = IMAPClientManager(config)

        with pytest.raises(ConnectionError, match="IMAP username not configured"):
            manager.connect()

    @patch("src.channels.email_transport.IMAPClient")
    def test_disconnect(self, mock_imap_class):
        """Test graceful disconnect."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        manager = IMAPClientManager(config)
        manager.connect()
        assert manager.is_connected is True

        manager.disconnect()
        assert manager.is_connected is False

    @patch("src.channels.email_transport.IMAPClient")
    def test_context_manager(self, mock_imap_class):
        """Test context manager usage."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        with IMAPClientManager(config) as manager:
            assert manager.is_connected is True
        assert manager.is_connected is False

    @patch("src.channels.email_transport.IMAPClient")
    def test_fetch_unseen(self, mock_imap_class):
        """Test fetching unseen messages."""
        config = EmailConfig(
            imap_host="imap.test.com",
            imap_username="user@test.com",
            imap_password="pass",
        )
        manager = IMAPClientManager(config)
        manager.connect()

        # Mock search to return one UID
        mock_client = mock_imap_class.return_value
        mock_client.search.return_value = [1]

        # Mock fetch to return a test email
        from email.message import EmailMessage

        msg = EmailMessage()
        msg["Subject"] = "Test"
        msg["From"] = "test@test.com"
        msg.set_content("Hello")
        # IMAPClient returns byte-keyed response dicts
        mock_client.fetch.return_value = {1: {b"RFC822": msg.as_bytes()}}

        messages = manager.fetch_unseen()

        assert len(messages) == 1
        assert messages[0]["uid"] == 1
        assert messages[0]["parsed"].subject == "Test"


# ---------------------------------------------------------------------------
# Tests: send_email
# ---------------------------------------------------------------------------

class TestSendEmail:
    """Test outbound email sending."""

    def test_send_no_host(self):
        """Test send failure without SMTP host."""
        config = EmailConfig(smtp_host="")
        result = send_email(
            config, to="test@test.com", subject="Test", body="Hello"
        )
        assert result is False

    def test_send_no_recipients(self):
        """Test send failure without recipients."""
        config = EmailConfig(
            smtp_host="smtp.test.com", smtp_username="user@test.com"
        )
        result = send_email(config, to=[], subject="Test", body="Hello")
        assert result is False

    @patch("src.channels.email_transport.smtplib.SMTP")
    def test_send_success(self, mock_smtp):
        """Test successful email send."""
        config = EmailConfig(
            smtp_host="smtp.test.com",
            smtp_port=587,
            smtp_username="user@test.com",
            smtp_password="pass",
            smtp_use_tls=True,
        )
        result = send_email(
            config,
            to="recipient@test.com",
            subject="Test",
            body="Hello",
        )
        assert result is True
        mock_smtp.assert_called_once()

    @patch("src.channels.email_transport.smtplib.SMTP")
    def test_send_with_reply(self, mock_smtp):
        """Test email send with In-Reply-To header."""
        config = EmailConfig(
            smtp_host="smtp.test.com",
            smtp_port=587,
            smtp_username="user@test.com",
            smtp_password="pass",
            smtp_use_tls=True,
        )
        result = send_email(
            config,
            to="recipient@test.com",
            subject="Re: Original",
            body="Reply body",
            in_reply_to="<original@test.com>",
        )
        assert result is True

    @patch("src.channels.email_transport.smtplib.SMTP")
    def test_send_multiple_recipients(self, mock_smtp):
        """Test email send to multiple recipients."""
        config = EmailConfig(
            smtp_host="smtp.test.com",
            smtp_port=587,
            smtp_username="user@test.com",
            smtp_password="pass",
            smtp_use_tls=True,
        )
        result = send_email(
            config,
            to=["alice@test.com", "bob@test.com"],
            subject="Broadcast",
            body="Hello everyone",
        )
        assert result is True


# ---------------------------------------------------------------------------
# Tests: IMAPClientManager mail operations
# ---------------------------------------------------------------------------

class TestIMAPClientMailOps:
    """Test IMAPClientManager move/copy/delete/folder operations."""

    @patch("src.channels.email_transport.IMAPClient")
    def test_select_folder(self, mock_imap_class):
        """Test selecting a different folder."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        manager.select_folder("Archive", readonly=True)
        mock_imap_class.return_value.select_folder.assert_called_with("Archive", readonly=True)

    @patch("src.channels.email_transport.IMAPClient")
    def test_move_message(self, mock_imap_class):
        """Test moving a message."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        result = manager.move_message(42, "Archive")
        assert result is True
        mock_imap_class.return_value.move.assert_called_once_with(42, "Archive")

    @patch("src.channels.email_transport.IMAPClient")
    def test_copy_message(self, mock_imap_class):
        """Test copying a message."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        result = manager.copy_message(42, "Sent")
        assert result is True
        mock_imap_class.return_value.copy.assert_called_once_with(42, "Sent")

    @patch("src.channels.email_transport.IMAPClient")
    def test_delete_message_trash(self, mock_imap_class):
        """Test deleting a message to Trash."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        # Mock list_folders to return Trash
        mock_imap_class.return_value.list_folders.return_value = [
            (b"\\HasNoChildren", b"/", b"INBOX"),
            (b"\\HasNoChildren", b"/", b"Trash"),
        ]
        result = manager.delete_message(42, use_trash=True)
        assert result is True
        mock_imap_class.return_value.move.assert_called_once_with(42, "Trash")

    @patch("src.channels.email_transport.IMAPClient")
    def test_get_folders(self, mock_imap_class):
        """Test listing folders."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        mock_imap_class.return_value.list_folders.return_value = [
            (b"\\HasNoChildren", b"/", b"INBOX"),
            (b"\\HasNoChildren", b"/", b"Sent"),
            (b"\\HasNoChildren", b"/", b"Trash"),
        ]
        folders = manager.get_folders()
        assert "INBOX" in folders
        assert "Sent" in folders
        assert "Trash" in folders

    @patch("src.channels.email_transport.IMAPClient")
    def test_move_message_not_connected(self, mock_imap_class):
        """Test move fails gracefully when not connected."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com")
        manager = IMAPClientManager(config)
        result = manager.move_message(42, "Archive")
        assert result is False

    @patch("src.channels.email_transport.IMAPClient")
    def test_delete_message_permanent(self, mock_imap_class):
        """Test permanent delete when no trash folder exists."""
        config = EmailConfig(imap_host="imap.test.com", imap_username="user@test.com", imap_password="pass")
        manager = IMAPClientManager(config)
        manager.connect()
        # Mock list_folders to return only INBOX (no trash)
        mock_imap_class.return_value.list_folders.return_value = [
            (b"\\HasNoChildren", b"/", b"INBOX"),
        ]
        # Make move fail to simulate non-existent folder
        mock_imap_class.return_value.move.side_effect = Exception("Folder not found")
        result = manager.delete_message(42, use_trash=True)
        assert result is True
        # Should have set \Deleted flag and called expunge
        mock_imap_class.return_value.set_flags.assert_called()
        mock_imap_class.return_value.expunge.assert_called_once()
