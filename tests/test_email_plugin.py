"""
Tests for email plugin (plugins/email/plugin.py).

Tests email ingestion plugin following the OneNote plugin pattern.
"""

from __future__ import annotations

import email
from email import policy
from email.message import EmailMessage
from pathlib import Path

import pytest

from src.plugins.email.plugin import EmailPlugin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_email(
    subject: str = "Test Subject",
    sender: str = "sender@example.com",
    to: str = "recipient@example.com",
    body: str = "Hello, world!",
    in_reply_to: str = "",
) -> bytes:
    """Create a simple test email as bytes."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    msg.set_content(body)
    
    return msg.as_bytes()


def _create_email_cache(
    tmp_path: Path,
    emails: list[dict],
    subfolder: str = "",
) -> Path:
    """Create a test email cache directory with .eml files."""
    cache_path = tmp_path / "email_cache"
    if subfolder:
        cache_path = cache_path / subfolder
    cache_path.mkdir(parents=True, exist_ok=True)
    
    for i, email_data in enumerate(emails):
        eml_bytes = _make_test_email(**email_data)
        eml_path = cache_path / f"email_{i}.eml"
        eml_path.write_bytes(eml_bytes)
    
    return tmp_path / "email_cache"


# ---------------------------------------------------------------------------
# Tests: Plugin initialization
# ---------------------------------------------------------------------------

class TestEmailPluginInit:
    """Test EmailPlugin initialization."""
    
    def test_init_with_valid_config(self, tmp_path):
        """Test initializing with valid config."""
        cache_path = _create_email_cache(tmp_path, [])
        
        config = {
            "cache_path": str(cache_path),
            "mailbox": "INBOX",
            "source_type": "email",
        }
        
        plugin = EmailPlugin(config)
        
        assert plugin.name == "email"
        assert plugin.cache_path == cache_path
        assert plugin.mailbox == "INBOX"
    
    def test_init_missing_cache_path(self):
        """Test initializing without cache_path raises error."""
        config = {}  # Missing cache_path
        
        with pytest.raises(ValueError, match="requires 'cache_path'"):
            EmailPlugin(config)
    
    def test_validate_config_valid(self, tmp_path):
        """Test validate_config with valid path."""
        cache_path = _create_email_cache(tmp_path, [])
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        assert plugin.validate_config() is True
    
    def test_validate_config_invalid_path(self):
        """Test validate_config with invalid path."""
        config = {"cache_path": "/nonexistent/path"}
        plugin = EmailPlugin(config)
        
        assert plugin.validate_config() is False


# ---------------------------------------------------------------------------
# Tests: Document discovery
# ---------------------------------------------------------------------------

class TestEmailPluginDiscovery:
    """Test document discovery."""
    
    def test_discover_empty_cache(self, tmp_path):
        """Test discovery with empty cache."""
        cache_path = _create_email_cache(tmp_path, [])
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        docs = list(plugin.discover_documents())
        assert docs == []
    
    def test_discover_single_email(self, tmp_path):
        """Test discovery with single email."""
        emails = [{"subject": "Test 1", "body": "Body 1"}]
        cache_path = _create_email_cache(tmp_path, emails)
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        docs = list(plugin.discover_documents())
        assert len(docs) == 1
        assert docs[0].suffix == ".eml"
    
    def test_discover_multiple_emails(self, tmp_path):
        """Test discovery with multiple emails."""
        emails = [
            {"subject": "Email 1", "body": "Body 1"},
            {"subject": "Email 2", "body": "Body 2"},
            {"subject": "Email 3", "body": "Body 3"},
        ]
        cache_path = _create_email_cache(tmp_path, emails)
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        docs = list(plugin.discover_documents())
        assert len(docs) == 3
    
    def test_discover_in_subfolder(self, tmp_path):
        """Test discovery in subfolder."""
        emails = [{"subject": "Subfolder Email", "body": "Body"}]
        cache_path = _create_email_cache(tmp_path, emails, subfolder="INBOX/Archive")
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        docs = list(plugin.discover_documents())
        assert len(docs) == 1
    
    def test_discover_nonexistent_cache(self, tmp_path):
        """Test discovery with nonexistent cache path."""
        config = {"cache_path": str(tmp_path / "nonexistent")}
        plugin = EmailPlugin(config)
        
        docs = list(plugin.discover_documents())
        assert docs == []


# ---------------------------------------------------------------------------
# Tests: Document loading
# ---------------------------------------------------------------------------

class TestEmailPluginLoading:
    """Test document loading."""
    
    def test_load_simple_email(self, tmp_path):
        """Test loading a simple email."""
        emails = [{"subject": "Load Test", "body": "Load body"}]
        cache_path = _create_email_cache(tmp_path, emails)
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        eml_path = list(plugin.discover_documents())[0]
        doc = plugin.load_document(eml_path)
        
        assert doc.source_type == "email"
        assert "# Load Test" in doc.content
        assert "Load body" in doc.content
        assert doc.file_name == "email_0.eml"
    
    def test_load_email_metadata(self, tmp_path):
        """Test loading email extracts metadata."""
        emails = [{
            "subject": "Metadata Test",
            "sender": "alice@example.com",
            "to": "bob@example.com",
            "body": "Body",
        }]
        cache_path = _create_email_cache(tmp_path, emails)
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        eml_path = list(plugin.discover_documents())[0]
        doc = plugin.load_document(eml_path)
        
        assert doc.plugin_metadata["subject"] == "Metadata Test"
        assert doc.plugin_metadata["sender"] == "alice@example.com"
        assert doc.plugin_metadata["recipients_to"] == ["bob@example.com"]
        assert "thread_id" in doc.plugin_metadata
    
    def test_load_email_with_reply(self, tmp_path):
        """Test loading reply email."""
        emails = [{
            "subject": "Re: Original",
            "body": "Reply body",
            "in_reply_to": "<original@example.com>",
        }]
        cache_path = _create_email_cache(tmp_path, emails)
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        eml_path = list(plugin.discover_documents())[0]
        doc = plugin.load_document(eml_path)
        
        assert doc.plugin_metadata["in_reply_to"] == "<original@example.com>"
        # Thread ID should be the root message or derived from in_reply_to
        assert doc.plugin_metadata["thread_id"] != ""
    
    def test_load_invalid_email(self, tmp_path):
        """Test loading invalid email file."""
        cache_path = tmp_path / "email_cache"
        cache_path.mkdir(parents=True, exist_ok=True)
        
        # Create invalid .eml file
        invalid_path = cache_path / "invalid.eml"
        invalid_path.write_bytes(b"not an email")
        
        config = {"cache_path": str(cache_path)}
        plugin = EmailPlugin(config)
        
        try:
            doc = plugin.load_document(invalid_path)
            # Python 3.13 may parse this as valid email with empty fields
            assert doc.source_type == "email"
        except ValueError:
            # Older Python versions raise ValueError for invalid input
            pass


# ---------------------------------------------------------------------------
# Tests: Integration with generic processor
# ---------------------------------------------------------------------------

class TestEmailPluginIntegration:
    """Test email plugin integration with generic processor."""
    
    def test_plugin_registered(self):
        """Test that email plugin is registered in BUILT_IN_PLUGINS."""
        from src.plugins.registry import PluginRegistry
        
        assert "email" in PluginRegistry.BUILT_IN_PLUGINS
    
    def test_plugin_config_loading(self, tmp_path):
        """Test loading email plugin from config."""
        cache_path = _create_email_cache(tmp_path, [])
        
        # Create ingestion_plugins.json config
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        
        import json
        plugins_json = {
            "email_test": {
                "plugin_type": "email",
                "enabled": True,
                "config": {
                    "cache_path": str(cache_path),
                    "mailbox": "INBOX",
                },
            }
        }
        
        plugins_path = config_dir / "ingestion_plugins.json"
        plugins_path.write_text(json.dumps(plugins_json))
        
        from src.plugins.registry import PluginRegistry
        
        registry = PluginRegistry(plugins_path)
        
        # Check that plugin was instantiated
        assert "email_test" in registry.plugins
        
        plugin = registry.plugins["email_test"]
        assert isinstance(plugin, EmailPlugin)
        assert plugin.mailbox == "INBOX"
