"""
Email plugin for ingestion as a datasource.

This plugin ingests email messages (.eml files) into the RAG corpus.
It follows the established OneNote plugin pattern:

1. discover_documents() - yields .eml files from configured mailbox cache
2. load_document() - parses MIME, extracts headers/body, returns PluginDocument

Email serves dual purposes:
- Ingestion path (this plugin): emails as documents → RAG corpus
- Communication path (future: channels/email.py): emails as chat messages

Shared utilities: email_utils.py (MIME parsing, header extraction)
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Generator

from src.ingestion.email_utils import (
    ParsedEmail,
    format_recipients,
    get_thread_id_from_message_id,
    parse_email,
)
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)


class EmailPlugin(DocumentPlugin):
    """Plugin for ingesting email messages as documents.
    
    Expected directory structure:
        <cache_path>/
            <mailbox>/
                <folder>/
                    <message-id>.eml
    
    The plugin discovers .eml files recursively and parses them
    using the shared email_utils module.
    """
    
    name = "email"
    version = "1.0.0"
    description = "Email datasource ingestion plugin"
    
    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        """Initialize email plugin.
        
        Parameters
        ----------
        config:
            Plugin configuration dict with keys:
            - cache_path: Path to directory containing cached .eml files
            - mailbox: Mailbox name (default: "INBOX")
            - source_type: Source type label (default: "email")
        tool_policy:
            Optional tool/capability restrictions from ingestion_plugins.json.
        """
        super().__init__(config, tool_policy=tool_policy)
        
        # Required config
        cache_path = config.get("cache_path")
        if not cache_path:
            raise ValueError("email plugin requires 'cache_path' config")
        
        self.cache_path = Path(cache_path)
        self.mailbox = config.get("mailbox", "INBOX")
        self.source_type = config.get("source_type", "email")
        
        # Validate cache path
        if not self.cache_path.exists():
            logger.warning(
                "Email cache path does not exist: %s. "
                "Create it or configure a valid path.",
                self.cache_path,
            )
    
    def validate_config(self) -> bool:
        """Validate plugin configuration."""
        if not self.cache_path.exists():
            logger.error("Email cache path not found: %s", self.cache_path)
            return False
        return True
    
    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover all .eml files in the cache directory.
        
        Yields
        ------
        Path
            Path to each .eml file found.
        """
        if not self.cache_path.exists():
            logger.warning("Email cache path does not exist: %s", self.cache_path)
            return
        
        # Recursively find all .eml files
        for eml_file in self.cache_path.rglob("*.eml"):
            if eml_file.is_file():
                yield eml_file
        
        # Also support .msg files (Outlook format) if needed in future
        # for msg_file in self.cache_path.rglob("*.msg"):
        #     if msg_file.is_file():
        #         yield msg_file
    
    def load_document(self, file_path: Path) -> PluginDocument:
        """Load and parse a single email message.
        
        Parameters
        ----------
        file_path:
            Path to the .eml file.
        
        Returns
        -------
        PluginDocument
            Standardized document with email content and metadata.
        """
        # Parse the email
        try:
            msg = parse_email(file_path)
        except (ValueError, Exception) as e:
            logger.error("Failed to parse email %s: %s", file_path, e)
            # Return minimal document for failed parsing
            return PluginDocument(
                file_path=file_path,
                content=f"[Failed to parse email: {file_path.name}]",
                source_type=self.source_type,
                plugin_metadata={"error": str(e)},
                file_name=file_path.name,
                file_size_bytes=file_path.stat().st_size if file_path.exists() else 0,
            )
        
        # Format content as Markdown
        content = self._format_email_content(msg)
        
        # Extract metadata
        metadata = self._extract_metadata(msg, file_path)
        
        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata=metadata,
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            detected_language="en",  # TODO: detect from body
        )
    
    def _format_email_content(self, msg: ParsedEmail) -> str:
        """Format email as structured Markdown content."""
        sections = []
        
        # Subject as main heading
        subject = msg.subject or "(no subject)"
        sections.append(f"# {subject}")
        
        # Headers
        sections.append("## Headers")
        
        if msg.sender:
            sections.append(f"**From:** {msg.sender}")
        
        if msg.recipients_to:
            sections.append(f"**To:** {format_recipients(msg.recipients_to)}")
        
        if msg.recipients_cc:
            sections.append(f"**Cc:** {format_recipients(msg.recipients_cc)}")
        
        if msg.date:
            sections.append(f"**Date:** {msg.date}")
        
        if msg.message_id:
            sections.append(f"**Message-ID:** {msg.message_id}")
        
        if msg.in_reply_to:
            sections.append(f"**In-Reply-To:** {msg.in_reply_to}")
        
        if msg.has_attachments:
            sections.append(f"**Attachments:** {msg.attachment_count}")
        
        sections.append("")  # blank line
        
        # Body
        sections.append("## Body")
        
        body = self._get_body_content(msg)
        if body:
            sections.append(body)
        else:
            sections.append("(no content)")
        
        return "\n".join(sections)
    
    def _get_body_content(self, msg: ParsedEmail) -> str:
        """Get the best available body content.
        
        Prefer plain text, but fall back to HTML if available.
        """
        if msg.body_plain:
            return msg.body_plain
        
        if msg.body_html:
            # Convert HTML to Markdown using existing converter
            try:
                from src.ingestion.html_to_md import html_to_markdown
                return html_to_markdown(msg.body_html)
            except Exception:
                # If HTML conversion fails, return raw HTML
                return msg.body_html
        
        return ""
    
    def _extract_metadata(self, msg: ParsedEmail, file_path: Path) -> dict:
        """Extract email-specific metadata."""
        metadata = {
            "source_type": self.source_type,
            "mailbox": self.mailbox,
            "subject": msg.subject,
            "sender": msg.sender,
            "recipients_to": msg.recipients_to,
            "recipients_cc": msg.recipients_cc,
            "date": msg.date,
            "message_id": msg.message_id,
            "in_reply_to": msg.in_reply_to,
            "references": msg.references,
            "thread_id": msg.thread_id,
            "has_attachments": msg.has_attachments,
            "attachment_count": msg.attachment_count,
            "content_type": msg.content_type,
        }
        
        # Add relative path from cache root
        try:
            metadata["relative_path"] = str(file_path.relative_to(self.cache_path))
        except ValueError:
            metadata["relative_path"] = file_path.name
        
        return metadata
