"""
Google Workspace integration for CoraCortex.

Provides unified OAuth2 authentication and service clients for:
- Gmail (alternative email channel + ingestion)
- Google Calendar (bidirectional sync)
- Google Tasks (bidirectional sync)
- Google Drive / Docs (ingestion source)
"""

from src.google.oauth import GoogleOAuthManager
from src.google.client import GoogleServiceClient

__all__ = ["GoogleOAuthManager", "GoogleServiceClient"]
