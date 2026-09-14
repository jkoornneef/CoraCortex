"""
Microsoft Graph API integration for CoraCortex.

Provides unified OAuth2 authentication and service clients for:
- Outlook Mail (alternative email channel + ingestion)
- Outlook Calendar (bidirectional sync)
- Microsoft To-Do (bidirectional sync)
- OneDrive / SharePoint (ingestion source)
"""

from src.microsoft.oauth import MicrosoftOAuthManager
from src.microsoft.client import MicrosoftGraphClient

__all__ = ["MicrosoftOAuthManager", "MicrosoftGraphClient"]
