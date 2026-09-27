"""
Microsoft Graph API integration for CoraCortex.

Provides unified OAuth2 authentication and service clients for:
- Outlook Mail (alternative email channel + ingestion)
- Outlook Calendar (bidirectional sync)
- Microsoft To-Do (bidirectional sync)
- OneDrive / SharePoint (ingestion source)

Imports are lazy (PEP 562) so ``python -m src.microsoft.oauth`` can execute
the module itself instead of hitting runpy's "found in sys.modules"
RuntimeWarning after the package eagerly imports it.
"""

from typing import Any

__all__ = ["MicrosoftOAuthManager", "MicrosoftGraphClient"]


def __getattr__(name: str) -> Any:
    if name == "MicrosoftOAuthManager":
        from src.microsoft.oauth import MicrosoftOAuthManager
        return MicrosoftOAuthManager
    if name == "MicrosoftGraphClient":
        from src.microsoft.client import MicrosoftGraphClient
        return MicrosoftGraphClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
