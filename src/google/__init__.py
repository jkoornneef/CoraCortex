"""
Google Workspace integration for CoraCortex.

Provides unified OAuth2 authentication and service clients for:
- Gmail (alternative email channel + ingestion)
- Google Calendar (bidirectional sync)
- Google Tasks (bidirectional sync)
- Google Drive / Docs (ingestion source)

Imports are lazy (PEP 562) so ``python -m src.google.oauth`` can execute
the module itself instead of hitting runpy's "found in sys.modules"
RuntimeWarning after the package eagerly imports it.
"""

from typing import Any

__all__ = ["GoogleOAuthManager", "GoogleServiceClient"]


def __getattr__(name: str) -> Any:
    if name == "GoogleOAuthManager":
        from src.google.oauth import GoogleOAuthManager
        return GoogleOAuthManager
    if name == "GoogleServiceClient":
        from src.google.client import GoogleServiceClient
        return GoogleServiceClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
