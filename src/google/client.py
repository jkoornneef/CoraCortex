"""
Google API client factory.

Builds authenticated ``googleapiclient`` service objects for each
Google Workspace service.  All services share the same OAuth2
credentials managed by :class:`GoogleOAuthManager`.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from google.auth.transport.requests import Request
from googleapiclient.discovery import build, Resource

from src.google.oauth import GoogleOAuthManager

logger = logging.getLogger(__name__)

# Map of service names to their discovery API names and versions
SERVICE_MAP: dict[str, tuple[str, str]] = {
    "gmail": ("gmail", "v1"),
    "calendar": ("calendar", "v3"),
    "tasks": ("tasks", "v1"),
    "drive": ("drive", "v3"),
    "photos": ("photoslibrary", "v1"),
}


class GoogleServiceClient:
    """Factory for authenticated Google API service objects.

    Parameters
    ----------
    oauth_manager:
        A configured :class:`GoogleOAuthManager` that provides valid
        OAuth2 credentials.
    """

    def __init__(self, oauth_manager: GoogleOAuthManager) -> None:
        self._oauth = oauth_manager
        self._services: dict[str, Resource] = {}

    def get_service(self, service_name: str) -> Resource:
        """Return an authenticated Google API service object.

        Parameters
        ----------
        service_name:
            One of: ``"gmail"``, ``"calendar"``, ``"tasks"``,
            ``"drive"``, ``"photos"``.

        Raises
        ------
        ValueError
            If the service name is not recognised.
        RuntimeError
            If no valid credentials are available.
        """
        if service_name in self._services:
            return self._services[service_name]

        if service_name not in SERVICE_MAP:
            raise ValueError(
                f"Unknown Google service: {service_name}. "
                f"Available: {list(SERVICE_MAP.keys())}"
            )

        creds = self._oauth.get_credentials()
        if creds is None:
            raise RuntimeError(
                "Not authenticated. Run Google OAuth flow first."
            )

        api_name, api_version = SERVICE_MAP[service_name]
        service = build(api_name, api_version, credentials=creds)
        self._services[service_name] = service
        logger.info("Created Google %s service (API %s/%s)", service_name, api_name, api_version)
        return service

    def invalidate(self, service_name: str | None = None) -> None:
        """Drop cached service objects so they are rebuilt on next access.

        Useful after token refresh or credential changes.
        """
        if service_name:
            self._services.pop(service_name, None)
        else:
            self._services.clear()

    def test_connection(self) -> dict[str, bool]:
        """Test connectivity to each configured Google service.

        Returns a dict mapping service names to True (OK) or False (error).
        """
        results: dict[str, bool] = {}
        for name in SERVICE_MAP:
            try:
                service = self.get_service(name)
                # Lightweight test — list calendars, list tasklists, etc.
                if name == "calendar":
                    service.calendarList().list(maxResults=1).execute()
                elif name == "tasks":
                    service.tasklists().list(maxResults=1).execute()
                elif name == "gmail":
                    service.users().getProfile(userId="me").execute()
                elif name == "drive":
                    service.files().list(pageSize=1).execute()
                results[name] = True
            except Exception as exc:
                logger.warning("Google %s connection test failed: %s", name, exc)
                results[name] = False
                self.invalidate(name)

        return results
