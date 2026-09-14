"""
Google OAuth2 manager with local redirect server.

Handles the full OAuth2 flow for desktop applications:
1. Opens browser for user consent
2. Runs a temporary localhost HTTP server to catch the redirect
3. Exchanges the authorization code for tokens
4. Stores tokens locally and refreshes them automatically
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse, parse_qs

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

logger = logging.getLogger(__name__)

# Google API scopes — each service maps to one or more scopes
GOOGLE_SCOPES = {
    "gmail": [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
        "https://www.googleapis.com/auth/gmail.modify",
    ],
    "calendar": [
        "https://www.googleapis.com/auth/calendar",
    ],
    "tasks": [
        "https://www.googleapis.com/auth/tasks",
    ],
    "drive": [
        "https://www.googleapis.com/auth/drive.readonly",
    ],
    "photos": [
        "https://www.googleapis.com/auth/photoslibrary.readonly",
    ],
}


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler that captures the OAuth redirect callback."""

    auth_code: str | None = None
    auth_state: str | None = None
    error: str | None = None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if "error" in params:
            _OAuthCallbackHandler.error = params["error"][0]
            self._respond("Authorization failed. You can close this tab.")
            return

        code = params.get("code", [None])[0]
        state = params.get("state", [None])[0]

        if code:
            _OAuthCallbackHandler.auth_code = code
            _OAuthCallbackHandler.auth_state = state
            self._respond("Authorization successful! You can close this tab.")
        else:
            self._respond("No authorization code received.", status=400)

    def _respond(self, message: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        html = f"<html><body><h2>{message}</h2></body></html>"
        self.wfile.write(html.encode())

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default HTTP server logging."""
        pass


class GoogleOAuthManager:
    """Manage Google OAuth2 authentication for desktop applications.

    Parameters
    ----------
    credentials_path:
        Path to the OAuth2 client credentials JSON file (downloaded from
        Google Cloud Console).  Contains ``client_id``, ``client_secret``,
        and ``redirect_uris``.
    token_path:
        Path where the obtained tokens will be stored locally.
    scopes:
        List of service names to request scopes for.  Valid names:
        ``"gmail"``, ``"calendar"``, ``"tasks"``, ``"drive"``, ``"photos"``.
    """

    def __init__(
        self,
        credentials_path: str | Path,
        token_path: str | Path,
        scopes: list[str] | None = None,
    ) -> None:
        self.credentials_path = Path(credentials_path)
        self.token_path = Path(token_path)
        self.scopes = scopes or ["gmail", "calendar", "tasks", "drive"]

        self._creds: Credentials | None = None
        self._lock = threading.Lock()

    # -- scope resolution ---------------------------------------------------

    def _resolve_scopes(self) -> list[str]:
        """Flatten service names into Google API scope URLs."""
        scope_urls: list[str] = []
        for service_name in self.scopes:
            service_scopes = GOOGLE_SCOPES.get(service_name, [])
            scope_urls.extend(service_scopes)
        return list(set(scope_urls))  # deduplicate

    # -- token persistence --------------------------------------------------

    def _load_token(self) -> bool:
        """Load saved tokens from disk. Returns True if valid tokens exist."""
        if not self.token_path.exists():
            return False

        try:
            data = json.loads(self.token_path.read_text())
            self._creds = Credentials(
                token=data.get("token"),
                refresh_token=data.get("refresh_token"),
                token_uri=data.get("token_uri", "https://oauth2.googleapis.com/token"),
                client_id=data.get("client_id"),
                client_secret=data.get("client_secret"),
                scopes=data.get("scopes"),
            )

            # Refresh if expired
            if self._creds.expired and self._creds.refresh_token:
                self._creds.refresh(Request())
                self._save_token()
                logger.info("Google OAuth token refreshed successfully.")

            return self._creds and self._creds.valid

        except Exception as exc:
            logger.warning("Failed to load Google OAuth token: %s", exc)
            return False

    def _save_token(self) -> None:
        """Persist current credentials to disk."""
        if self._creds is None:
            return

        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "token": self._creds.token,
            "refresh_token": self._creds.refresh_token,
            "token_uri": self._creds.token_uri,
            "client_id": self._creds.client_id,
            "client_secret": self._creds.client_secret,
            "scopes": list(self._creds.scopes or []),
        }
        self.token_path.write_text(json.dumps(data, indent=2))
        logger.info("Google OAuth token saved to %s", self.token_path)

    # -- public API ---------------------------------------------------------

    def get_credentials(self) -> Credentials | None:
        """Return valid OAuth2 credentials, refreshing if needed.

        Returns None if no valid credentials are available (user needs
        to run ``authenticate()`` first).
        """
        with self._lock:
            if self._creds and self._creds.valid:
                return self._creds

            if self._load_token() and self._creds and self._creds.valid:
                return self._creds

            return None

    def is_authenticated(self) -> bool:
        """Return True if valid credentials are available."""
        return self.get_credentials() is not None

    def authenticate(self, port: int = 8090) -> bool:
        """Run the full OAuth2 consent flow.

        Opens the user's browser for consent, runs a temporary local
        HTTP server to catch the redirect, and exchanges the code for
        tokens.

        Parameters
        ----------
        port:
            Local port for the redirect server.  Must match one of the
            ``redirect_uris`` in the client credentials file.

        Returns
        -------
        True if authentication succeeded, False otherwise.
        """
        if not self.credentials_path.exists():
            logger.error(
                "Google credentials file not found: %s. "
                "Download it from Google Cloud Console.",
                self.credentials_path,
            )
            return False

        scopes = self._resolve_scopes()
        if not scopes:
            logger.error("No Google scopes configured.")
            return False

        try:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.credentials_path), scopes=scopes
            )
        except Exception as exc:
            logger.error("Failed to load client secrets: %s", exc)
            return False

        try:
            # Use run_local_server for the full browser-based flow
            self._creds = flow.run_local_server(
                port=port,
                prompt="consent",
                access_type="offline",
            )
            self._save_token()
            logger.info("Google OAuth authentication successful.")
            return True

        except Exception as exc:
            logger.error("Google OAuth authentication failed: %s", exc)
            return False

    def revoke(self) -> bool:
        """Revoke the current tokens and clear local storage.

        Returns True if revocation succeeded.
        """
        with self._lock:
            if self._creds and self._creds.token:
                try:
                    import requests as _requests
                    _requests.post(
                        "https://oauth2.googleapis.com/revoke",
                        params={"token": self._creds.token},
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                    )
                except Exception as exc:
                    logger.warning("Token revocation request failed: %s", exc)

            self._creds = None
            if self.token_path.exists():
                self.token_path.unlink()
            logger.info("Google OAuth tokens revoked and cleared.")
            return True

    def get_auth_status(self) -> dict[str, Any]:
        """Return a summary of the current authentication state."""
        creds = self.get_credentials()
        if creds is None:
            return {"authenticated": False, "scopes": []}

        return {
            "authenticated": True,
            "scopes": list(creds.scopes or []),
            "token_expiry": creds.expiry.isoformat() if creds.expiry else None,
        }
