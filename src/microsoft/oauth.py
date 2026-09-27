"""
Microsoft OAuth2 manager using MSAL (Microsoft Authentication Library).

Handles the full OAuth2 flow for desktop applications connecting to
Microsoft Graph API.  Supports:

- **Authorization Code flow with PKCE** (primary — opens browser)
- **Device Code flow** (fallback — for headless/CLI environments)

Works with personal Microsoft accounts (outlook.com, hotmail.com, live.com)
via the ``consumers`` tenant endpoint.  No business/school tenant required.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import msal

logger = logging.getLogger(__name__)

# Microsoft Graph API base URL
GRAPH_BASE_URL = "https://graph.microsoft.com/v1.0"

# Microsoft identity platform endpoints
AUTHORITY_CONSUMERS = "https://login.microsoftonline.com/consumers"
AUTHORITY_ORGANIZATIONS = "https://login.microsoftonline.com/organizations"

# Service → scope mapping
MS_SCOPES: dict[str, list[str]] = {
    "mail": ["Mail.ReadWrite", "Mail.Send"],
    "calendar": ["Calendars.ReadWrite"],
    "tasks": ["Tasks.ReadWrite"],
    "files": ["Files.ReadWrite", "Files.ReadWrite.All"],
    "contacts": ["Contacts.ReadWrite"],
}

# MSAL reserves these OIDC scopes: passing one raises
# "You cannot use any scope value that is reserved", and MSAL appends them
# itself when it talks to the identity platform (which is what issues the
# refresh token).  Never add them to MS_SCOPES or microsoft_graph.scopes.
RESERVED_SCOPES = frozenset({"openid", "profile", "offline_access"})


class MicrosoftOAuthManager:
    """Manage Microsoft OAuth2 authentication for desktop applications.

    Parameters
    ----------
    client_id:
        Azure AD application (client) ID from the Microsoft Entra portal.
    token_path:
        Path where the obtained tokens will be stored locally.
    scopes:
        List of service names to request scopes for.  Valid names:
        ``"mail"``, ``"calendar"``, ``"tasks"``, ``"files"``, ``"contacts"``.
    authority:
        Microsoft identity authority URL.  Defaults to ``consumers``
        (personal accounts).
    """

    def __init__(
        self,
        client_id: str,
        token_path: str | Path,
        scopes: list[str] | None = None,
        authority: str = AUTHORITY_CONSUMERS,
    ) -> None:
        self.client_id = client_id
        self.token_path = Path(token_path)
        self.service_scopes = scopes or ["mail", "calendar", "tasks", "files"]
        self.authority = authority

        # Config must name *services* ("mail"), not raw Graph scopes
        # ("Mail.ReadWrite") and never the reserved OIDC scopes — warn once
        # here instead of silently requesting nothing.
        unknown = [
            name for name in self.service_scopes
            if name not in MS_SCOPES and name not in RESERVED_SCOPES
        ]
        if unknown:
            logger.warning(
                "Unknown microsoft_graph scope name(s) %s are ignored. "
                "Valid service names: %s. Reserved OIDC scopes (%s) are "
                "appended by MSAL and must not be listed.",
                unknown,
                ", ".join(sorted(MS_SCOPES)),
                ", ".join(sorted(RESERVED_SCOPES)),
            )

        self._lock = threading.Lock()
        self._msal_app: msal.PublicClientApplication | None = None
        self._msal_accounts: list[dict] | None = None

    # -- scope resolution ---------------------------------------------------

    def _resolve_scopes(self) -> list[str]:
        """Flatten service names into Microsoft Graph scope strings.

        Reserved OIDC scopes (``openid``, ``profile``, ``offline_access``)
        are always stripped — MSAL rejects them as *input* but adds them
        back itself, so refresh tokens still work.
        """
        scope_set: set[str] = set()
        for service_name in self.service_scopes:
            service_scopes = MS_SCOPES.get(service_name, [])
            scope_set.update(service_scopes)
        scope_set -= RESERVED_SCOPES
        return sorted(scope_set)

    # -- MSAL app -----------------------------------------------------------

    def _get_msal_app(self) -> msal.PublicClientApplication:
        """Get or create the MSAL public client application."""
        if self._msal_app is None:
            self._msal_app = msal.PublicClientApplication(
                client_id=self.client_id,
                authority=self.authority,
                token_cache=self._load_msal_cache(),
            )
        return self._msal_app

    def _load_msal_cache(self) -> msal.SerializableTokenCache:
        """Load MSAL token cache from disk."""
        cache = msal.SerializableTokenCache()
        if self.token_path.exists():
            try:
                cache_data = self.token_path.read_text()
                if cache_data.strip():
                    cache.deserialize(cache_data)
            except Exception as exc:
                logger.warning("Failed to load MSAL token cache: %s", exc)
        return cache

    def _save_msal_cache(self, cache: msal.SerializableTokenCache) -> None:
        """Persist MSAL token cache to disk."""
        if cache.has_state_changed:
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(cache.serialize())
            logger.info("MSAL token cache saved to %s", self.token_path)

    def _get_accounts(self) -> list[dict]:
        """Get cached accounts from MSAL."""
        if self._msal_accounts is None:
            app = self._get_msal_app()
            self._msal_accounts = app.get_accounts()
        return self._msal_accounts or []

    # -- token acquisition --------------------------------------------------

    def authenticate(self, port: int = 8090) -> bool:
        """Run the full OAuth2 consent flow.

        Opens the user's browser for consent using the Authorization Code
        flow with PKCE.

        Parameters
        ----------
        port:
            Local port for the redirect server.  Must match one of the
            configured redirect URIs in the Azure portal.

        Returns
        -------
        True if authentication succeeded, False otherwise.
        """
        app = self._get_msal_app()
        scopes = self._resolve_scopes()

        # Try to get token silently first
        accounts = self._get_accounts()
        if accounts:
            result = app.acquire_token_silent(scopes, account=accounts[0])
            if result and "access_token" in result:
                logger.info("MSAL silent token acquisition succeeded.")
                return True

        # Interactive browser-based flow: authorization code + PKCE.
        # MSAL Python runs its own loopback redirect server on `port` and
        # opens the browser itself via acquire_token_interactive().
        # (There is no initiate_auth_flow()/acquire_token_by_auth_flow() in
        # MSAL for Python — those are MSAL.NET names.)
        try:
            result = app.acquire_token_interactive(
                scopes=scopes,
                port=port,
            )
        except Exception as exc:
            logger.error("MSAL interactive authentication failed: %s", exc)
            return False

        if "access_token" in result:
            self._save_msal_cache(app.token_cache)
            self._msal_accounts = None  # reset cached accounts
            logger.info("MSAL interactive authentication succeeded.")
            return True

        error = result.get("error", "unknown")
        desc = result.get("error_description", "")
        logger.error("MSAL auth failed: %s — %s", error, desc)
        return False

    def authenticate_device_code(self) -> bool:
        """Run the device code flow for headless/CLI environments.

        Displays a code the user must enter at
        https://microsoft.com/devicelogin in any browser.

        Returns
        -------
        True if authentication succeeded, False otherwise.
        """
        app = self._get_msal_app()
        scopes = self._resolve_scopes()

        # Try silent first
        accounts = self._get_accounts()
        if accounts:
            result = app.acquire_token_silent(scopes, account=accounts[0])
            if result and "access_token" in result:
                return True

        # Device code flow
        flow = app.initiate_device_flow(scopes=scopes)
        if "user_code" not in flow:
            logger.error("Device flow initiation failed: %s", flow)
            return False

        print(f"\n{'='*60}")
        print(f"To authenticate, go to: {flow['verification_uri']}")
        print(f"Enter code: {flow['user_code']}")
        print(f"{'='*60}\n")

        result = app.acquire_token_by_device_flow(flow)
        if "access_token" in result:
            self._save_msal_cache(app.token_cache)
            self._msal_accounts = None
            logger.info("MSAL device code authentication succeeded.")
            return True
        else:
            error = result.get("error", "unknown")
            desc = result.get("error_description", "")
            logger.error("MSAL device flow failed: %s — %s", error, desc)
            return False

    # -- token management ---------------------------------------------------

    def get_access_token(self) -> str | None:
        """Return a valid access token, refreshing if needed.

        Returns None if no valid credentials are available.
        """
        with self._lock:
            app = self._get_msal_app()
            scopes = self._resolve_scopes()

            accounts = self._get_accounts()
            if not accounts:
                return None

            result = app.acquire_token_silent(scopes, account=accounts[0])
            if result and "access_token" in result:
                self._save_msal_cache(app.token_cache)
                return result["access_token"]

            # Try acquire token refresh
            if result and "refresh_token" in result:
                result = app.acquire_token_by_refresh_token(
                    result["refresh_token"], scopes=scopes
                )
                if result and "access_token" in result:
                    self._save_msal_cache(app.token_cache)
                    return result["access_token"]

            return None

    def is_authenticated(self) -> bool:
        """Return True if valid credentials are available."""
        return self.get_access_token() is not None

    def get_auth_status(self) -> dict[str, Any]:
        """Return a summary of the current authentication state."""
        token = self.get_access_token()
        accounts = self._get_accounts()

        if not token or not accounts:
            return {"authenticated": False, "accounts": []}

        return {
            "authenticated": True,
            "accounts": [
                {
                    "username": a.get("username", ""),
                    "name": a.get("name", ""),
                }
                for a in accounts
            ],
        }

    def sign_out(self) -> bool:
        """Sign out the current user and clear local tokens."""
        with self._lock:
            app = self._get_msal_app()
            accounts = self._get_accounts()
            if accounts:
                app.remove_accounts(accounts)
                self._save_msal_cache(app.token_cache)
            self._msal_accounts = None
            if self.token_path.exists():
                self.token_path.unlink()
            logger.info("Microsoft account signed out.")
            return True


# ---------------------------------------------------------------------------
# CLI — python -m src.microsoft.oauth --authenticate | --device-code
#                                 | --status | --revoke
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for Microsoft Graph OAuth management."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m src.microsoft.oauth",
        description="Microsoft Graph OAuth utilities for CoraCortex",
    )
    parser.add_argument(
        "--config",
        default="./config/app.yaml",
        help="App config file for client id, token path, authority and scopes "
             "(default: ./config/app.yaml)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8090,
        help="Local port for the OAuth redirect (default: 8090)",
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--authenticate", action="store_true",
        help="Run the browser consent flow and store tokens",
    )
    actions.add_argument(
        "--device-code", action="store_true",
        help="Run the device code flow (no local browser / headless hosts)",
    )
    actions.add_argument(
        "--status", action="store_true",
        help="Print the current authentication state as JSON",
    )
    actions.add_argument(
        "--revoke", action="store_true",
        help="Sign out and delete the local token file",
    )
    args = parser.parse_args(argv)

    # Route logger output (the manager reports via logging) to the console.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Resolve client id / token path / authority / scopes from the app config
    # so the CLI requests exactly what microsoft_graph declares.
    client_id = ""
    token_path = "data/microsoft_tokens.json"
    authority = "consumers"
    scopes: list[str] | None = None
    try:
        from src.config import AppConfig

        ms = AppConfig.from_file(args.config).microsoft_graph
        client_id = ms.client_id
        token_path = ms.token_path
        authority = ms.authority
        scopes = list(ms.scopes)
    except Exception as exc:
        print(f"Note: could not load {args.config} ({exc}); using default paths.")

    if not client_id:
        print(
            "✗ microsoft_graph.client_id is not set in config/app.yaml\n"
            "  Paste the Application (client) ID from the Entra portal\n"
            "  (App registrations → your app → Overview) into the\n"
            "  microsoft_graph section.\n"
            "  See docs/MICROSOFT-AUTH.md for the full walkthrough."
        )
        return 1

    # config stores just the tenant alias ("consumers" / "organizations" /
    # a tenant GUID); MSAL needs the full authority URL.
    authority_url = (
        authority if authority.startswith("http")
        else f"https://login.microsoftonline.com/{authority}"
    )

    manager = MicrosoftOAuthManager(
        client_id=client_id,
        token_path=token_path,
        scopes=scopes,
        authority=authority_url,
    )

    if args.status:
        status = manager.get_auth_status()
        print(json.dumps(status, indent=2))
        return 0 if status.get("authenticated") else 1

    if args.revoke:
        ok = manager.sign_out()
        print(
            "Signed out — local token file removed." if ok else "Sign-out failed."
        )
        return 0 if ok else 1

    # --authenticate / --device-code
    resolved = manager._resolve_scopes()
    print(f"Authority: {authority_url}")
    print(f"Requested scopes ({len(resolved)}):")
    for scope in resolved:
        print(f"  - {scope}")
    print(
        "  (MSAL appends openid, profile and offline_access itself — "
        "they are reserved and must not be requested.)"
    )

    if args.device_code:
        print("\nStarting device code flow…")
        ok = manager.authenticate_device_code()
    else:
        print(
            f"\nStarting Microsoft OAuth flow on port {args.port} — "
            "your browser will open."
        )
        print("Waiting for consent… (press Ctrl+C to abort)")
        ok = manager.authenticate(port=args.port)

    if ok:
        print(f"✓ Authenticated — token stored at {manager.token_path}")
        return 0
    print("✗ Authentication failed — see errors above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
