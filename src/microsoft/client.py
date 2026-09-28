"""
Microsoft Graph API HTTP client.

Provides a thin wrapper around ``requests`` that handles:
- Bearer token injection
- Automatic token refresh on 401
- Rate-limit backoff (429 / Retry-After)
- Pagination helpers
- JSON serialization

All Microsoft 365 services (Mail, Calendar, Tasks, OneDrive) are accessed
through this single client via ``https://graph.microsoft.com/v1.0``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from src.microsoft.oauth import MicrosoftOAuthManager, GRAPH_BASE_URL

logger = logging.getLogger(__name__)


class GraphApiError(Exception):
    """HTTP error returned by the Graph API.

    Raised instead of returning ``None`` when a request is made with
    ``strict=True``.  Carries the HTTP status code so callers can tell
    "already gone" (404/410) from a transient failure.
    """

    def __init__(self, status: int, message: str = "") -> None:
        super().__init__(message or f"Graph API HTTP {status}")
        self.status_code = status


class MicrosoftGraphClient:
    """HTTP client for Microsoft Graph API.

    Parameters
    ----------
    oauth_manager:
        A configured :class:`MicrosoftOAuthManager` that provides valid
        OAuth2 access tokens.
    base_url:
        Graph API base URL.  Defaults to ``v1.0``.
    """

    def __init__(
        self,
        oauth_manager: MicrosoftOAuthManager,
        base_url: str = GRAPH_BASE_URL,
    ) -> None:
        self._oauth = oauth_manager
        self._base_url = base_url.rstrip("/")
        self._session = requests.Session()

    # -- low-level request --------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        params: dict | None = None,
        headers: dict | None = None,
        timeout: int = 30,
        strict: bool = False,
    ) -> dict[str, Any] | None:
        """Make an authenticated request to the Graph API.

        Returns the parsed JSON response, or ``None`` on error.
        When ``strict`` is set, HTTP 4xx/5xx responses raise
        :class:`GraphApiError` instead of returning ``None``.
        """
        token = self._oauth.get_access_token()
        if not token:
            logger.error("No valid Microsoft access token available.")
            return None

        url = f"{self._base_url}{path}"
        req_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if headers:
            req_headers.update(headers)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = self._session.request(
                    method, url,
                    json=json, params=params,
                    headers=req_headers, timeout=timeout,
                )

                # Rate limit backoff
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 5))
                    logger.warning("Graph API rate limited. Retrying in %ds", retry_after)
                    time.sleep(retry_after)
                    continue

                # Token expired — refresh and retry once
                if resp.status_code == 401 and attempt == 0:
                    logger.info("Graph API 401 — refreshing token")
                    new_token = self._oauth.get_access_token()
                    if new_token:
                        req_headers["Authorization"] = f"Bearer {new_token}"
                        continue
                    return None

                if resp.status_code >= 400:
                    logger.error(
                        "Graph API %s %s → %d: %s",
                        method, path, resp.status_code, resp.text[:500],
                    )
                    if strict:
                        raise GraphApiError(
                            resp.status_code,
                            f"{method} {path} → {resp.status_code}",
                        )
                    return None

                # 202 Accepted (sendMail / reply / mark-read) and any
                # other empty body are successes: resp.json() on them used
                # to raise "Expecting value: line 1 column 1" and log a
                # bogus failure that made successful sends look broken.
                if resp.status_code in (202, 204):
                    return {}
                if not (resp.text or "").strip():
                    return {}

                return resp.json()

            except GraphApiError:
                raise
            except requests.exceptions.Timeout:
                logger.warning("Graph API request timed out (attempt %d)", attempt + 1)
            except requests.exceptions.ConnectionError as exc:
                logger.warning("Graph API connection error: %s", exc)
            except Exception as exc:
                logger.error("Graph API request failed: %s", exc)
                return None

        return None

    # -- convenience methods ------------------------------------------------

    def get(self, path: str, **kwargs) -> dict[str, Any] | None:
        """GET request."""
        return self._request("GET", path, **kwargs)

    def post(self, path: str, json: dict | None = None, **kwargs) -> dict[str, Any] | None:
        """POST request."""
        return self._request("POST", path, json=json, **kwargs)

    def patch(self, path: str, json: dict | None = None, **kwargs) -> dict[str, Any] | None:
        """PATCH request."""
        return self._request("PATCH", path, json=json, **kwargs)

    def delete(self, path: str, **kwargs) -> dict[str, Any] | None:
        """DELETE request."""
        return self._request("DELETE", path, **kwargs)

    def get_bytes(
        self,
        path: str,
        *,
        accept: str = "application/octet-stream",
        timeout: int = 60,
    ) -> bytes | None:
        """GET a non-JSON resource (e.g. message MIME via ``/$value``).

        Returns raw response bytes, or ``None`` on error.  Mirrors
        ``_request``'s 429 backoff and one-shot 401 refresh.
        """
        token = self._oauth.get_access_token()
        if not token:
            logger.error("No valid Microsoft access token available.")
            return None

        url = f"{self._base_url}{path}"
        headers = {"Authorization": f"Bearer {token}", "Accept": accept}

        for attempt in range(3):
            try:
                resp = self._session.get(url, headers=headers, timeout=timeout)
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 5))
                    logger.warning("Graph API rate limited. Retrying in %ds", retry_after)
                    time.sleep(retry_after)
                    continue
                if resp.status_code == 401 and attempt == 0:
                    new_token = self._oauth.get_access_token()
                    if new_token:
                        headers["Authorization"] = f"Bearer {new_token}"
                        continue
                    return None
                if resp.status_code >= 400:
                    logger.error(
                        "Graph bytes GET %s → %d", path, resp.status_code
                    )
                    return None
                return resp.content
            except requests.exceptions.Timeout:
                logger.warning("Graph bytes request timed out (attempt %d)", attempt + 1)
            except requests.exceptions.ConnectionError as exc:
                logger.warning("Graph bytes connection error: %s", exc)
            except Exception as exc:
                logger.error("Graph bytes request failed: %s", exc)
                return None
        return None

    # -- pagination helper --------------------------------------------------

    def get_all_pages(
        self, path: str, *, max_pages: int = 10, **kwargs
    ) -> list[dict]:
        """Follow ``@odata.nextLink`` to collect all pages of results.

        Parameters
        ----------
        path:
            Initial Graph API path (e.g. ``/me/messages``).
        max_pages:
            Safety limit on pagination depth.

        Returns
        -------
        Flattened list of all ``value`` items across pages.
        """
        all_items: list[dict] = []
        current_path = path
        # @odata.nextLink is a complete URL carrying the original query
        # options, so follow-up pages must NOT resend `params` — Graph
        # rejects the result with "$top was specified more than once".
        follow_kwargs = {k: v for k, v in kwargs.items() if k != "params"}

        for page in range(max_pages):
            result = self.get(
                current_path, **(kwargs if page == 0 else follow_kwargs)
            )
            if result is None:
                break

            items = result.get("value", [])
            all_items.extend(items)

            next_link = result.get("@odata.nextLink")
            if not next_link:
                break

            # nextLink is a full URL — convert to a base-relative path
            # (strip origin + /v1.0 segment; base_url is re-prepended).
            from src.microsoft.delta import _to_path
            current_path = _to_path(next_link)

        return all_items

    # -- test connection ----------------------------------------------------

    def test_connection(self) -> dict[str, bool]:
        """Test connectivity to each configured Graph API service.

        Returns a dict mapping service names to True (OK) or False (error).
        """
        results: dict[str, bool] = {}

        tests = {
            "mail": "/me/mailFolders/inbox",
            "calendar": "/me/calendar",
            "tasks": "/me/todo/lists",
            "files": "/me/drive",
        }

        for name, path in tests.items():
            try:
                result = self.get(path, timeout=10)
                results[name] = result is not None
            except Exception as exc:
                logger.warning("Graph API %s test failed: %s", name, exc)
                results[name] = False

        return results
