"""Small HTTP client for Todoist's REST and Sync APIs."""

from __future__ import annotations

import json

import httpx


class TodoistClient:
    """Authenticated client for Todoist APIs."""

    BASE_URL = "https://api.todoist.com/api/v1"

    def __init__(
        self,
        api_token: str,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        token = api_token.strip()
        if not token:
            raise ValueError("Todoist API token is required")
        self._http = http_client or httpx.Client(
            base_url=self.BASE_URL,
            timeout=30.0,
        )
        self._http.headers["Authorization"] = f"Bearer {token}"

    def sync(
        self,
        *,
        sync_token: str | None = None,
        resource_types: list[str] | None = None,
        commands: list[dict] | None = None,
    ) -> dict:
        """Read or write resources through the Todoist Sync API."""
        data: dict[str, str] = {}
        if sync_token is not None:
            data["sync_token"] = sync_token
        if resource_types is not None:
            data["resource_types"] = json.dumps(resource_types)
        if commands is not None:
            data["commands"] = json.dumps(commands)

        response = self._http.post("/sync", data=data)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Todoist Sync API returned a non-object response")
        return payload

    def list_projects(self) -> list[dict]:
        """Return all accessible Todoist projects using cursor pagination."""
        projects: list[dict] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while True:
            params: dict[str, str | int] = {"limit": 200}
            if cursor:
                params["cursor"] = cursor
            response = self._http.get("/projects", params=params)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(
                payload.get("results"), list
            ):
                raise ValueError("Todoist projects API returned an invalid response")
            projects.extend(
                project
                for project in payload["results"]
                if isinstance(project, dict)
            )

            next_cursor = payload.get("next_cursor")
            if not next_cursor:
                return projects
            if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
                raise ValueError("Todoist projects API returned an invalid cursor")
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def create_project(self, name: str) -> dict:
        """Create a Todoist project."""
        response = self._http.post("/projects", json={"name": name})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Todoist projects API returned an invalid response")
        return payload

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._http.close()
