"""Tests for MicrosoftGraphClient pagination."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.microsoft.client import MicrosoftGraphClient


class TestGetAllPages:
    @staticmethod
    def _client(pages: list[dict]) -> tuple[MicrosoftGraphClient, list]:
        client = MicrosoftGraphClient(oauth_manager=MagicMock())
        calls: list[tuple[str, dict]] = []

        def fake_get(path: str, **kwargs):
            calls.append((path, kwargs))
            return pages.pop(0)

        client.get = fake_get  # type: ignore[method-assign]
        return client, calls

    def test_follows_next_link_without_resending_params(self) -> None:
        """A nextLink already carries the query options — resending
        ``params`` duplicates them and Graph answers 400
        ("'$top' was specified more than once")."""
        pages = [
            {
                "value": [{"id": "a"}],
                "@odata.nextLink": (
                    "https://graph.microsoft.com/v1.0/me/events"
                    "?%24top=100&%24skip=100"
                ),
            },
            {"value": [{"id": "b"}]},
        ]
        client, calls = self._client(pages)

        result = client.get_all_pages(
            "/me/events", params={"$top": 100, "$select": "id"}
        )

        assert [r["id"] for r in result] == ["a", "b"]
        assert calls[0][0] == "/me/events"
        assert calls[0][1]["params"] == {"$top": 100, "$select": "id"}
        # follow-up: decoded path from nextLink, no params re-sent
        assert calls[1][1].get("params") is None
        assert "%24top=100" in calls[1][0] or "$top=100" in calls[1][0]

    def test_stops_when_a_page_fails(self) -> None:
        pages: list[dict] = [None, {"value": [{"id": "x"}]}]
        client, calls = self._client(pages)

        result = client.get_all_pages("/me/events", params={"$top": 5})

        assert result == []
        assert len(calls) == 1

    def test_collects_all_pages_without_next_link(self) -> None:
        client, calls = self._client([{"value": [{"id": "only"}]}])

        result = client.get_all_pages("/me/events")

        assert [r["id"] for r in result] == ["only"]
        assert len(calls) == 1
