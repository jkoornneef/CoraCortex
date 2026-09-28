"""Tests for MicrosoftGraphClient pagination."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.microsoft.client import MicrosoftGraphClient


class TestEmptyBodySuccess:
    """202/empty responses must count as success, not as JSON errors."""

    @staticmethod
    def _client(status_code: int, text: str, payload: dict | None = None):
        client = MicrosoftGraphClient(oauth_manager=MagicMock())
        response = MagicMock()
        response.status_code = status_code
        response.text = text
        response.headers = {}
        response.json.return_value = payload if payload is not None else {}
        client._session = MagicMock()
        client._session.request.return_value = response
        return client

    def test_send_mail_202_empty_body_is_success(self) -> None:
        """Graph answers /me/sendMail with 202 + empty body — parsing it
        used to raise 'Expecting value' and log a bogus failure."""
        client = self._client(202, "")
        assert client.post("/me/sendMail", json={"message": {}}) == {}

    def test_empty_body_without_202_is_success(self) -> None:
        client = self._client(200, "")
        assert client.post("/me/messages/x/reply", json={"comment": "hi"}) == {}

    def test_json_body_still_parsed(self) -> None:
        client = self._client(200, '{"id": "m1"}', payload={"id": "m1"})
        assert client.get("/me/messages/m1") == {"id": "m1"}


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
