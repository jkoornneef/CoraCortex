"""Tests for Microsoft Graph OAuth manager."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestMicrosoftOAuthManager:
    """Test suite for MicrosoftOAuthManager."""

    def _make_manager(self, tmp_path: Path) -> "MicrosoftOAuthManager":
        from src.microsoft.oauth import MicrosoftOAuthManager

        return MicrosoftOAuthManager(
            client_id="test-client-id-123",
            token_path=tmp_path / "ms_tokens.json",
            scopes=["mail", "calendar", "tasks"],
        )

    def test_init_creates_manager(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.client_id == "test-client-id-123"
        assert mgr.token_path == tmp_path / "ms_tokens.json"
        assert mgr.service_scopes == ["mail", "calendar", "tasks"]

    def test_resolve_scopes(self, tmp_path: Path) -> None:
        from src.microsoft.oauth import MicrosoftOAuthManager

        mgr = MicrosoftOAuthManager(
            client_id="test",
            token_path=tmp_path / "tokens.json",
            scopes=["mail", "calendar"],
        )
        scopes = mgr._resolve_scopes()
        assert "Mail.ReadWrite" in scopes
        assert "Calendars.ReadWrite" in scopes
        assert "Tasks.ReadWrite" not in scopes
        # reserved OIDC scopes must never be requested — MSAL rejects them
        # as input and appends them itself.
        assert "offline_access" not in scopes

    def test_resolve_scopes_strips_reserved_oidc_scopes(
        self, tmp_path: Path
    ) -> None:
        from src.microsoft.oauth import MicrosoftOAuthManager, RESERVED_SCOPES

        mgr = MicrosoftOAuthManager(
            client_id="test",
            token_path=tmp_path / "tokens.json",
            scopes=["mail", "offline_access", "openid", "profile"],
        )
        scopes = mgr._resolve_scopes()
        assert not set(scopes) & set(RESERVED_SCOPES)
        assert "Mail.ReadWrite" in scopes
        # reserved service names alone resolve to no requested scopes
        assert MicrosoftOAuthManager(
            client_id="test",
            token_path=tmp_path / "t2.json",
            scopes=["offline_access", "openid", "profile"],
        )._resolve_scopes() == []

    def test_is_authenticated_false_by_default(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.is_authenticated() is False

    def test_get_access_token_returns_none_when_not_authed(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.get_access_token() is None

    def test_get_auth_status_not_authenticated(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        status = mgr.get_auth_status()
        assert status["authenticated"] is False

    def test_sign_out_clears_tokens(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        mgr.token_path.write_text("fake_cache")
        result = mgr.sign_out()
        assert result is True

    def test_default_authority_is_consumers(self, tmp_path: Path) -> None:
        from src.microsoft.oauth import MicrosoftOAuthManager

        mgr = MicrosoftOAuthManager(
            client_id="test",
            token_path=tmp_path / "tokens.json",
        )
        assert "consumers" in mgr.authority
