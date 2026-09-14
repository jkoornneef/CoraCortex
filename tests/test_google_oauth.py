"""Tests for Google OAuth2 manager."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


class TestGoogleOAuthManager:
    """Test suite for GoogleOAuthManager."""

    def _make_manager(self, tmp_path: Path) -> "GoogleOAuthManager":
        from src.google.oauth import GoogleOAuthManager

        return GoogleOAuthManager(
            credentials_path=tmp_path / "client_secrets.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail", "calendar"],
        )

    def test_init_creates_manager(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.credentials_path == tmp_path / "client_secrets.json"
        assert mgr.token_path == tmp_path / "tokens.json"
        assert mgr.scopes == ["gmail", "calendar"]

    def test_resolve_scopes(self, tmp_path: Path) -> None:
        from src.google.oauth import GoogleOAuthManager

        mgr = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail", "calendar", "drive"],
        )
        scopes = mgr._resolve_scopes()
        assert "https://www.googleapis.com/auth/gmail.readonly" in scopes
        assert "https://www.googleapis.com/auth/gmail.send" in scopes
        assert "https://www.googleapis.com/auth/gmail.modify" in scopes
        assert "https://www.googleapis.com/auth/calendar" in scopes
        assert "https://www.googleapis.com/auth/tasks" not in scopes
        assert "https://www.googleapis.com/auth/drive.readonly" in scopes

    def test_resolve_scopes_deduplicates(self, tmp_path: Path) -> None:
        from src.google.oauth import GoogleOAuthManager

        mgr = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail", "gmail"],  # duplicate
        )
        scopes = mgr._resolve_scopes()
        gmail_count = sum(1 for s in scopes if "gmail" in s)
        # Should have exactly 3 gmail scopes (read, send, modify) despite duplicate
        assert gmail_count == 3

    def test_load_token_no_file(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr._load_token() is False

    def test_load_token_invalid_json(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        mgr.token_path.write_text("not json {{{")
        assert mgr._load_token() is False

    def test_save_and_load_token(self, tmp_path: Path) -> None:
        from src.google.oauth import GoogleOAuthManager
        from google.oauth2.credentials import Credentials

        mgr = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail"],
        )
        # Set a mock credential
        mgr._creds = Credentials(
            token="test_token_123",
            refresh_token="refresh_456",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="client_id_789",
            client_secret="secret_abc",
            scopes=["https://www.googleapis.com/auth/gmail.readonly"],
        )
        mgr._save_token()

        # Verify file was written
        assert mgr.token_path.exists()
        data = json.loads(mgr.token_path.read_text())
        assert data["token"] == "test_token_123"
        assert data["refresh_token"] == "refresh_456"
        assert data["client_id"] == "client_id_789"

        # Load it back
        mgr2 = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail"],
        )
        assert mgr2._load_token() is True
        assert mgr2._creds is not None
        assert mgr2._creds.token == "test_token_123"

    def test_get_credentials_returns_none_when_not_authed(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.get_credentials() is None

    def test_is_authenticated_false_by_default(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        assert mgr.is_authenticated() is False

    def test_revoke_clears_token(self, tmp_path: Path) -> None:
        from src.google.oauth import GoogleOAuthManager
        from google.oauth2.credentials import Credentials

        mgr = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail"],
        )
        mgr._creds = Credentials(token="test_token")
        mgr._save_token()
        assert mgr.token_path.exists()

        with patch("google.auth.transport.requests.Request"):
            result = mgr.revoke()

        assert result is True
        assert mgr._creds is None
        assert not mgr.token_path.exists()

    def test_get_auth_status_not_authenticated(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        status = mgr.get_auth_status()
        assert status["authenticated"] is False
        assert status["scopes"] == []

    def test_authenticate_fails_without_credentials_file(self, tmp_path: Path) -> None:
        mgr = self._make_manager(tmp_path)
        # credentials_path does not exist
        assert mgr.authenticate() is False

    def test_authenticate_fails_with_invalid_flow(self, tmp_path: Path) -> None:
        from src.google.oauth import GoogleOAuthManager

        mgr = GoogleOAuthManager(
            credentials_path=tmp_path / "creds.json",
            token_path=tmp_path / "tokens.json",
            scopes=["gmail"],
        )
        # Create a dummy credentials file
        mgr.credentials_path.write_text("{}")

        with patch("src.google.oauth.InstalledAppFlow") as MockFlow:
            MockFlow.from_client_secrets_file.side_effect = Exception("Bad creds")
            assert mgr.authenticate() is False
