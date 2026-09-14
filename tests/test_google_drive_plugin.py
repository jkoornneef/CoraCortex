"""Tests for Google Drive ingestion plugin."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.google.drive_plugin import GoogleDrivePlugin, FILE_TYPE_FILTERS


@pytest.fixture
def mock_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def plugin(mock_service) -> GoogleDrivePlugin:
    return GoogleDrivePlugin(config={
        "drive_service": mock_service,
        "folder_ids": [],
        "file_types": ["document", "spreadsheet", "pdf"],
        "max_file_size_mb": 10,
    })


class TestGoogleDrivePlugin:
    """Test suite for GoogleDrivePlugin."""

    def test_init_with_config(self, mock_service) -> None:
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["folder_1", "folder_2"],
            "file_types": ["document"],
            "max_file_size_mb": 5,
        })
        assert plugin.folder_ids == ["folder_1", "folder_2"]
        assert plugin.file_types == ["document"]
        assert plugin.max_file_size_bytes == 5 * 1024 * 1024

    def test_validate_config_no_service(self) -> None:
        plugin = GoogleDrivePlugin(config={})
        assert plugin.validate_config() is False

    def test_validate_config_with_service(self, mock_service) -> None:
        plugin = GoogleDrivePlugin(config={"drive_service": mock_service})
        assert plugin.validate_config() is True

    def test_build_query_excludes_trashed(self, plugin) -> None:
        query = plugin._build_query()
        assert "trashed = false" in query

    def test_build_query_includes_mime_types(self, plugin) -> None:
        query = plugin._build_query()
        # Should include document, spreadsheet, and pdf MIME types
        assert "vnd.google-apps.document" in query
        assert "vnd.google-apps.spreadsheet" in query
        assert "application/pdf" in query
        # presentation not in config, so should not be in query
        assert "vnd.google-apps.presentation" not in query

    def test_build_query_with_folders(self, mock_service) -> None:
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["folder_abc"],
            "file_types": ["document"],
        })
        query = plugin._build_query()
        assert "folder_abc" in query
        assert "in parents" in query

    def test_discover_documents_yields_paths(self, plugin, mock_service) -> None:
        mock_service.files().list().execute.return_value = {
            "files": [
                {"id": "file_1", "name": "Doc1", "mimeType": "application/vnd.google-apps.document"},
                {"id": "file_2", "name": "Doc2", "mimeType": "application/vnd.google-apps.document"},
            ],
        }
        paths = list(plugin.discover_documents())
        assert len(paths) == 2
        assert paths[0].name == "file_1"
        # Path representation varies by OS; verify the name portion
        assert paths[0].name == "file_1"

    def test_discover_documents_skips_large_files(self, plugin, mock_service) -> None:
        mock_service.files().list().execute.return_value = {
            "files": [
                {"id": "file_1", "name": "Small", "size": "1000"},
                {"id": "file_2", "name": "Huge", "size": str(100 * 1024 * 1024)},  # 100MB
            ],
        }
        paths = list(plugin.discover_documents())
        assert len(paths) == 1
        assert paths[0].name == "file_1"

    def test_discover_documents_empty(self, plugin, mock_service) -> None:
        mock_service.files().list().execute.return_value = {"files": []}
        paths = list(plugin.discover_documents())
        assert paths == []

    def test_discover_documents_handles_api_error(self, plugin, mock_service) -> None:
        mock_service.files().list().execute.side_effect = Exception("API error")
        paths = list(plugin.discover_documents())
        assert paths == []

    def test_load_document_returns_plugin_document(self, plugin, mock_service) -> None:
        mock_service.files().get().execute.return_value = {
            "id": "file_1",
            "name": "Test Doc",
            "mimeType": "text/plain",
            "size": "1234",
            "modifiedTime": "2026-10-15T10:00:00Z",
            "createdTime": "2026-10-01T08:00:00Z",
        }
        # Mock download
        from unittest.mock import patch
        with patch("src.google.drive_plugin._get_downloader") as mock_dl:
            mock_dl.return_value.next_chunk.return_value = (None, True)
            mock_dl.return_value._fd = MagicMock()
            # The downloader writes to a BytesIO, so we need to mock the content
            def fake_download(chunksize=None):
                # The BytesIO will be empty since we mocked, but that's OK for test
                return (True, 0)
            mock_dl.return_value.next_chunk = fake_download

            # Also mock the BytesIO to return content
            with patch("src.google.drive_plugin.io.BytesIO") as mock_bytesio:
                mock_buffer = MagicMock()
                mock_buffer.getvalue.return_value = b"Hello from Drive"
                mock_bytesio.return_value = mock_buffer

                doc = plugin.load_document(Path("gdrive://file_1"))

        assert doc.file_name == "Test Doc"
        assert doc.source_type == "google_drive"
        assert doc.plugin_metadata["file_id"] == "file_1"


class TestFileTypeFilters:
    """Test the FILE_TYPE_FILTERS constant."""

    def test_document_types_include_gdocs(self) -> None:
        assert "application/vnd.google-apps.document" in FILE_TYPE_FILTERS["document"]

    def test_spreadsheet_types_include_gsheets(self) -> None:
        assert "application/vnd.google-apps.spreadsheet" in FILE_TYPE_FILTERS["spreadsheet"]

    def test_presentation_types_include_gslides(self) -> None:
        assert "application/vnd.google-apps.presentation" in FILE_TYPE_FILTERS["presentation"]

    def test_pdf_types(self) -> None:
        assert "application/pdf" in FILE_TYPE_FILTERS["pdf"]
