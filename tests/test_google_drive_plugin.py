"""Tests for Google Drive ingestion plugin."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.google.drive_plugin import GoogleDrivePlugin, FILE_TYPE_FILTERS
from src.plugins.base import PluginSkip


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

    def test_build_query_prefers_resolved_ids(self, mock_service) -> None:
        """Resolved IDs must win over the raw (name) references."""
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["stock_portfolio"],
            "file_types": ["document"],
        })
        plugin._resolved_folder_ids = ["1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"]
        query = plugin._build_query()
        assert "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" in query
        assert "stock_portfolio" not in query

    def test_resolve_folder_name_to_id(self, mock_service) -> None:
        """A folder *name* is looked up and replaced with its Drive ID."""
        mock_service.files().list().execute.return_value = {
            "files": [{"id": "folder_id_1", "name": "stock_portfolio"}],
        }
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["stock_portfolio"],
        })
        resolved = plugin.resolve_folder_ids()
        assert resolved == ["folder_id_1"]
        # Raw refs are preserved so retries and state reporting still work.
        assert plugin.folder_ids == ["stock_portfolio"]
        assert "folder_id_1" in plugin._build_query()

        # The lookup query must target folders by name.
        q = mock_service.files().list.call_args.kwargs["q"]
        assert "stock_portfolio" in q
        assert "application/vnd.google-apps.folder" in q

    def test_resolve_folder_is_cached(self, mock_service) -> None:
        """Repeat cycles must not re-query the Drive API."""
        mock_service.files().list().execute.return_value = {
            "files": [{"id": "folder_id_1", "name": "some_folder"}],
        }
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["some_folder"],
        })
        plugin.resolve_folder_ids()
        calls = mock_service.files().list.call_count
        plugin.resolve_folder_ids()
        assert mock_service.files().list.call_count == calls

    def test_resolve_prefers_name_match_over_id_heuristic(self, mock_service) -> None:
        """A long spaceless name still resolves as a name, not an ID."""
        mock_service.files().list().execute.return_value = {
            "files": [{"id": "real_folder_id", "name": "abcdefghijkl"}],
        }
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["abcdefghijkl"],
        })
        assert plugin.resolve_folder_ids() == ["real_folder_id"]

    def test_resolve_keeps_ref_when_name_not_found(self, mock_service) -> None:
        """An unknown ref stays in the query — never widens to all Drive."""
        mock_service.files().list().execute.return_value = {"files": []}
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["no_such_folder"],
        })
        assert plugin.resolve_folder_ids() == ["no_such_folder"]
        assert "no_such_folder" in plugin._build_query()

    def test_resolve_treats_drive_id_as_id(self, mock_service) -> None:
        """A real Drive ID with no name match is used verbatim and cached."""
        drive_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
        mock_service.files().list().execute.return_value = {"files": []}
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": [drive_id],
        })
        assert plugin.resolve_folder_ids() == [drive_id]
        assert plugin._folder_id_cache[drive_id] == [drive_id]

    def test_resolve_api_error_keeps_ref(self, mock_service) -> None:
        """A lookup failure keeps the raw ref rather than dropping the filter."""
        mock_service.files().list().execute.side_effect = Exception("API error")
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["some_folder"],
        })
        assert plugin.resolve_folder_ids() == ["some_folder"]
        assert "some_folder" in plugin._build_query()

    def test_resolve_deduplicates_ids(self, mock_service) -> None:
        """Two refs resolving to the same folder yield one filter entry."""
        def _execute(**kwargs):
            return {"files": [{"id": "folder_id_1", "name": "x"}]}
        mock_service.files().list().execute.side_effect = _execute
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["dup_a", "dup_b"],
        })
        assert plugin.resolve_folder_ids() == ["folder_id_1"]

    def test_resolve_noop_without_service_or_folders(self, mock_service) -> None:
        plugin = GoogleDrivePlugin(config={"folder_ids": []})
        assert plugin.resolve_folder_ids() == []
        mock_service.files().list.assert_not_called()

    def test_discover_resolves_folders_before_query(self, mock_service) -> None:
        """discover_documents() must filter on the resolved ID."""
        responses = [
            # 1) name resolution
            {"files": [{"id": "folder_id_1", "name": "stock_portfolio"}]},
            # 2) file listing
            {"files": [{"id": "file_1", "name": "Doc1",
                        "mimeType": "application/vnd.google-apps.document"}]},
        ]
        mock_service.files().list().execute.side_effect = responses
        plugin = GoogleDrivePlugin(config={
            "drive_service": mock_service,
            "folder_ids": ["stock_portfolio"],
            "file_types": ["document"],
        })
        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["file_1"]
        discovery_q = mock_service.files().list.call_args_list[-1].kwargs["q"]
        assert "'folder_id_1' in parents" in discovery_q
        assert "stock_portfolio" not in discovery_q

    def test_discover_empty_folder_ids_scans_everything(self, mock_service) -> None:
        """Empty folder_ids keeps the no-folder-filter behaviour (all Drive)."""
        mock_service.files().list().execute.return_value = {"files": []}
        plugin = GoogleDrivePlugin(config={"drive_service": mock_service})
        list(plugin.discover_documents())
        query = mock_service.files().list.call_args.kwargs["q"]
        assert "in parents" not in query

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

    def test_load_document_reports_processing_start(self, plugin, mock_service, capsys) -> None:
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

            assert "? Processing Test Doc..." in capsys.readouterr().out
        assert doc.file_name == "Test Doc"
        assert doc.source_type == "google_drive"
        assert doc.plugin_metadata["file_id"] == "file_1"

    def test_pdf_content_is_extracted_before_ingestion(self, plugin) -> None:
        """PDFs go through the shared per-file dispatch (pdf_to_md)."""
        from unittest.mock import patch

        from src.ingestion.conversion import ContentType

        with patch.object(plugin, "_download_bytes", return_value=b"pdf bytes") as download:
            with patch(
                "src.ingestion.content_extract.convert",
                return_value="Extracted PDF text",
            ) as extract:
                content = plugin._export_file(
                    "file_1", "application/pdf", "Test.pdf"
                )

        assert content == "Extracted PDF text"
        download.assert_called_once_with("file_1")
        extract.assert_called_once_with(
            ContentType.PDF, ContentType.MARKDOWN, b"pdf bytes"
        )

    def test_textless_pdf_is_skipped_not_stubbed(self, plugin) -> None:
        """No embedded text → None → PluginSkip; no stub document."""
        from unittest.mock import patch

        with patch.object(plugin, "_download_bytes", return_value=b"pdf bytes"):
            with patch(
                "src.ingestion.content_extract.convert", return_value=""
            ):
                content = plugin._export_file(
                    "file_1", "application/pdf", "Scanned.pdf"
                )

        assert content is None

    def test_load_document_skips_unextractable_payload(
        self, plugin, mock_service
    ) -> None:
        """Unsupported binaries are skipped, never indexed as garbage."""
        from unittest.mock import patch

        mock_service.files().get().execute.return_value = {
            "id": "file_1",
            "name": "archive.zip",
            "mimeType": "application/zip",
            "size": "10",
            "modifiedTime": "2026-10-15T10:00:00Z",
            "createdTime": "2026-10-01T08:00:00Z",
        }
        with patch.object(
            plugin, "_download_bytes", return_value=b"PK\x03\x04\x00"
        ):
            result = plugin.load_document(Path("gdrive://file_1"))

        assert isinstance(result, PluginSkip)
        assert "no readable text" in result.reason

    def test_image_and_audio_categories_are_available(self) -> None:
        """Loose folders: jpg/mp3 opt in via file_types like any folder."""
        assert "image/jpeg" in FILE_TYPE_FILTERS["image"]
        assert "audio/mpeg" in FILE_TYPE_FILTERS["audio"]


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
