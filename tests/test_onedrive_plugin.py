"""Tests for the OneDrive ingestion plugin (Microsoft Graph).

Covers:
- config parsing (``microsoft_graph.onedrive`` → ``MicrosoftGraphConfig``)
- extension filter: bare (``"txt"``) and dotted (``".txt"``) spellings
- size cap filter
- recursive folder walk in ``discover_documents()``
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import AppConfig
from src.ingestion.content_extract import classify_payload
from src.microsoft.onedrive_plugin import OneDrivePlugin

ROOT = "/me/drive/root/children"


class FakeGraph:
    """Minimal stand-in for ``MicrosoftGraphClient.get_all_pages()``."""

    def __init__(self, pages: dict[str, list[dict]]):
        self.pages = pages
        self.calls: list[str] = []

    def get_all_pages(self, path, params=None):  # noqa: ANN001
        self.calls.append(path)
        return list(self.pages.get(path, []))


def _plugin(**overrides) -> OneDrivePlugin:
    config = {"source_type": "onedrive"}
    config.update(overrides)
    return OneDrivePlugin(config)


def _load_config(tmp_path: Path, body: str) -> AppConfig:
    config_file = tmp_path / "app.yaml"
    config_file.write_text(body, encoding="utf-8")
    return AppConfig.from_file(str(config_file))


# ---------------------------------------------------------------------------
# Config parsing — app.yaml is the single source of truth for OneDrive scope
# ---------------------------------------------------------------------------

def test_onedrive_scope_parsed_from_app_yaml(tmp_path: Path):
    config = _load_config(
        tmp_path,
        "microsoft_graph:\n"
        "  enabled: true\n"
        "  onedrive:\n"
        "    enabled: true\n"
        "    folder_path: \"Shared/Documents\"\n"
        "    max_file_size_mb: 5\n"
        "    file_extensions: [\"txt\", \".md\"]\n"
        "    sync_interval_minutes: 15\n",
    )
    ms = config.microsoft_graph
    assert ms.onedrive_enabled is True
    assert ms.onedrive_folder_path == "Shared/Documents"
    assert ms.onedrive_max_file_size_mb == 5
    assert ms.onedrive_file_extensions == ["txt", ".md"]
    assert ms.onedrive_sync_interval_minutes == 15


def test_onedrive_defaults_when_block_absent(tmp_path: Path):
    config = _load_config(tmp_path, "app:\n  name: test\n")
    ms = config.microsoft_graph
    assert ms.onedrive_enabled is False
    assert ms.onedrive_folder_path == "/"
    assert ms.onedrive_file_extensions == []
    assert ms.onedrive_sync_interval_minutes == 60


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def test_bare_extension_matches_dotted_suffix():
    """'txt' must match Path.suffix '.txt' (previously matched nothing)."""
    plugin = _plugin(file_extensions=["txt"])
    assert plugin._should_include({"name": "notes.txt", "size": 10}) is True
    assert plugin._should_include({"name": "photo.jpg", "size": 10}) is False


def test_dotted_extension_matches_too():
    plugin = _plugin(file_extensions=[".TXT"])
    assert plugin._should_include({"name": "notes.txt", "size": 10}) is True
    assert plugin._should_include({"name": "notes.md", "size": 10}) is False


def test_empty_extensions_include_everything():
    plugin = _plugin()
    assert plugin.file_extensions == []
    assert plugin._should_include({"name": "anything.bin", "size": 10}) is True


def test_size_cap_filters_large_files():
    plugin = _plugin(max_file_size_mb=1)
    limit = 1024 * 1024
    assert plugin._should_include({"name": "a.txt", "size": limit}) is True
    assert plugin._should_include({"name": "a.txt", "size": limit + 1}) is False


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def test_discover_lists_root_files():
    graph = FakeGraph(
        {ROOT: [{"id": "A1", "name": "a.txt", "size": 3,
                 "file": {"mimeType": "text/plain"}}]}
    )
    plugin = _plugin(graph_client=graph)
    assert [p.name for p in plugin.discover_documents()] == ["A1"]


def test_discover_recurses_into_subfolders():
    """Graph's /children returns one level — sub-folders must be walked."""
    graph = FakeGraph(
        {
            ROOT: [
                {"id": "F1", "name": "Docs", "folder": {}},
                {"id": "A1", "name": "a.txt", "size": 3,
                 "file": {"mimeType": "text/plain"}},
            ],
            "/me/drive/items/F1/children": [
                {"id": "B1", "name": "b.txt", "size": 4,
                 "file": {"mimeType": "text/plain"}},
            ],
        }
    )
    plugin = _plugin(graph_client=graph)
    found = sorted(p.name for p in plugin.discover_documents())
    assert found == ["A1", "B1"]
    assert "/me/drive/items/F1/children" in graph.calls


def test_discover_respects_filters():
    graph = FakeGraph(
        {
            ROOT: [
                {"id": "A1", "name": "a.txt", "size": 10,
                 "file": {"mimeType": "text/plain"}},
                {"id": "A2", "name": "big.txt", "size": 10 * 1024 * 1024,
                 "file": {"mimeType": "text/plain"}},
                {"id": "A3", "name": "b.jpg", "size": 10,
                 "file": {"mimeType": "image/jpeg"}},
                {"id": "F1", "name": "folder", "folder": {}},
            ]
        }
    )
    plugin = _plugin(graph_client=graph, file_extensions=["txt"], max_file_size_mb=1)
    assert [p.name for p in plugin.discover_documents()] == ["A1"]


def test_discover_without_graph_client_yields_nothing():
    plugin = _plugin()
    assert list(plugin.discover_documents()) == []


# ---------------------------------------------------------------------------
# Content download
# ---------------------------------------------------------------------------

class FakeOAuth:
    def get_access_token(self, *args, **kwargs):  # noqa: ANN001
        return "fake-token"


class FakeGraphWithOAuth(FakeGraph):
    """Fake Graph client with a token and canned item metadata."""

    def __init__(self, pages=None, meta: dict | None = None):
        super().__init__(pages or {})
        self._oauth = FakeOAuth()
        self.meta = {
            "name": "notes.txt",
            "file": {"mimeType": "text/plain"},
            "size": 12,
            "lastModifiedDateTime": "2026-09-28T00:00:00Z",
        }
        if meta:
            self.meta.update(meta)

    def get(self, path, **kwargs):  # noqa: ANN001
        return dict(self.meta)


class _FakeResponse:
    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content


def _patch_download(monkeypatch, status_code=200, content=b""):
    import requests

    monkeypatch.setattr(
        requests, "get", lambda *a, **k: _FakeResponse(status_code, content)
    )


def test_download_text_file(monkeypatch):
    import requests

    seen = {}

    def fake_get(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs.get("headers", {})
        return _FakeResponse(200, "hello one drive".encode())

    monkeypatch.setattr(requests, "get", fake_get)
    plugin = _plugin(graph_client=FakeGraphWithOAuth())
    assert plugin._download_file("ABC123", "text/plain", "notes.txt") == "hello one drive"
    assert seen["url"].endswith("/me/drive/items/ABC123/content")
    assert seen["headers"]["Authorization"] == "Bearer fake-token"


def test_download_pdf_routes_through_conversion_multiplexer(monkeypatch):
    """PDFs must reach pdf_to_md, not be refused as 'binary'."""
    from src.ingestion import content_extract, conversion as conversion_module

    calls = []

    def fake_convert(input_type, output_type, data):
        calls.append((input_type, output_type, data))
        return "# extracted pdf text"

    monkeypatch.setattr(content_extract, "convert", fake_convert)
    _patch_download(monkeypatch, content=b"%PDF-1.7 ...")

    plugin = _plugin(graph_client=FakeGraphWithOAuth())
    result = plugin._download_file(
        "ABC123", "application/pdf", "report.pdf"
    )
    assert result == "# extracted pdf text"
    assert calls[0][0] == conversion_module.ContentType.PDF
    assert calls[0][1] == conversion_module.ContentType.MARKDOWN


def test_download_image_routes_through_exif_converter(monkeypatch):
    from src.ingestion import content_extract, conversion as conversion_module

    calls = []

    def fake_convert(input_type, output_type, data):
        calls.append(input_type)
        return "- camera: TestCam"

    monkeypatch.setattr(content_extract, "convert", fake_convert)
    _patch_download(monkeypatch, content=b"\xff\xd8\xff\xe0binaryjpeg")

    plugin = _plugin(graph_client=FakeGraphWithOAuth())
    result = plugin._download_file("ABC123", "image/jpeg", "photo.jpg")
    assert result == "- camera: TestCam"
    assert calls == [conversion_module.ContentType.IMAGE]


def test_unparseable_docx_returns_none(monkeypatch):
    """A .docx that cannot be opened yields None rather than garbage text.

    .docx now has a converter (``docx_to_md``), so the file is routed to
    it; these bytes are not a real OOXML package, so the converter returns
    nothing and the file is skipped as before.
    """
    from src.ingestion import content_extract

    attempted = []
    real_convert = content_extract.convert

    def spy(*a, **k):
        attempted.append(a)
        return real_convert(*a, **k)

    monkeypatch.setattr(content_extract, "convert", spy)
    _patch_download(monkeypatch, content=b"PK\x03\x04\x00\x00docx")

    plugin = _plugin(graph_client=FakeGraphWithOAuth())
    result = plugin._download_file(
        "ABC123",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "report.docx",
    )
    assert result is None
    # The docx converter was consulted this time (unlike the old
    # "no converter at all" behaviour).  The spy records the positional
    # args, so the entry is (input_type, output_type, data).
    assert len(attempted) == 1
    assert attempted[0][0] is content_extract.ContentType.DOCUMENT
    assert attempted[0][1] is content_extract.ContentType.MARKDOWN


def test_onenote_file_is_refused_live_mime_is_octet_stream():
    """Graph reports .one files as application/octet-stream (seen live)."""
    plugin = _plugin()
    payload = b"\x00\x01ONE binary"
    with pytest.raises(ValueError, match="no text converter"):
        classify_payload("application/octet-stream", "Recipes.one", payload)


def test_unknown_binary_is_refused_but_unknown_text_decodes():
    # NULs → binary of unknown type → refuse
    with pytest.raises(ValueError, match="unrecognised type"):
        classify_payload(
            "application/octet-stream", "blob.dat", b"\x00\x01\x02"
        )
    # No NULs → plainly text → decode directly
    assert (
        classify_payload("application/octet-stream", "blob.dat", b"plain text")
        is None
    )


def test_download_http_error_returns_none(monkeypatch):
    _patch_download(monkeypatch, status_code=404, content=b"")
    plugin = _plugin(graph_client=FakeGraphWithOAuth())
    assert plugin._download_file("ABC123", "text/plain", "notes.txt") is None


def test_load_document_skips_unsupported_format(monkeypatch):
    """load_document returns PluginSkip (not a stub doc) for .docx."""
    from src.plugins.base import PluginSkip

    _patch_download(monkeypatch, content=b"PK\x03\x04\x00\x00docx")
    graph = FakeGraphWithOAuth(
        meta={
            "name": "report.docx",
            "file": {
                "mimeType": (
                    "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document"
                )
            },
        }
    )
    plugin = _plugin(graph_client=graph)
    result = plugin.load_document(Path("onedrive://ABC123"))
    assert isinstance(result, PluginSkip)
    assert "no readable text" in result.reason


# ---------------------------------------------------------------------------
# Image enrichment (describe/OCR) — cloud scope
# ---------------------------------------------------------------------------

def _vision_agent(monkeypatch, response=("A sunny beach", None)):
    from unittest.mock import MagicMock

    agent = MagicMock()
    agent.run.return_value = response
    monkeypatch.setattr("src.llm.llmrequest.ChatAgent", lambda **kwargs: agent)
    return agent


def _vision_plugin() -> OneDrivePlugin:
    from src.plugins.tool_policy import PluginToolPolicy

    return OneDrivePlugin(
        {"source_type": "onedrive", "graph_client": FakeGraphWithOAuth()},
        tool_policy=PluginToolPolicy(model_vision=True),
    )


def test_cloud_image_gets_described(monkeypatch):
    from src.ingestion import image_enrich
    from src.ingestion.image_enrich import ImageEnrichOptions

    monkeypatch.setattr(
        image_enrich, "describe_image", lambda *a, **k: "A sunny beach"
    )
    _patch_download(monkeypatch, content=b"\xff\xd8\xff\xe0fakejpeg")
    plugin = _vision_plugin()
    plugin.set_enrich_options(ImageEnrichOptions(describe=True, scope="onedrive"))

    out = plugin._download_file("ABC123", "image/jpeg", "photo.jpg")
    assert out is not None
    assert "## Description" in out
    assert "A sunny beach" in out


def test_describe_off_by_default_makes_no_vision_call(monkeypatch):
    """ingestion.images.describe=false (default) → no ChatAgent at all."""
    agent = _vision_agent(monkeypatch)
    _patch_download(monkeypatch, content=b"\xff\xd8\xff\xe0fakejpeg")

    plugin = _vision_plugin()  # enrich options default to disabled
    assert plugin._download_file("ABC123", "image/jpeg", "photo.jpg") is None
    agent.run.assert_not_called()


def test_vision_policy_gates_cloud_describe(monkeypatch):
    """model_requirements.vision=false blocks the call even when enabled."""
    from src.ingestion.image_enrich import ImageEnrichOptions

    agent = _vision_agent(monkeypatch)
    _patch_download(monkeypatch, content=b"\xff\xd8\xff\xe0fakejpeg")

    plugin = _plugin(graph_client=FakeGraphWithOAuth())  # default policy → vision False
    plugin.set_enrich_options(ImageEnrichOptions(describe=True))

    assert plugin._download_file("ABC123", "image/jpeg", "photo.jpg") is None
    agent.run.assert_not_called()
