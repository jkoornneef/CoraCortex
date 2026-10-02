"""
Tests for the photo album plugin.

Covers:
- EXIF extraction integration
- Path metadata extraction from directory hierarchy
- Context file reading
- Companion .txt description detection
- Photo plugin discovery and document loading
- Plugin registry integration
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.photo_metadata import (
    extract_path_metadata,
    find_companion_description,
    is_image_file,
    photo_to_markdown,
    read_context_file,
)
from src.plugins.photos.plugin import PhotoAlbumPlugin
from src.plugins.base import PluginSkip


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_test_image(tmp_path: Path, filename: str = "test.jpg") -> Path:
    """Create a minimal valid JPEG image."""
    from PIL import Image
    img = Image.new("RGB", (100, 100), color="blue")
    file_path = tmp_path / filename
    img.save(str(file_path), "JPEG")
    return file_path


# ---------------------------------------------------------------------------
# Tests: is_image_file
# ---------------------------------------------------------------------------

class TestIsImageFile:
    def test_jpg(self):
        assert is_image_file("photo.jpg") is True

    def test_jpeg(self):
        assert is_image_file("photo.jpeg") is True

    def test_png(self):
        assert is_image_file("photo.png") is True

    def test_webp(self):
        assert is_image_file("photo.webp") is True

    def test_heic(self):
        assert is_image_file("photo.heic") is True

    def test_not_image(self):
        assert is_image_file("readme.txt") is False

    def test_path_object(self):
        assert is_image_file(Path("photo.jpg")) is True


# ---------------------------------------------------------------------------
# Tests: read_context_file
# ---------------------------------------------------------------------------

class TestReadContextFile:
    def test_reads_context_md(self, tmp_path):
        (tmp_path / "context.md").write_text("This is a beach vacation.", encoding="utf-8")
        assert read_context_file(tmp_path) == "This is a beach vacation."

    def test_reads_context_txt(self, tmp_path):
        (tmp_path / "context.txt").write_text("Christmas 2023.", encoding="utf-8")
        assert read_context_file(tmp_path) == "Christmas 2023."

    def test_md_takes_precedence(self, tmp_path):
        (tmp_path / "context.md").write_text("MD version", encoding="utf-8")
        (tmp_path / "context.txt").write_text("TXT version", encoding="utf-8")
        assert read_context_file(tmp_path) == "MD version"

    def test_no_context_file(self, tmp_path):
        assert read_context_file(tmp_path) is None


# ---------------------------------------------------------------------------
# Tests: find_companion_description
# ---------------------------------------------------------------------------

class TestFindCompanionDescription:
    def test_finds_txt(self, tmp_path):
        img = _make_test_image(tmp_path, "photo.jpg")
        (tmp_path / "photo.txt").write_text("A beautiful sunset.", encoding="utf-8")
        assert find_companion_description(img) == "A beautiful sunset."

    def test_empty_txt_returns_none(self, tmp_path):
        img = _make_test_image(tmp_path, "photo.jpg")
        (tmp_path / "photo.txt").write_text("", encoding="utf-8")
        assert find_companion_description(img) is None

    def test_no_txt_returns_none(self, tmp_path):
        img = _make_test_image(tmp_path, "photo.jpg")
        assert find_companion_description(img) is None


# ---------------------------------------------------------------------------
# Tests: extract_path_metadata
# ---------------------------------------------------------------------------

class TestExtractPathMetadata:
    def test_flat(self, tmp_path):
        file = tmp_path / "photo.jpg"
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_directories"] == []

    def test_year_folder(self, tmp_path):
        sub = tmp_path / "2024"
        sub.mkdir()
        file = sub / "photo.jpg"
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_year"] == "2024"

    def test_date_folder(self, tmp_path):
        sub = tmp_path / "2024-07-15 - Birthday"
        sub.mkdir()
        file = sub / "cake.jpg"
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_date"] == "2024-07-15"
        assert meta["path_year"] == "2024"

    def test_mm_description_folder(self, tmp_path):
        sub = tmp_path / "07 - Aruba Vacation"
        sub.mkdir()
        file = sub / "beach.jpg"
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_month_description"] == "07 - Aruba Vacation"

    def test_nested_folders(self, tmp_path):
        sub = tmp_path / "2024" / "07 - Aruba"
        sub.mkdir(parents=True)
        file = sub / "beach.jpg"
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_year"] == "2024"
        assert "2024" in meta["path_directories"]
        assert "07 - Aruba" in meta["path_directories"]


# ---------------------------------------------------------------------------
# Tests: photo_to_markdown
# ---------------------------------------------------------------------------

class TestPhotoToMarkdown:
    def test_basic_output(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        md = photo_to_markdown(img, heading="Test Photo")
        assert "# Test Photo" in md
        assert "## Image Properties" in md

    def test_with_path_metadata(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        path_meta = {"path_year": "2024", "path_relative": "2024/test.jpg", "path_directories": ["2024"]}
        md = photo_to_markdown(img, path_metadata=path_meta)
        assert "## Path Metadata" in md
        assert "**Year (from path):** 2024" in md

    def test_with_llm_description(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        md = photo_to_markdown(img, llm_description="A blue square.")
        assert "## Image Description" in md
        assert "A blue square." in md

    def test_with_context(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        md = photo_to_markdown(img, context_text="Beach vacation photos.")
        assert "## Directory Context" in md
        assert "Beach vacation photos." in md


# ---------------------------------------------------------------------------
# Tests: PhotoAlbumPlugin
# ---------------------------------------------------------------------------

class TestPhotoAlbumPlugin:
    def test_init_without_root_path(self):
        # root_path is optional — set dynamically by the KB tab
        plugin = PhotoAlbumPlugin({})
        assert plugin.validate_config() is False

    def test_validate_config_false_when_missing(self):
        plugin = PhotoAlbumPlugin({"root_path": "/nonexistent/xyz"})
        assert plugin.validate_config() is False

    def test_validate_config_true_when_exists(self, tmp_path):
        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        assert plugin.validate_config() is True

    def test_discover_yields_images(self, tmp_path):
        _make_test_image(tmp_path, "photo.jpg")
        _make_test_image(tmp_path, "image.png")
        (tmp_path / "readme.txt").write_text("not an image")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        found = list(plugin.discover_documents())
        names = {f.name for f in found}
        assert "photo.jpg" in names
        assert "image.png" in names
        assert "readme.txt" not in names

    def test_discover_recursive(self, tmp_path):
        sub = tmp_path / "2024" / "Vacation"
        sub.mkdir(parents=True)
        _make_test_image(sub, "beach.jpg")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        found = list(plugin.discover_documents())
        assert any(f.name == "beach.jpg" for f in found)

    def test_load_document_extracts_metadata(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(img)

        assert doc.source_type == "photo"
        assert doc.plugin_metadata["filename"] == "test.jpg"
        assert "## Image Properties" in doc.content

    def test_load_includes_context(self, tmp_path):
        sub = tmp_path / "Vacation"
        sub.mkdir()
        (sub / "context.md").write_text("Aruba 2024 trip")
        img = _make_test_image(sub, "beach.jpg")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(img)
        assert "Aruba 2024 trip" in doc.content

    def test_load_includes_companion_txt(self, tmp_path):
        img = _make_test_image(tmp_path, "photo.jpg")
        (tmp_path / "photo.txt").write_text("A sunset over the ocean.")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(img)
        assert "A sunset over the ocean." in doc.content
        assert doc.plugin_metadata["has_llm_description"] is True

    def test_process_file_defers_non_photo_without_companion(self, tmp_path):
        text_file = tmp_path / "notes.txt"
        text_file.write_text("generic notes")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})

        assert plugin.process_file(text_file) is None

    def test_process_file_skips_companion_description(self, tmp_path):
        image = _make_test_image(tmp_path, "photo.jpg")
        companion = tmp_path / "photo.txt"
        companion.write_text("already embedded")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})

        result = plugin.process_file(companion)

        assert isinstance(result, PluginSkip)
        assert image.exists()

    def test_metadata_is_scalar(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(img)

        for key, value in doc.plugin_metadata.items():
            assert isinstance(value, (str, int, float, bool)) or value is None, \
                f"Metadata key {key!r} has non-scalar value"

    def test_describe_images_disabled_by_default(self, tmp_path):
        img = _make_test_image(tmp_path, "test.jpg")
        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        assert plugin.describe_images is False

    def test_set_resource_lock(self, tmp_path):
        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        mock_lock = object()
        plugin.set_resource_lock(mock_lock)
        assert plugin._resource_lock is mock_lock


# ---------------------------------------------------------------------------
# Tests: Plugin registry integration
# ---------------------------------------------------------------------------

class TestPhotoPluginRegistry:
    def test_photo_album_in_built_in_plugins(self):
        from src.plugins.registry import PluginRegistry
        assert "photo_album" in PluginRegistry.BUILT_IN_PLUGINS

    def test_register_photo_plugin(self, tmp_path):
        from src.plugins.registry import PluginRegistry
        reg = PluginRegistry.__new__(PluginRegistry)
        reg.config_path = tmp_path / "ingestion_plugins.json"
        reg.plugins = {}
        reg.plugin_configs = {}
        reg.tool_policies = {}

        reg.register_plugin_config("my_photos", {
            "plugin_type": "photo_album",
            "enabled": True,
            "config": {"root_path": str(tmp_path)},
        })

        assert "my_photos" in reg.plugins
        assert isinstance(reg.plugins["my_photos"], PhotoAlbumPlugin)


# ---------------------------------------------------------------------------
# Tests: Generator efficiency
# ---------------------------------------------------------------------------

class TestPhotoPluginEfficiency:
    def test_generator_yields_lazily(self, tmp_path):
        for i in range(20):
            _make_test_image(tmp_path, f"img_{i:03d}.jpg")

        plugin = PhotoAlbumPlugin({"root_path": str(tmp_path)})
        gen = plugin.discover_documents()

        import types
        assert isinstance(gen, types.GeneratorType)

        count = sum(1 for _ in gen)
        assert count == 20
