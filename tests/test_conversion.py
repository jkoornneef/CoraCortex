"""Tests for the centralized conversion multiplexer."""

import pytest

from src.ingestion.conversion import (
    ContentType,
    ConversionError,
    ConversionRegistry,
    convert,
    registry,
    register_defaults,
)

# Ensure built-in handlers are registered for all tests
register_defaults()


# ---------------------------------------------------------------------------
# ContentType enum
# ---------------------------------------------------------------------------

class TestContentType:
    def test_string_values(self):
        assert ContentType.HTML == "html"
        assert ContentType.MARKDOWN == "markdown"
        assert ContentType.PDF == "pdf"
        assert ContentType.TEXT == "text"
        assert ContentType.IMAGE == "image"

    def test_serializable(self):
        assert str(ContentType.HTML) == "ContentType.HTML"
        assert ContentType.HTML.value == "html"

    def test_from_value(self):
        assert ContentType("html") is ContentType.HTML
        assert ContentType("markdown") is ContentType.MARKDOWN


# ---------------------------------------------------------------------------
# ConversionRegistry
# ---------------------------------------------------------------------------

class TestConversionRegistry:
    def test_register_and_get(self):
        reg = ConversionRegistry()
        handler = lambda data: data.upper()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, handler, name="test")
        found = reg.get(ContentType.HTML, ContentType.MARKDOWN)
        assert found is handler
        assert found("hello") == "HELLO"

    def test_get_returns_none_when_not_registered(self):
        reg = ConversionRegistry()
        assert reg.get(ContentType.PDF, ContentType.MARKDOWN) is None

    def test_first_enabled_wins(self):
        reg = ConversionRegistry()
        first = lambda data: f"first:{data}"
        second = lambda data: f"second:{data}"
        reg.register(ContentType.HTML, ContentType.MARKDOWN, first, name="a")
        reg.register(ContentType.HTML, ContentType.MARKDOWN, second, name="b")
        assert reg.get(ContentType.HTML, ContentType.MARKDOWN) is first

    def test_disabled_handler_skipped(self):
        reg = ConversionRegistry()
        first = lambda data: f"first:{data}"
        second = lambda data: f"second:{data}"
        reg.register(ContentType.HTML, ContentType.MARKDOWN, first, name="a", enabled=False)
        reg.register(ContentType.HTML, ContentType.MARKDOWN, second, name="b")
        assert reg.get(ContentType.HTML, ContentType.MARKDOWN) is second

    def test_all_disabled_returns_none(self):
        reg = ConversionRegistry()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: d, enabled=False)
        assert reg.get(ContentType.HTML, ContentType.MARKDOWN) is None

    def test_has(self):
        reg = ConversionRegistry()
        assert not reg.has(ContentType.HTML, ContentType.MARKDOWN)
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: d)
        assert reg.has(ContentType.HTML, ContentType.MARKDOWN)

    def test_list_handlers_unfiltered(self):
        reg = ConversionRegistry()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: d, name="a")
        reg.register(ContentType.PDF, ContentType.TEXT, lambda d: d, name="b")
        assert len(reg.list_handlers()) == 2

    def test_list_handlers_filtered_by_input(self):
        reg = ConversionRegistry()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: d, name="a")
        reg.register(ContentType.PDF, ContentType.TEXT, lambda d: d, name="b")
        html_handlers = reg.list_handlers(input_type=ContentType.HTML)
        assert len(html_handlers) == 1
        assert html_handlers[0].name == "a"

    def test_list_handlers_filtered_by_output(self):
        reg = ConversionRegistry()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: d, name="a")
        reg.register(ContentType.PDF, ContentType.MARKDOWN, lambda d: d, name="b")
        md_handlers = reg.list_handlers(output_type=ContentType.MARKDOWN)
        assert len(md_handlers) == 2

    def test_different_directions_are_independent(self):
        reg = ConversionRegistry()
        reg.register(ContentType.HTML, ContentType.MARKDOWN, lambda d: f"h2m:{d}")
        reg.register(ContentType.MARKDOWN, ContentType.HTML, lambda d: f"m2h:{d}")
        assert reg.get(ContentType.HTML, ContentType.MARKDOWN)("x") == "h2m:x"
        assert reg.get(ContentType.MARKDOWN, ContentType.HTML)("x") == "m2h:x"


# ---------------------------------------------------------------------------
# Global registry (pre-registered handlers)
# ---------------------------------------------------------------------------

class TestGlobalRegistry:
    def test_html_to_md_registered(self):
        """The html_to_markdown handler should be registered at import time."""
        assert registry.has(ContentType.HTML, ContentType.MARKDOWN)

    def test_html_to_md_converts(self):
        html = "<h1>Hello</h1><p>World</p>"
        result = convert(ContentType.HTML, ContentType.MARKDOWN, html)
        assert "# Hello" in result
        assert "World" in result

    def test_identity_conversion(self):
        """Converting a type to itself should be a no-op."""
        result = convert(ContentType.HTML, ContentType.HTML, "<p>unchanged</p>")
        assert result == "<p>unchanged</p>"


# ---------------------------------------------------------------------------
# convert() dispatch function
# ---------------------------------------------------------------------------

class TestConvert:
    def test_raises_when_no_handler(self):
        with pytest.raises(ConversionError, match="No registered conversion"):
            convert(ContentType.VIDEO, ContentType.MARKDOWN, "data")

    def test_error_message_lists_available(self):
        with pytest.raises(ConversionError, match="html→markdown"):
            convert(ContentType.VIDEO, ContentType.MARKDOWN, "data")

    def test_dispatches_to_handler(self):
        reg = ConversionRegistry()
        reg.register(ContentType.TEXT, ContentType.HTML, lambda d: f"<p>{d}</p>")
        # Use the global registry which has HTML→MD; we just test the function
        # dispatches correctly by using the already-registered handler
        result = convert(ContentType.HTML, ContentType.MARKDOWN, "<b>hi</b>")
        assert "hi" in result

    def test_registered_handler_isolation(self):
        """Custom registrations on a fresh registry don't leak."""
        reg = ConversionRegistry()
        reg.register(ContentType.VIDEO, ContentType.TEXT, lambda d: f"video:{d}")
        # The global registry should not have VIDEO→TEXT
        assert not registry.has(ContentType.VIDEO, ContentType.TEXT)


# ---------------------------------------------------------------------------
# Integration: html_to_markdown through the multiplexer
# ---------------------------------------------------------------------------

class TestHtmlToMdIntegration:
    def test_heading_through_multiplexer(self):
        result = convert(ContentType.HTML, ContentType.MARKDOWN, "<h2>Title</h2>")
        assert "## Title" in result

    def test_table_through_multiplexer(self):
        html = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        result = convert(ContentType.HTML, ContentType.MARKDOWN, html)
        assert "A" in result
        assert "1" in result

    def test_bold_italic_through_multiplexer(self):
        html = "<p><strong>bold</strong> and <em>italic</em></p>"
        result = convert(ContentType.HTML, ContentType.MARKDOWN, html)
        assert "**bold**" in result
        assert "*italic*" in result

    def test_list_through_multiplexer(self):
        html = "<ul><li>One</li><li>Two</li></ul>"
        result = convert(ContentType.HTML, ContentType.MARKDOWN, html)
        assert "- One" in result
        assert "- Two" in result

    def test_empty_input(self):
        result = convert(ContentType.HTML, ContentType.MARKDOWN, "")
        assert result == ""


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------

class TestConversionConfigLoading:
    def test_appconfig_has_conversions_field(self):
        from src.config import AppConfig
        config = AppConfig()
        assert config.conversions is not None
        assert isinstance(config.conversions, dict)

    def test_appconfig_has_plugin_defaults_field(self):
        from src.config import AppConfig
        config = AppConfig()
        assert config.plugin_defaults is not None
        assert isinstance(config.plugin_defaults, dict)

    def test_from_file_loads_conversions(self, tmp_path):
        from src.config import AppConfig
        yaml_content = """
conversions:
  html_to_md:
    input: "html"
    output: "markdown"
    enabled: true
  pdf_to_md:
    input: "pdf"
    output: "markdown"
    enabled: false
"""
        config_file = tmp_path / "app.yaml"
        config_file.write_text(yaml_content)
        config = AppConfig.from_file(str(config_file))
        assert "html_to_md" in config.conversions
        assert config.conversions["html_to_md"].input_type == "html"
        assert config.conversions["html_to_md"].output_type == "markdown"
        assert config.conversions["html_to_md"].enabled is True
        assert config.conversions["pdf_to_md"].enabled is False

    def test_from_file_loads_plugin_defaults(self, tmp_path):
        from src.config import AppConfig
        yaml_content = """
plugins:
  onenote:
    clean_html: false
    extract_path_metadata: false
  pdf:
    ocr_enabled: true
"""
        config_file = tmp_path / "app.yaml"
        config_file.write_text(yaml_content)
        config = AppConfig.from_file(str(config_file))
        assert "onenote" in config.plugin_defaults
        assert config.plugin_defaults["onenote"].clean_html is False
        assert config.plugin_defaults["pdf"].ocr_enabled is True

    def test_resolve_config_path_project_root(self, tmp_path, monkeypatch):
        from src.config import _resolve_config_path
        monkeypatch.chdir(tmp_path)
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "app.yaml").write_text("app: {}")
        result = _resolve_config_path()
        assert result is not None
        assert result.name == "app.yaml"

    def test_resolve_config_path_explicit(self, tmp_path):
        from src.config import _resolve_config_path
        config_file = tmp_path / "custom.yaml"
        config_file.write_text("app: {}")
        result = _resolve_config_path(str(config_file))
        assert result == config_file

    def test_resolve_config_path_not_found(self, tmp_path, monkeypatch):
        from src.config import _resolve_config_path
        monkeypatch.chdir(tmp_path)
        result = _resolve_config_path()
        assert result is None
