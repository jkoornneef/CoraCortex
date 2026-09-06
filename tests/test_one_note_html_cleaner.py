"""Tests for the refactored OneNote HTML cleaner."""

from src.plugins.onenote.html_cleaner import OneNoteHTMLCleaner


class TestOneNoteHTMLCleaner:
    def setup_method(self):
        self.cleaner = OneNoteHTMLCleaner()

    def test_plain_markdown_passthrough(self):
        md = "# Heading\n\nSome text here."
        result = self.cleaner.clean(md)
        assert "# Heading" in result
        assert "Some text here." in result

    def test_embedded_table_converted(self):
        md = """# My Page

Some text before.

<table>
  <tr><th>Name</th><th>Value</th></tr>
  <tr><td>Alpha</td><td>100</td></tr>
</table>

Some text after."""

        result = self.cleaner.clean(md)
        assert "Alpha" in result
        assert "100" in result
        # Original HTML tags should be gone
        assert "<table>" not in result
        assert "</table>" not in result

    def test_styled_span_cleaned(self):
        md = '<span style="color:red;font-size:14px">Important</span>'
        result = self.cleaner.clean(md)
        assert "Important" in result
        assert "style=" not in result

    def test_image_converted(self):
        md = 'See image: <img src="../../resources/abc.png" alt="photo" />'
        result = self.cleaner.clean(md)
        assert "![photo](../../resources/abc.png)" in result
        assert "<img" not in result

    def test_whitespace_normalized(self):
        md = "# Title\n\n\n\n\n\n\nSome text."
        result = self.cleaner.clean(md)
        assert "\n\n\n" not in result

    def test_mixed_content(self):
        md = """# Trip to Aruba

We visited in February 2026.

<table>
  <tr><th>Expense</th><th>Amount</th></tr>
  <tr><td>Flight</td><td>$450</td></tr>
  <tr><td>Hotel</td><td>$800</td></tr>
</table>

The total was **$1250**."""

        result = self.cleaner.clean(md)
        assert "# Trip to Aruba" in result
        assert "Flight" in result
        assert "450" in result
        assert "**$1250**" in result
        assert "<table>" not in result

    def test_br_converted(self):
        md = "Line one<br>Line two"
        result = self.cleaner.clean(md)
        assert "Line one" in result
        assert "Line two" in result
        assert "<br" not in result

    def test_span_with_style_and_content(self):
        md = '<span style="font-weight:bold">Revenue</span>'
        result = self.cleaner.clean(md)
        assert "Revenue" in result
        assert "style=" not in result
        assert "<span" not in result
