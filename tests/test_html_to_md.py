"""Tests for the generic HTML→Markdown converter."""

from src.ingestion.html_to_md import html_to_markdown


class TestHeadings:
    def test_h1(self):
        assert "# Hello" in html_to_markdown("<h1>Hello</h1>")

    def test_h2(self):
        assert "## World" in html_to_markdown("<h2>World</h2>")

    def test_h6(self):
        assert "###### Deep" in html_to_markdown("<h6>Deep</h6>")

    def test_heading_with_inline_content(self):
        result = html_to_markdown("<h3>My <strong>Title</strong></h3>")
        assert "My **Title**" in result


class TestInlineFormatting:
    def test_bold_strong(self):
        result = html_to_markdown("<p>This is <strong>bold</strong> text.</p>")
        assert "**bold**" in result

    def test_bold_b(self):
        result = html_to_markdown("<p>This is <b>bold</b> text.</p>")
        assert "**bold**" in result

    def test_italic_em(self):
        result = html_to_markdown("<p>This is <em>italic</em> text.</p>")
        assert "*italic*" in result

    def test_italic_i(self):
        result = html_to_markdown("<p>This is <i>italic</i> text.</p>")
        assert "*italic*" in result

    def test_inline_code(self):
        result = html_to_markdown("<p>Use <code>print()</code> here.</p>")
        assert "`print()`" in result

    def test_bold_inside_italic(self):
        result = html_to_markdown("<p><em><strong>nested</strong></em></p>")
        assert "**" in result and "*" in result


class TestLinks:
    def test_link(self):
        result = html_to_markdown('<a href="https://example.com">Click</a>')
        assert "[Click](https://example.com)" in result

    def test_link_no_href(self):
        result = html_to_markdown("<a>Orphan link</a>")
        assert "Orphan link" in result
        assert "[" not in result  # no markdown link syntax


class TestImages:
    def test_image(self):
        result = html_to_markdown('<img src="pic.png" alt="Photo" />')
        assert "![Photo](pic.png)" in result

    def test_image_no_alt(self):
        result = html_to_markdown('<img src="pic.png" />')
        assert "![](pic.png)" in result

    def test_image_no_src(self):
        result = html_to_markdown('<img alt="broken" />')
        assert result.strip() == ""


class TestTables:
    def test_simple_table(self):
        html = """
        <table>
          <tr><th>Name</th><th>Age</th></tr>
          <tr><td>Alice</td><td>30</td></tr>
          <tr><td>Bob</td><td>25</td></tr>
        </table>
        """
        result = html_to_markdown(html)
        assert "Name" in result
        assert "Alice" in result
        assert "Bob" in result
        # Should contain markdown table pipe characters
        assert "|" in result

    def test_empty_table(self):
        result = html_to_markdown("<table></table>")
        # Should not crash; may be empty or contain no useful content
        assert isinstance(result, str)


class TestLists:
    def test_unordered_list(self):
        html = "<ul><li>Apple</li><li>Banana</li><li>Cherry</li></ul>"
        result = html_to_markdown(html)
        assert "- Apple" in result
        assert "- Banana" in result
        assert "- Cherry" in result

    def test_ordered_list(self):
        html = "<ol><li>First</li><li>Second</li><li>Third</li></ol>"
        result = html_to_markdown(html)
        assert "1. First" in result
        assert "2. Second" in result
        assert "3. Third" in result


class TestBlockElements:
    def test_paragraph(self):
        result = html_to_markdown("<p>Hello world.</p>")
        assert "Hello world." in result

    def test_line_break(self):
        result = html_to_markdown("<p>Line one<br>Line two</p>")
        assert "Line one" in result
        assert "Line two" in result

    def test_horizontal_rule(self):
        result = html_to_markdown("<hr>")
        assert "---" in result

    def test_div_passthrough(self):
        result = html_to_markdown("<div>Content inside div</div>")
        assert "Content inside div" in result


class TestEdgeCases:
    def test_empty_input(self):
        assert html_to_markdown("") == ""
        assert html_to_markdown("   ") == ""
        assert html_to_markdown(None) == ""  # type: ignore[arg-type]

    def test_plain_text_no_tags(self):
        result = html_to_markdown("Just plain text, no HTML.")
        assert "Just plain text, no HTML." in result

    def test_nested_structure(self):
        html = """
        <div>
          <h2>Title</h2>
          <p>A paragraph with <strong>bold</strong> and <em>italic</em>.</p>
          <ul>
            <li>Item 1</li>
            <li>Item 2</li>
          </ul>
        </div>
        """
        result = html_to_markdown(html)
        assert "## Title" in result
        assert "**bold**" in result
        assert "*italic*" in result
        assert "- Item 1" in result
        assert "- Item 2" in result

    def test_no_excessive_blank_lines(self):
        html = "<p>A</p><p>B</p><p>C</p>"
        result = html_to_markdown(html)
        # Should not have 3+ consecutive newlines
        assert "\n\n\n" not in result

    def test_whitespace_collapsed(self):
        html = "<p>Hello    with    spaces</p>"
        result = html_to_markdown(html)
        assert "Hello with spaces" in result
