# src/plugins/handlers/html_handler.py

class HtmlHandler:
    """Specialized in stripping HTML and handling tables."""
    def handle(self, item):
        # Use BeautifulSoup/Pandas logic here
        # Strip tags but keep table structure
        return ProcessedResult(text=cleaned_text, metadata={"type": "structured_html"})

    