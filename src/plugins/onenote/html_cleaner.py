# src/plugins/onenote/html_cleaner.py

import re
from bs4 import BeautifulSoup
import pandas as pd

class OneNoteHTMLCleaner:
    """
    Clean and normalize OneNote-exported markdown.
    
    OneNote exports often contain:
    - Raw HTML tables
    - Style attributes
    - Excessive whitespace
    - Embedded images as img tags
    """
    
    def clean(self, markdown: str) -> str:
        """
        Master cleaning pipeline.
        """
        
        # 1. Clean embedded HTML tables
        markdown = self._clean_tables(markdown)
        
        # 2. Clean style attributes
        markdown = self._remove_html_styles(markdown)
        
        # 3. Normalize whitespace
        markdown = self._normalize_whitespace(markdown)
        
        # 4. Clean image references (convert to markdown)
        markdown = self._convert_images_to_markdown(markdown)
        
        return markdown
    
    def _clean_tables(self, text: str) -> str:
        """
        Convert HTML tables to markdown tables.
        
        Example input:
        <table>
          <tr><th>Header 1</th><th>Header 2</th></tr>
          <tr><td>Cell 1</td><td>Cell 2</td></tr>
        </table>
        
        Output:
        | Header 1 | Header 2 |
        |----------|----------|
        | Cell 1   | Cell 2   |
        """
        
        soup = BeautifulSoup(text, 'html.parser')
        tables = soup.find_all('table')
        
        for table in tables:
            try:
                df = pd.read_html(str(table))[0]
                markdown_table = df.to_markdown(index=False)
                # Replace table with markdown version
                table.replace_with(f"\n{markdown_table}\n")
            except Exception as e:
                print(f"Warning: Could not parse table: {e}")
                # If parsing fails, just remove the table
                table.replace_with("\n")
        
        return str(soup)
    
    def _remove_html_styles(self, text: str) -> str:
        """
        Remove inline style attributes that add noise.
        
        <span style='color:#052044'><strong>Total</strong></span>
        becomes:
        **Total**
        """
        
        # Remove all style= attributes
        text = re.sub(r'\s+style="[^"]*"', '', text)
        text = re.sub(r"\s+style='[^']*'", '', text)
        
        # Remove other noise attributes (except href in links)
        text = re.sub(r'\s+(?!href=)[a-z-]+="[^"]*"', '', text)
        
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """Collapse excessive whitespace"""
        
        # Multiple blank lines -> two blank lines
        text = re.sub(r'\n\n\n+', '\n\n', text)
        
        # Multiple spaces -> single space
        text = re.sub(r' +', ' ', text)
        
        # Whitespace at start/end of lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text
    
    def _convert_images_to_markdown(self, text: str) -> str:
        """
        Convert HTML img tags to markdown image syntax.
        
        <img src="../../resources/abc123.png" alt="image1" />
        becomes:
        ![image1](../../resources/abc123.png)
        """
        
        img_pattern = r'<img\s+src="([^"]+)"\s+alt="([^"]*)"[^>]*/?>'
        text = re.sub(img_pattern, r'![\2](\1)', text)
        
        return text