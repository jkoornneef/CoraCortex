# src/plugins/handlers/onenote_handler.py
from bs4 import BeautifulSoup
import pandas as pd

class OneNoteHandler:
    def process(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            raw_content = f.read()

        # OneNote MD usually wraps pasted web content in HTML tags
        soup = BeautifulSoup(raw_content, 'html.parser')

        # 1. Handle Tables (Convert them to readable Markdown/Text)
        for table in soup.find_all('table'):
            try:
                # Use pandas to turn the messy HTML table into a clean string
                df = pd.read_html(str(table))[0]
                table.replace_with(df.to_string())
            except:
                continue

        # 2. Strip noise (the <span> and <style> tags you mentioned)
        # BeautifulSoup's get_text() handles this beautifully
        clean_text = soup.get_text(separator="\n")

        # 3. Final cleanup of whitespace
        lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
        
        return "\n".join(lines), {"format": "onenote_cleaned"}
    