# src/ingestion/html_processor.py

import re
from typing import Optional
from bs4 import BeautifulSoup
import pandas as pd

class HTMLTableProcessor:
    """Convert HTML tables to structured format"""
    
    def extract_and_clean_tables(self, html_content: str) -> tuple[str, list[dict]]:
        """
        Returns:
        - cleaned_text: HTML stripped, tables converted to markdown
        - structured_tables: List of extracted tables as dicts
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        tables = soup.find_all('table')
        structured_tables = []
        
        for table in tables:
            try:
                df = pd.read_html(str(table))[0]
                structured_tables.append(df.to_dict('records'))
            except:
                pass  # Nested/malformed table
        
        # Convert to markdown
        for table in tables:
            self._table_to_markdown(table)
        
        cleaned = soup.get_text(separator='\n', strip=True)
        return cleaned, structured_tables
    
    def _table_to_markdown(self, table) -> str:
        """Convert HTML table to markdown table"""
        try:
            df = pd.read_html(str(table))[0]
            markdown = df.to_markdown(index=False)
            table.replace_with(f"\n{markdown}\n")
        except:
            pass
    
    def extract_booking_info(self, html_content: str) -> dict:
        """
        Intelligently extract structured booking data
        For your cruise example, returns:
        {
            "total_cost": {"amount": 1308.00, "currency": "USD"},
            "breakdown": {
                "cruise_charges": 1308.00,
                "cruise_fare": 908.00,
                "fees": 241.70,
                "taxes": 158.30,
                "onboard_credit": 50.00
            },
            "payments": 100.00
        }
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Find all tables
        data = {
            "totals": {},
            "charges": {},
            "payments": {}
        }
        
        # Extract currency
        currency_pattern = r'\$\d+\.\d+\s+([A-Z]{3})'
        currency_matches = re.findall(currency_pattern, html_content)
        currency = currency_matches[0] if currency_matches else "USD"
        
        # Parse each table
        for table in soup.find_all('table'):
            df = pd.read_html(str(table))[0]
            
            for _, row in df.iterrows():
                # Extract amounts from cells
                for col_idx, cell in enumerate(row):
                    cell_str = str(cell)
                    amount = self._extract_currency_amount(cell_str)
                    
                    if amount:
                        label = str(row.iloc[0]).strip()
                        data["charges"][label] = {
                            "amount": amount,
                            "currency": currency
                        }
        
        return data
    
    def _extract_currency_amount(self, text: str) -> Optional[float]:
        """Extract $X.XX from text"""
        match = re.search(r'\$?([\d,]+\.\d{2})', text)
        if match:
            return float(match.group(1).replace(',', ''))
        return None