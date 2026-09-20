from playwright.sync_api import sync_playwright
import time

def search_with_browser(query):
    """Use real browser to bypass CAPTCHA"""
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(
            user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        )
        
        try:
            page.goto(f"https://duckduckgo.com/?q={query}")
            page.wait_for_selector(".result__a", timeout=10000)
            
            results = []
            for elem in page.query_selector_all(".result__a")[:5]:
                results.append(elem.text_content())
            
            return results
        
        finally:
            browser.close()

results = search_with_browser("python programming")
for r in results:
    print(f"- {r}")