# src/plugins/skills/web_search.py

class WebSearchSkill:
    """The 'Skill' to search the web."""
    name = "search_the_web"
    description = "Search the web for current events or local info."
    
    def execute(self, query):
        # Load locale
        locale = load_config()['locale']
        # Modify query: "McDonalds Specials" -> "McDonalds Specials Toronto Ontario Canada"
        localized_query = f"{query} {locale['city']} {locale['province']}"
        # Execute search...
    