# src/core/registry.py

class PluginRegistry:
    def __init__(self):
        # Category 1: Source Connectors
        self.sources = {}       # { "onenote": OneNoteSource, "folder": LocalFolder }
        
        # Category 2: Document Handlers
        self.handlers = {}      # { ".pdf": PDFHandler, ".html": HTMLHandler, ".xlsx": ExcelHandler }
        
        # Category 3: Active Integrations
        self.integrations = {}  # { "imap": EmailIntegration, "gspace": GoogleIntegration }
        
        # Category 4: Skills (Tool Calling)
        self.skills = {}        # { "search_web": WebSearchSkill, "turn_light_on": IoT_Skill }

    def register_handler(self, extensions: list[str], handler_class):
        for ext in extensions:
            self.handlers[ext.lower()] = handler_class

            