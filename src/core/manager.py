# src/core/manager.py

import hashlib
from pathlib import Path
from src.core.database import FileTrackerDB
from src.core.rag import VectorStore

class PluginManager:
    def __init__(self, config_path="plugins.json"):
        self.config = self.load_json(config_path)
        self.db = Database() # SQLite to track file hashes
        
    def rescan(self, source_id):
        source_cfg = self.config['data_sources'].get(source_id)
        # 1. Instantiate the Source Plugin (e.g., OneNoteSource)
        source_plugin = plugin_factory.get_source(source_cfg)
        
        # 2. Get list of files from source
        current_files = source_plugin.list_files() 
        
        # 3. Compare with DB
        for file_info in current_files:
            status = self.db.get_file_status(file_info.path, file_info.hash)
            
            if status == "NEW" or status == "CHANGED":
                # Find the right Category 2 Handler
                handler = handler_factory.get_handler(file_info.extension)
                
                # Extract text/data
                processed_data = handler.process(file_info.path)
                
                # Combine with Source-specific metadata (Notebook name, etc.)
                final_metadata = {**processed_data.meta, **file_info.source_meta}
                
                # Update RAG and Hash DB
                self.vector_store.upsert(processed_data.text, final_metadata)
                self.db.update_file_hash(file_info)

    def get_active_skills(self):
        """Returns tool definitions for the LLM based on plugins.json"""
        return [skill for skill in self.config['skills'] if skill.enabled]


class RescanEngine:
    def __init__(self):
        self.db = FileTrackerDB()
        self.vector_store = VectorStore()

    def run_rescan(self, source_id, source_config):
        plugin_type = source_config['plugin_type']
        path = Path(source_config['config']['path'])
        
        # 1. Get the list of files from this source
        # In a generic folder source, this is just rglob('*')
        # In OneNote, it might ignore the /resources/ folder
        files = list(path.rglob("*.md")) + list(path.rglob("*.pdf")) 

        for file_path in files:
            file_hash = self._generate_hash(file_path)
            status = self.db.check_status(file_path, file_hash)

            if status in ["NEW", "CHANGED"]:
                print(f"[{status}] Processing: {file_path.name}")
                
                # 2. Assign the right Handler (Category 2)
                handler = self._get_handler(file_path, plugin_type)
                
                # 3. Extract Text and Metadata
                # Here we pass the file to the handler
                # For OneNote, it will strip the HTML and keep the Table data
                content, metadata = handler.process(file_path)

                # 4. Inject Source Metadata (Notebook/Section)
                # This pulls from the folder hierarchy as you requested
                metadata.update(self._get_path_metadata(file_path, path))
                metadata['source_id'] = source_id

                # 5. Update RAG & DB
                self.vector_store.upsert(content, metadata)
                self.db.update_record(file_path, file_hash, source_id)

    def _generate_hash(self, path):
        return hashlib.md5(open(path, 'rb').read()).hexdigest()

    def _get_handler(self, path, source_type):
        # If it's a OneNote source and ends in .md, use the OneNoteHandler
        if source_type == "onenote" and path.suffix == ".md":
            from src.plugins.handlers.onenote_handler import OneNoteHandler
            return OneNoteHandler()
        # Fallback to generic handlers
        return GenericHandler()

    def _get_path_metadata(self, file_path, root_path):
        """Extracts Notebook/Section from path hierarchy"""
        relative = file_path.relative_to(root_path)
        # parts: ('md', 'Cruise 2026-v1', 'Cruise 2026', 'Section', 'Page.md')
        parts = relative.parts
        return {
            "notebook": parts[2] if len(parts) > 2 else "Unknown",
            "section": parts[3] if len(parts) > 3 else "General"
        }