# src/core/ingestion.py

class IngestionEngine:
    def __init__(self, registry):
        self.registry = registry

    def refresh_source(self, source_instance_id: str):
        source = self.registry.sources[source_instance_id]
        
        for item in source.discover():
            # item.path might be "trip_itinerary.pdf"
            ext = item.path.suffix.lower()
            
            # Find the right Document Handler (Category 2)
            handler = self.registry.handlers.get(ext, self.registry.handlers['default'])
            
            # Process the data
            processed_data = handler.handle(item)
            
            # Add Source-specific metadata (e.g., OneNote Notebook/Section)
            metadata = {**processed_data.metadata, **item.source_metadata}
            
            # Save to RAG
            self.save_to_vector_db(processed_data.text, metadata)

            