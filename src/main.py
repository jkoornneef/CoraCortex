# src/main.py

from pathlib import Path
import gradio as gr
from src.config import AppConfig, LocaleConfig
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.rag.search import RAGSearch
from src.query.analyzer import QueryAnalyzer
from src.response.generator import ResponseGenerator
from src.llm.model_router import ModelRouter
import chromadb

class PersonalAssistant:
    def __init__(self, config: AppConfig):
        self.config = config
        self.model_router = ModelRouter(config)
        self.doc_processor = GenericDocumentProcessor(config)
        
        # Initialize vector DB
        self.chroma_client = chromadb.PersistentClient(
            path=str(config.vector_db_path)
        )
        self.vector_collection = self.chroma_client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"}
        )
        self.doc_processor.vector_db = self.vector_collection
        
        self.rag_search = RAGSearch(self.vector_collection, 
                                    self.doc_processor.doc_db)
        self.query_analyzer = QueryAnalyzer(self.model_router)
        self.response_generator = ResponseGenerator(self.model_router, self.rag_search)
        
        self.chat_history = []
    
    def chat(self, query: str, history: list) -> str:
        """Main chat entry point"""
        
        # 1. Analyze query intent
        analysis = self.query_analyzer.analyze(query)
        print(f"Query analysis: {analysis}")
        
        # 2. Search documents
        if analysis["search_type"] in ["document_search", "hybrid"]:
            search_results = self.rag_search.search(
                query=query,
                top_k=10
            )
            print(f"Found {len(search_results)} documents")
        else:
            search_results = []
        
        # 3. Generate response
        response = self.response_generator.generate(
            query=query,
            search_results=search_results,
            search_type=analysis["search_type"]
        )
        
        # 4. Store context
        self.chat_history.append({
            "query": query,
            "response": response,
            "analysis": analysis
        })
        
        return response
    
    def process_kb_directory(self, directory: str, source_type: str):
        """Process a directory of documents"""
        self.doc_processor.process_directory(Path(directory), source_type)
    
    def reprocess_file(self, file_path: str, source_type: str):
        """Reprocess a single file"""
        self.doc_processor.reprocess_document(Path(file_path), source_type)

# Initialize
config = AppConfig()
config.kb_root = Path("./kb")
config.data_root = Path("./data")

assistant = PersonalAssistant(config)

# Process OneNote exports (one-time or batch)
# assistant.process_kb_directory("./kb/onenote", "onenote")

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# Personal Knowledge Assistant")
    
    with gr.Tabs():
        # Chat tab
        with gr.Tab("Chat"):
            chatbot = gr.ChatInterface(
                assistant.chat,
                examples=[
                    "When did we visit Aruba?",
                    "How much was the drill at Costco?",
                    "Tracking number for the book order?",
                    "What's the weather in Toronto right now?"
                ],
                title="Ask me anything about your personal knowledge or the web"
            )
        
        # Knowledge base management
        with gr.Tab("Knowledge Base"):
            gr.Markdown("## Process Documents")
            
            with gr.Row():
                kb_dir = gr.Textbox(label="Directory path", value="./kb/onenote")
                source_type = gr.Dropdown(
                    choices=["onenote", "obsidian", "google_docs", "pdf", "mixed"],
                    value="onenote",
                    label="Source Type"
                )
                process_btn = gr.Button("Process Directory")
            
            output = gr.Textbox(label="Status")
            
            def process_docs(directory, source_type):
                try:
                    assistant.process_kb_directory(directory, source_type)
                    return f"✓ Processed {directory}"
                except Exception as e:
                    return f"✗ Error: {str(e)}"
            
            process_btn.click(process_docs, 
                            inputs=[kb_dir, source_type],
                            outputs=output)

if __name__ == "__main__":
    demo.launch(share=False)

    