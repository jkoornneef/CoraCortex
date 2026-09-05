# src/main.py

from pathlib import Path
import json
import gradio as gr
from src.config import AppConfig, LocaleConfig
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.rag.search import RAGSearch
from src.query.analyzer import QueryAnalyzer
from src.response.generator import ResponseGenerator
from src.llm.model_router import ModelRouter
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore
from src.scheduler import TaskScheduler
from src.tasks import TaskStore
from src.wiki import WikiStore
import chromadb

class PersonalAssistant:
    def __init__(self, config: AppConfig):
        self.config = config
        self.wiki_store = WikiStore(config.wiki_root)
        self.wiki_store.initialize()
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
        self.conversation_store = ConversationStore(config.conversation_db_path)
        self.conversation_service = ConversationService(self.conversation_store, self._answer)
        self.web_chat = WebChatAdapter(self.conversation_service, profile_id="owner")
        self.task_store = TaskStore(config.task_root)
        self.task_store.register_handler("rescan-directory", self._run_rescan_task)
        self.task_scheduler = TaskScheduler(self.task_store)
        self.chat_history = []
        self.last_grounded_interaction = None
    
    def chat(self, query: str, history: list) -> str:
        """Main chat entry point"""
        response = self._answer(query, history or [])
        self.chat_history.append({"query": query, "response": response})
        return response

    def handle_web_message(self, payload: dict) -> dict:
        """Handle a normalized web request through durable conversation state."""
        return self.web_chat.handle(payload)

    def _answer(self, query: str, history: list[dict[str, str]] | None = None) -> str:
        # 1. Analyze query intent
        analysis = self.query_analyzer.analyze(query)
        print(f"Query analysis: {analysis}")
        
        # 2. Search documents
        if analysis["search_type"] in ["document_search", "hybrid"]:
            evidence = self.rag_search.search_with_wiki(
                query=query,
                top_k=10,
                wiki_store=self.wiki_store,
            )
            search_results = evidence.rag + evidence.wiki
            print(f"Found {len(evidence.rag)} documents and {len(evidence.wiki)} wiki pages")
        else:
            search_results = []
        
        # 3. Generate response
        response = self.response_generator.generate(
            query=query,
            search_results=search_results,
            search_type=analysis["search_type"],
            history=history or [],
            execution_plan=analysis,
        )

        self.last_grounded_interaction = {
            "query": query,
            "answer": response,
            "evidence": search_results,
        }
        if self.config.auto_wiki_write and search_results:
            try:
                proposal = self.response_generator.propose_wiki_write(
                    query, response, search_results
                )
                self.response_generator.persist_wiki_proposal(self.wiki_store, proposal)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                print(f"Automatic wiki write skipped: {exc}")
        
        return response

    def promote_last_to_wiki(self) -> str:
        """Save the latest grounded answer as a validated wiki page."""
        if not self.last_grounded_interaction:
            return "No grounded answer is available to save."

        interaction = self.last_grounded_interaction
        try:
            proposal = self.response_generator.propose_wiki_write(
                interaction["query"], interaction["answer"], interaction["evidence"]
            )
            page = self.response_generator.persist_wiki_proposal(self.wiki_store, proposal)
            return f"Saved wiki page: {page.relative_path}"
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return f"Wiki save failed: {exc}"

    def close(self) -> None:
        self.task_scheduler.shutdown()
        self.conversation_store.close()
        self.doc_processor.close()

    def start_scheduler(self) -> None:
        """Start scheduled tasks after application setup is complete."""
        self.task_scheduler.start()

    def sync_scheduler(self):
        """Synchronize task files with APScheduler without starting it."""
        return self.task_scheduler.sync()

    def _run_rescan_task(self, parameters: dict):
        directory = Path(parameters["directory"])
        source_type = parameters.get("source_type", "local")
        return self.doc_processor.sync_directory(directory, source_type)
    
    def process_kb_directory(self, directory: str, source_type: str):
        """Process a directory of documents"""
        self.doc_processor.process_directory(Path(directory), source_type)
    
    def reprocess_file(self, file_path: str, source_type: str):
        """Reprocess a single file"""
        self.doc_processor.reprocess_document(Path(file_path), source_type)

# Initialize
config = AppConfig.from_file("src/config/app.yaml")
config.ensure_directories()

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
            save_wiki_btn = gr.Button("Save Last Answer to Wiki")
            wiki_status = gr.Textbox(label="Wiki status", interactive=False)
            save_wiki_btn.click(
                assistant.promote_last_to_wiki,
                outputs=wiki_status,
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
    try:
        demo.launch(share=False)
    except KeyboardInterrupt:
        print("\nCoraCortex shutdown requested.")
    finally:
        assistant.close()

    