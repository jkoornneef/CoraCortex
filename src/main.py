# src/main.py

from pathlib import Path
import json
import logging
import gradio as gr
from src.banner import print_startup_banner, print_shutdown_banner
from src.config import AppConfig, LocaleConfig
from src.logging_config import setup_logging
from src.core.registry import AppRegistry
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.rag.search import RAGSearch
from src.query.analyzer import QueryAnalyzer
from src.response.generator import ResponseGenerator
from src.llm.model_router import ModelRouter
from src.channels.web import WebChatAdapter
from src.channels.email import EmailAdapter
from src.channels.email_idle import EmailIdleService
from src.mail.operations import EmailOperations
from src.conversation import ConversationService, ConversationStore
from src.scheduler import TaskScheduler
from src.tasks import TaskStore
from src.wiki import WikiStore
from src.knowledge_sources import KnowledgeSourceStore
from src.plugins.skills.web_search import WebSearchSkill
from src.plugins.skills.email_ops import EmailOpsSkill
from src.ingestion.conversion import register_defaults as register_conversions
from src.llm.resource_lock import ResourceLock, ResourceLockConfig
import chromadb

logger = logging.getLogger(__name__)

class PersonalAssistant:
    def __init__(self, config: AppConfig):
        self.config = config
        print_startup_banner()
        # Central registry for all extension points
        self.registry = AppRegistry()
        
        # Register built-in conversion handlers (HTML→MD, etc.)
        register_conversions()
        
        self.wiki_store = WikiStore(config.wiki_root)
        self.wiki_store.initialize()
        self.model_router = ModelRouter(config)

        # LLM resource lock — serialises LLM access, user-chat takes priority
        self.llm_lock = ResourceLock(config.resource_lock)
        self.model_router.set_resource_lock(self.llm_lock)

        self.doc_processor = GenericDocumentProcessor(config)
        self.knowledge_sources = KnowledgeSourceStore(
            config.data_root / "knowledge_sources.json"
        )
        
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
        self.conversation_service.set_resource_lock(self.llm_lock)
        self.web_chat = WebChatAdapter(self.conversation_service, profile_id="owner")
        self.registry.register_channel("web", self.web_chat)
        
        # Email channel adapter — ingest account (always present)
        self.email_adapter = EmailAdapter(
            self.conversation_service,
            profile_id="owner",
            config=config.ingest_email,
        )
        self.registry.register_channel("email", self.email_adapter)

        # Email chat adapter — separate account when dual-account mode
        if config.dual_email.is_dual_account:
            self.email_chat_adapter = EmailAdapter(
                self.conversation_service,
                profile_id="owner",
                config=config.chat_email,
            )
            self.registry.register_channel("email_chat", self.email_chat_adapter)
        else:
            self.email_chat_adapter = self.email_adapter  # same account

        # Email IDLE service — ingest account (real-time push with startup catch-up)
        self.email_idle = EmailIdleService(
            config=config.ingest_email,
            on_chat=lambda parsed, raw: self.email_chat_adapter.handle_inbound(parsed),
            cache_path=config.ingest_email.cache_path,
        )

        # Email chat IDLE service — separate account only
        if config.dual_email.is_dual_account:
            self.email_chat_idle = EmailIdleService(
                config=config.chat_email,
                on_chat=lambda parsed, raw: self.email_chat_adapter.handle_inbound(parsed),
                cache_path=config.chat_email.cache_path,
            )
        else:
            self.email_chat_idle = None  # same account — chat is handled by ingest_idle
        
        self.task_store = TaskStore(config.task_root)
        self.task_store.register_handler("rescan-directory", self._run_rescan_task)
        self.task_scheduler = TaskScheduler(self.task_store)
        
        # Web search skill
        self.web_search = WebSearchSkill(
            config={
                "enabled": config.web_search.enabled,
                "engine": config.web_search.engine,
                "engines": config.web_search.engines,
                "locale_aware": config.web_search.locale_aware,
                "max_results": config.web_search.max_results,
                "timeout": config.web_search.timeout,
            },
            locale={
                "city": "",  # city not in LocaleConfig yet; use province/country
                "province": config.locale.province,
                "country": config.locale.country,
            },
        )
        self.registry.register_skill("web_search", self.web_search)
        
        # Email operations skill — LLM tool for read/send/delete/move
        self.email_ops_skill = EmailOpsSkill(config=config.chat_email)
        self.registry.register_skill("email_ops", self.email_ops_skill)
        
        self.chat_history = []
        self.last_grounded_interaction = None
    
    def chat(self, query: str, history: list) -> str:
        """Main chat entry point"""
        response = self._answer(query, history or [])
        self.chat_history.append({"query": query, "response": response})
        return response

    @property
    def email_operations(self) -> EmailOperations:
        """Email operations API using the chat account config."""
        return EmailOperations(self.config.chat_email)

    @property
    def ingest_email_operations(self) -> EmailOperations:
        """Email operations API using the ingest account config."""
        return EmailOperations(self.config.ingest_email)

    def handle_web_message(self, payload: dict) -> dict:
        """Handle a normalized web request through durable conversation state."""
        return self.web_chat.handle(payload)

    def _answer(self, query: str, history: list[dict[str, str]] | None = None) -> str:
        # 1. Analyze query intent
        analysis = self.query_analyzer.analyze(query)
        print(f"Query analysis: {analysis}")
        
        # 2. Search documents
        search_results = []
        if analysis["search_type"] in ["document_search", "hybrid"]:
            evidence = self.rag_search.search_with_wiki(
                query=query,
                top_k=10,
                wiki_store=self.wiki_store,
            )
            search_results = evidence.rag + evidence.wiki
            print(f"Found {len(evidence.rag)} documents and {len(evidence.wiki)} wiki pages")
        
        # 3. Web search if needed
        web_results = None
        if analysis["search_type"] in ["web_search", "hybrid"]:
            if self.web_search.enabled:
                web_response = self.web_search.execute(query)
                web_results = web_response.results
                logger.info("Web search returned %d results", len(web_results))
                print(f"Web search returned {len(web_results)} results")
            else:
                logger.info("Web search requested but disabled in config")
        
        # 4. Generate response
        response = self.response_generator.generate(
            query=query,
            search_results=search_results,
            search_type=analysis["search_type"],
            history=history or [],
            execution_plan=analysis,
            web_results=web_results,
        )

        self.last_grounded_interaction = {
            "query": query,
            "answer": response,
            "evidence": search_results,
        }

        # --- Automatic wiki promotion ---
        # Uses WikiAutoPromoteConfig for confidence gating and filtering.
        # The legacy auto_wiki_write flag is preserved for backward compatibility.
        should_auto_promote = (
            self.config.auto_wiki_write
            or self.config.wiki_auto_promote.enabled
        )
        if should_auto_promote and search_results:
            try:
                proposal = self.response_generator.propose_wiki_write(
                    query, response, search_results
                )
                if self._should_auto_promote(proposal):
                    self.response_generator.persist_wiki_proposal(
                        self.wiki_store, proposal
                    )
                    print(
                        f"Wiki auto-promoted: {proposal.page_type}/{proposal.slug} "
                        f"(confidence={proposal.confidence:.2f})"
                    )
                else:
                    logger.debug(
                        "Wiki proposal skipped: %s/%s (confidence=%.2f)",
                        proposal.page_type,
                        proposal.slug,
                        proposal.confidence,
                    )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.info("Automatic wiki write skipped: %s", exc)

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

    def _should_auto_promote(self, proposal) -> bool:
        """Decide whether a wiki proposal should be auto-promoted.

        Checks the ``WikiAutoPromoteConfig`` for:
        1. Confidence threshold — proposal must meet ``min_confidence``.
        2. Page-type filter — if configured, proposal page_type must be in the list.
        3. Tag filter — if configured, proposal must have at least one matching tag.

        The legacy ``auto_wiki_write`` flag (backward compat) skips these
        filters and promotes unconditionally (any confidence).
        """
        # Legacy flag: unconditional promotion (backward compat)
        if self.config.auto_wiki_write and not self.config.wiki_auto_promote.enabled:
            return True

        cfg = self.config.wiki_auto_promote
        if not cfg.enabled:
            return False

        # Confidence gate
        if proposal.confidence < cfg.min_confidence:
            return False

        # Page-type filter (empty list = allow all)
        if cfg.page_types and proposal.page_type not in cfg.page_types:
            return False

        # Tag filter (empty list = allow all)
        if cfg.tags and not set(proposal.tags) & set(cfg.tags):
            return False

        return True

    def close(self) -> None:
        self.email_idle.stop()
        if self.email_chat_idle:
            self.email_chat_idle.stop()
        self.task_scheduler.shutdown()
        self.llm_lock.shutdown()
        self.conversation_store.close()
        self.doc_processor.close()

    def start_scheduler(self) -> None:
        """Start scheduled tasks after application setup is complete."""
        self.task_scheduler.start()
    
    def start_email_idle(self) -> None:
        """Start email IDLE services with startup catch-up.
        
        Starts the ingest account IDLE service (always) and the chat
        account IDLE service (only in dual-account mode).
        """
        # Start ingest IDLE
        if self.config.ingest_email and self.config.ingest_email.imap_host:
            try:
                self.email_idle.start()
                logger.info("Email ingest IDLE service started")
            except Exception as e:
                logger.warning("Email ingest IDLE failed to start: %s", e)

        # Start chat IDLE (dual-account mode only)
        if self.email_chat_idle and self.config.chat_email and self.config.chat_email.imap_host:
            try:
                self.email_chat_idle.start()
                logger.info("Email chat IDLE service started")
            except Exception as e:
                logger.warning("Email chat IDLE failed to start: %s", e)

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

    def list_knowledge_sources(self):
        rows = []
        for source in self.knowledge_sources.list_sources():
            indexed = len(
                self.doc_processor.doc_db.list_documents_under(
                    source.directory,
                    source.source_type,
                )
            )
            rows.append([source.directory, source.source_type, indexed])
        return rows

    def knowledge_source_choices(self):
        return [source.directory for source in self.knowledge_sources.list_sources()]

    def add_knowledge_source(
        self,
        directory: str,
        source_type: str,
        force_refresh: bool = False,
    ):
        source_dir = Path(directory).expanduser().resolve()
        if not source_dir.is_dir():
            raise ValueError(f"Directory not found: {directory}")

        self.knowledge_sources.add(source_dir, source_type)
        result = self.doc_processor.process_directory(
            source_dir,
            source_type,
            force_refresh=force_refresh,
        )
        return result

    def refresh_knowledge_source(self, directory: str, force_refresh: bool = False):
        source = next(
            (
                item
                for item in self.knowledge_sources.list_sources()
                if item.directory == str(Path(directory).resolve())
            ),
            None,
        )
        if source is None:
            raise ValueError("Select a managed source first.")

        return self.doc_processor.process_directory(
            Path(source.directory),
            source.source_type,
            force_refresh=force_refresh,
        )

    def remove_knowledge_source(self, directory: str):
        source_dir = Path(directory).resolve()
        if not self.knowledge_sources.remove(source_dir):
            raise ValueError("Select a managed source first.")
        return self.doc_processor.remove_directory(source_dir)

# Initialize
config = AppConfig.from_file()
config.ensure_directories()

setup_logging(level=config.logging_level)

assistant = PersonalAssistant(config)

# Process OneNote exports (one-time or batch)
# assistant.process_kb_directory("./kb/onenote", "onenote")

SOURCE_TYPES = ["onenote", "obsidian", "google_docs", "pdf", "mixed"]

# Source type explanations shown in the Knowledge Base tab.
SOURCE_TYPE_HELP = {
    "onenote": (
        "**OneNote:** Use Markdown exported from OneNote with the "
        "[OneNote Markdown Exporter](https://github.com/alxnbl/onenote-md-exporter). "
        "CoraCortex consumes the export's `md/` directory and its notebook, "
        "section, page, and resource structure; it does not consume `.one` files "
        "directly."
    ),
    "obsidian": (
        "**Obsidian:** Select a directory containing the Markdown files from an "
        "Obsidian vault."
    ),
    "google_docs": (
        "**Google Docs:** Select a directory containing documents exported from "
        "Google Docs as supported text or Markdown files."
    ),
    "pdf": (
        "**PDF:** Select a directory containing PDF files. Text is extracted "
        "from each document during processing."
    ),
    "mixed": (
        "**Mixed:** Select a directory containing a combination of supported "
        "document types."
    ),
}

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
            gr.Markdown("## Managed Sources")
            gr.Markdown(
                "Add a folder to index it into your knowledge base. "
                "Registered sources support incremental refresh and removal."
            )

            with gr.Row():
                managed_directory = gr.Textbox(
                    label="Folder",
                    placeholder="./kb/onenote",
                )
                managed_type = gr.Dropdown(
                    choices=SOURCE_TYPES,
                    value="onenote",
                    label="Source Type",
                )
                add_source_btn = gr.Button("Add and Index")

            source_type_help = gr.Markdown(SOURCE_TYPE_HELP["onenote"])

            def update_source_type_help(selected_type):
                return SOURCE_TYPE_HELP.get(selected_type, "Select a source type to see help.")

            managed_type.change(
                update_source_type_help,
                inputs=managed_type,
                outputs=source_type_help,
            )

            managed_sources = gr.Dataframe(
                headers=["Folder", "Source Type", "Indexed Files"],
                value=assistant.list_knowledge_sources(),
                interactive=False,
                label="Registered folders",
            )

            source_status = gr.Textbox(label="Status", interactive=False)

            with gr.Row():
                managed_source = gr.Dropdown(
                    choices=assistant.knowledge_source_choices(),
                    label="Managed folder",
                )
                refresh_source_btn = gr.Button("Refresh")
                force_refresh_btn = gr.Button("Force Refresh")
                remove_source_btn = gr.Button("Remove")

            def source_dropdown_update(selected=None):
                choices = assistant.knowledge_source_choices()
                return gr.Dropdown(choices=choices, value=selected if selected in choices else None)

            def format_source_result(action, result):
                counts = ", ".join(
                    f"{key}: {len(value)}"
                    for key, value in result.items()
                    if value
                )
                return f"{action}. {counts or 'No files changed.'}"

            def add_source(directory, selected_type):
                result = assistant.add_knowledge_source(directory, selected_type)
                normalized = str(Path(directory).expanduser().resolve())
                return (
                    assistant.list_knowledge_sources(),
                    source_dropdown_update(normalized),
                    format_source_result("Source added", result),
                )

            def refresh_source(directory, force_refresh=False):
                result = assistant.refresh_knowledge_source(directory, force_refresh)
                action = "Force refresh complete" if force_refresh else "Refresh complete"
                return assistant.list_knowledge_sources(), format_source_result(action, result)

            def remove_source(directory):
                result = assistant.remove_knowledge_source(directory)
                return (
                    assistant.list_knowledge_sources(),
                    source_dropdown_update(),
                    format_source_result("Source removed", result),
                )

            add_source_btn.click(
                add_source,
                inputs=[managed_directory, managed_type],
                outputs=[managed_sources, managed_source, source_status],
            )
            refresh_source_btn.click(
                refresh_source,
                inputs=managed_source,
                outputs=[managed_sources, source_status],
            )
            force_refresh_btn.click(
                lambda directory: refresh_source(directory, True),
                inputs=managed_source,
                outputs=[managed_sources, source_status],
            )
            remove_source_btn.click(
                remove_source,
                inputs=managed_source,
                outputs=[managed_sources, managed_source, source_status],
            )

if __name__ == "__main__":
    import signal
    import sys

    def _shutdown_handler(signum, frame):
        signame = signal.Signals(signum).name
        logger.info("Received %s — initiating graceful shutdown", signame)
        print_shutdown_banner()
        assistant.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    try:
        assistant.start_email_idle()
        demo.launch(share=False)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
    finally:
        assistant.close()
    