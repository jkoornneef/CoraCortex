# src/cli.py

import sys

import click
from pathlib import Path
from src.config import AppConfig
from src.plugins.registry import PluginRegistry
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.cli_chat import chat as chat_command
import chromadb

@click.group()
def cli():
    """Personal Knowledge Assistant CLI"""
    pass

@cli.group()
def plugins():
    """Manage plugins"""
    pass

@plugins.command()
@click.option('--config-path', default='./config/ingestion_plugins.json', help='Path to ingestion_plugins.json')
def list_plugins(config_path):
    """List all registered plugins"""
    registry = PluginRegistry(Path(config_path))
    
    if not registry.plugins:
        click.echo("No plugins registered")
        return
    
    for plugin_id, plugin in registry.plugins.items():
        metadata = plugin.get_metadata()
        click.echo(f"✓ {plugin_id}")
        click.echo(f"  Type: {metadata['name']} v{metadata['version']}")
        click.echo(f"  Description: {metadata['description']}")

@plugins.command()
@click.option('--plugin-id', prompt='Plugin ID', help='Unique ID for this plugin instance')
@click.option('--plugin-type', type=click.Choice(['onenote']), prompt='Plugin type', help='Type of plugin')
@click.option('--config-path', prompt='Config path or JSON', help='Path to export or JSON config')
@click.option('--clean-html', is_flag=True, default=True, help='Clean HTML from content')
@click.option('--config-file', default='./config/ingestion_plugins.json', help='Path to ingestion_plugins.json')
def add_plugin(plugin_id, plugin_type, config_path, clean_html, config_file):
    """Add a new plugin"""
    
    registry = PluginRegistry(Path(config_file))
    
    plugin_config = {
        "plugin_type": plugin_type,
        "enabled": True,
        "config": {
            "export_path": config_path,
            "clean_html": clean_html,
            "extract_path_metadata": True
        }
    }
    
    try:
        registry.register_plugin_config(plugin_id, plugin_config)
        registry.save_configs()
        click.echo(f"✓ Plugin '{plugin_id}' added successfully")
    except Exception as e:
        click.echo(f"✗ Error: {e}", err=True)

@cli.group()
def kb():
    """Knowledge base operations"""
    pass

@kb.command()
@click.option('--plugin-id', prompt='Plugin ID', help='Plugin to process')
@click.option('--config-file', default='./config/ingestion_plugins.json', help='Ingestion plugins config')
@click.option('--app-config', default='./config/app.yaml', help='App config')
def process(plugin_id, config_file, app_config):
    """Process documents from a plugin"""
    
    app_config_obj = AppConfig.from_file(app_config)
    registry = PluginRegistry(Path(config_file))
    
    # Initialize vector DB
    chroma_client = chromadb.PersistentClient(
        path=str(app_config_obj.vector_db_path)
    )
    vector_collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}
    )
    
    processor = GenericDocumentProcessor(app_config_obj, registry)
    processor.vector_db = vector_collection
    
    try:
        counts = processor.process_plugin(plugin_id)
        line = (
            f"{counts['new']} new, {counts['changed']} changed, "
            f"{counts['unchanged']} unchanged"
        )
        if counts.get("skipped"):
            line += f", {counts['skipped']} skipped"
        click.echo(line)
    except Exception as e:
        click.echo(f"✗ Error: {e}", err=True)

@kb.command()
@click.option('--plugin-id', prompt='Plugin ID')
@click.option('--file-path', prompt='File path to reprocess')
@click.option('--config-file', default='./config/ingestion_plugins.json')
@click.option('--app-config', default='./config/app.yaml')
def reprocess(plugin_id, file_path, config_file, app_config):
    """Reprocess a single document"""
    
    app_config_obj = AppConfig.from_file(app_config)
    registry = PluginRegistry(Path(config_file))
    
    # Initialize vector DB
    chroma_client = chromadb.PersistentClient(
        path=str(app_config_obj.vector_db_path)
    )
    vector_collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}
    )
    
    processor = GenericDocumentProcessor(app_config_obj, registry)
    processor.vector_db = vector_collection
    
    try:
        processor.reprocess_plugin_document(plugin_id, Path(file_path))
    except Exception as e:
        click.echo(f"✗ Error: {e}", err=True)

@kb.command()
@click.option('--config-file', default='./config/ingestion_plugins.json')
@click.option('--app-config', default='./config/app.yaml')
def status(config_file, app_config):
    """Show knowledge base status"""
    
    registry = PluginRegistry(Path(config_file))
    app_config_obj = AppConfig.from_file(app_config)
    
    click.echo("\n=== Knowledge Base Status ===\n")
    
    click.echo("Registered Plugins:")
    for plugin_id, plugin in registry.plugins.items():
        click.echo(f"  ✓ {plugin_id} ({plugin.name})")
    
    click.echo(f"\nDatabase Location: {app_config_obj.vector_db_path}")
    click.echo(f"Metadata DB: {app_config_obj.metadata_db_path}")
    
    # Count documents
    from src.database.schema import DocumentDB
    db = DocumentDB(app_config_obj.metadata_db_path)
    doc_count = db.count_documents()
    click.echo(f"Documents Indexed: {doc_count}")

# Interactive terminal chat client (talks to the running web API; see
# src/cli_chat.py and docs/WEB-API.md).
cli.add_command(chat_command)


def main(args=None):
    """Entry point — ``cora`` with no subcommand drops into interactive chat.

    The rewrite happens *before* click parses anything, so options and
    envvars on the chat command (``CORA_API_URL`` etc.) resolve normally.
    Doing it inside the group callback (``invoke_without_command``) would
    skip parameter parsing entirely — observed 2026-10-08: ``CORA_API_URL``
    was silently ignored and the CLI attached to the default port.
    """
    argv = list(sys.argv[1:] if args is None else args)
    if not argv:
        argv = ["chat"]
    cli(args=argv, prog_name="cora")


if __name__ == "__main__":
    main()

    