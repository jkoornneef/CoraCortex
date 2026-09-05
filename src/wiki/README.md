# AXL AI Markdown Wiki

A small, dependency-free, internal knowledge layer for an LLM-enabled system.
It stores durable, human-editable Markdown pages and provides a narrow Python
API for future RAG, tool-calling, task, and scheduler integrations. It does not
serve web pages and does not call an LLM by itself.

## Use

```python
from wiki import WikiStore

store = WikiStore("wiki")
store.initialize()

store.write_page(
    page_type="places",
    slug="aruba",
    title="Aruba",
    content="""# Aruba

Visited during [[southern-caribbean]].
""",
    sources=["raw/cruise-history.csv"],
    tags=["caribbean", "port"],
    metadata={"confidence": "verified"},
)

page = store.read_page("places/aruba.md")
related = store.search("caribbean")
```

`write_page()` refreshes `index.md` and appends an entry to `log.md`.
`SCHEMA.md` is the durable instruction set for an LLM or a future ingestion
workflow. It intentionally distinguishes sourced facts from context-specific
interpretations, such as interpreting a Zoom "fish" theme as marine life.

The main assistant initializes the configured wiki directory on startup and
includes wiki pages in document retrieval. Wiki writes remain explicit through
the Gradio save action unless `auto_wiki_write` is enabled in the application
configuration.

## Future Integration

The calling application should expose narrow tools instead of giving the model
unrestricted filesystem access:

```python
def search_wiki(arguments: dict) -> list[dict]:
    return [page.__dict__ for page in store.search(arguments["query"])]


def read_wiki_page(arguments: dict) -> dict:
    return store.read_page(arguments["path"]).__dict__
```

A later ingestion tool can retrieve raw evidence through RAG, ask the LLM to
propose sourced page updates, validate them with `WikiStore.write_page()`, and
then record the result. Schedulers and tasks should invoke the same ingestion
or lint handlers; they should not own a separate wiki-writing path.

Run the focused tests with:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```