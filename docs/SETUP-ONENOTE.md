# Export and import OneNote

CoraCortex imports OneNote pages that have first been exported to Markdown.
The OneNote plugin does not export notebooks directly.

## Manual setup

1. Obtain the OneNote Markdown Exporter referenced by
   `config/ingestion_plugins.json`.
2. Export the notebooks or sections you want to Markdown. The exporter output
   should become a stable folder containing `.md` files and exported assets.
3. Copy `config/ingestion_plugins.json.sample` to
   `config/ingestion_plugins.json` if it is not present.
4. Enable `onenote_default` and set `export_path` to the exported folder:

```json
"onenote_default": {
  "enabled": true,
  "config": {
    "export_path": "/absolute/path/to/onenote/exports/md",
    "clean_html": true,
    "extract_path_metadata": true
  }
}
```

5. Register the exported folder through the Knowledge Base UI or process it
   with the OneNote plugin enabled.
6. Re-export and refresh after making notebook changes.

Keep the exporter output outside secrets-bearing folders and rerun exports
after page updates. CoraCortex indexes the exported Markdown; deleting or
moving the export folder may affect later refreshes.

## Agent setup

Ask the agent to:

- Determine the platform and whether the exporter is already installed.
- Export only the OneNote notebooks or sections you select.
- Find the resulting Markdown root.
- Update `onenote_default.config.export_path`.
- Preserve existing OneNote plugin settings.
- Run ingestion and report missing exporter output or unsupported assets.

Example prompt:

```text
Follow docs/SETUP-ONENOTE.md. Identify the available OneNote exporter, export
my selected notebooks to Markdown, and enable the OneNote plugin with the
resulting export path. Ask me before exporting notebooks or changing filesystem
locations.
```
