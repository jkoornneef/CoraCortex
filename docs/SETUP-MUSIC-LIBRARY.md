# Import a music library

This guide imports local audio metadata for search and retrieval.

## Manual setup

1. Choose a folder containing MP3, FLAC, M4A, AAC, OGG, or WMA files.
2. Use a tag editor for the metadata you want CoraCortex to extract, including
   title, artist, album, track, genre, and year where supported.
3. Verify `music_collection` is enabled in
   `config/ingestion_plugins.json`:

```json
"music_collection": {
  "enabled": true,
  "config": {
    "source_type": "music"
  }
}
```

4. In the Knowledge Base UI, choose `music_collection` as the source type,
   enter the library folder, and select Add and Index.
5. Verify console output shows each audio file processed by the music plugin.

The plugin extracts ID3 and other audio tags and combines them with folder
and path metadata. It may report mismatches when tags conflict with folder
names.

## Agent setup

Ask the agent to:

- Inspect `music_collection` configuration.
- Enable the plugin and verify it supports the requested audio formats.
- Register the selected library folder as `music_collection`.
- Run ingestion and report tag extraction or duplicate/indexing issues.
- Avoid modifying audio tags unless you explicitly request that cleanup.

Example prompt:

```text
Follow docs/SETUP-MUSIC-LIBRARY.md. Register C:\Music as a music_collection
source. Do not edit audio tags or filenames. Report unsupported formats and
ingestion errors.
```
