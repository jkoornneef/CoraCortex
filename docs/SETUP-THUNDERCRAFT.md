# ThunderCraft photo search

ThunderCraft can be queried live by Cora without running its MCP server or
copying its photo metadata into Cora's ingestion database.

## Configure

Copy the sample:

```bat
copy config\thundercraft_search.yaml.sample config\thundercraft_search.yaml
```

Set the executable and enable the skill:

```yaml
enabled: true
executable: "D:\\code\\ThunderCraft\\app\\target\\release\\thundercraft.exe"
db: ""
timeout_seconds: 30
default_limit: 50
max_limit: 200
```

Configuration behavior:

- `executable`: Full executable path or a command available on `PATH`
- `db`: Optional explicit `photo_cache.db` path
- `timeout_seconds`: Maximum CLI process duration
- `default_limit`: Number of results used when Cora does not specify one
- `max_limit`: Maximum accepted page size

If `db` is blank, ThunderCraft uses its configured database location or the
`THUNDERCRAFT_CACHE_DB` environment variable.

## Search behavior

Cora registers the read-only `thundercraft_search` SkillPlugin. It can filter
by:

- Query words and ThunderCraft filter words
- Taken/modified dates
- Extensions and dimensions
- Size
- City, province, country, or place
- GPS/radius
- People
- Quality thresholds
- Description presence
- Orientation
- Sort order and pagination

The result contains ThunderCraft photo paths. Cora may use those paths with
other local tools but does not ingest or synchronize a copy of ThunderCraft's
database.

## Source selection

The skill defaults to `source: database`, which searches the whole indexed
ThunderCraft library. Set `source: folder` or provide a folder scope to walk
photos on disk. Folder search is for files that are not indexed in
ThunderCraft.
