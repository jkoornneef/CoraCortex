# MailCraft Integration Plan for CoraCortex

> **Correction:** This draft contains speculative CLI commands, MCP resources,
> configuration, and capability claims that have not been verified. Do not use
> them as implementation instructions. MailCraft already provides an MCP
> server through `mailcraft-cli mcp`; its documented `--connect` mode requires
> the running MailCraft app to have a control port enabled. The installed
> server exposes read-only tools for messages, events, tasks, and contacts.
> Cora's existing Google and Microsoft integrations do not currently provide
> a contact store or contact synchronization.

## Overview

This document outlines the integration of **MailCraft by UCS Labs** with CoraCortex to enable ingestion of:
- 📧 **Email** (messages, threads, metadata)
- 📅 **Calendar** (events, availability)
- ✅ **Todo** (tasks, lists, priorities)
- 👥 **Contacts** (people, groups, details)

Currently attached to: `ollama@goldencrater.com`

---

## Architecture Analysis

### Current Integration Patterns in Cora

1. **Email Ingestion** (3 approaches):
   - `src/google/gmail_plugin.py` - Gmail API → RAG corpus
   - `src/microsoft/outlook_plugin.py` - Microsoft Graph API → RAG corpus
   - `src/plugins/email/plugin.py` - `.eml` file ingestion (unified format)

2. **Calendar Sync**:
   - `src/stores/calendar_store.py` - SQLite backend
   - `src/google/calendar_sync.py` - Bidirectional sync (Google ↔ Local)
   - `src/microsoft/calendar_sync.py` - Bidirectional sync (Outlook ↔ Local)

3. **Todo Management**:
   - `src/stores/todo_store.py` - SQLite backend
   - `src/google/tasks_sync.py` - Google Tasks sync
   - `src/microsoft/tasks_sync.py` - Microsoft To-Do sync

4. **Contacts** ⚠️:
   - **Currently NOT implemented** in CoraCortex
   - Google People API available but unused
   - Microsoft Graph People API available but unused
   - Opportunity to add via MailCraft

### Integration Points

```
MailCraft (ollama@goldencrater.com)
    ↓
MCP Server Interface (CLI/HTTP)
    ↓
MailCraft Adapter Layer (NEW)
    ├── Email → EmailPlugin → RAG Corpus
    ├── Calendar → CalendarStore → Sync Services
    ├── Todo → TodoStore → Sync Services
    └── Contacts → ContactStore (NEW) → RAG/Memory
```

---

## Implementation Strategy

### Phase 1: Infrastructure Setup

#### 1.1 MailCraft MCP Server Adapter
**File**: `src/mailcraft/adapter.py`

```python
"""
MailCraft MCP adapter for CoraCortex integration.

Bridges MailCraft CLI/API with CoraCortex ingestion and sync services.
Handles message routing, error recovery, and state management.
"""

class MailCraftAdapter:
    """
    Adapts MailCraft operations to CoraCortex data models.
    
    Responsibilities:
    - Translate MailCraft API responses to CalendarEvent, TodoItem, etc.
    - Cache/deduplicate operations (prevent re-ingestion)
    - Manage sync state and error recovery
    - Support incremental updates and full resync
    """
    
    def __init__(self, mailcraft_endpoint: str, account: str):
        self.endpoint = mailcraft_endpoint
        self.account = account
        self._cache = {}
        self._last_sync = {}
    
    def fetch_emails(self, folder: str, limit: int = 50) -> list[dict]:
        """Fetch recent emails from MailCraft."""
        # Call MailCraft MCP server
        # Convert to email_to_md format
        # Yield to EmailPlugin
        pass
    
    def fetch_calendar_events(self, calendar_id: str, start: str, end: str) -> list[dict]:
        """Fetch calendar events from MailCraft."""
        # Call MailCraft MCP server
        # Convert to CalendarEvent contract
        # Upsert into CalendarStore
        pass
    
    def fetch_todos(self, list_id: str = None) -> list[dict]:
        """Fetch todos from MailCraft."""
        # Call MailCraft MCP server
        # Convert to TodoItem contract
        # Upsert into TodoStore
        pass
    
    def fetch_contacts(self, group_id: str = None) -> list[dict]:
        """Fetch contacts from MailCraft."""
        # Call MailCraft MCP server
        # Convert to Contact contract (NEW)
        # Upsert into ContactStore (NEW)
        pass
```

#### 1.2 MailCraft CLI Wrapper
**File**: `src/mailcraft/cli.py`

```python
"""
Command-line interface for MailCraft operations.

Wraps subprocess calls to MailCraft CLI and parses JSON responses.
Provides retry logic, timeout handling, and error recovery.
"""

class MailCraftCLI:
    """
    Subprocess wrapper for MailCraft CLI.
    
    Example CLI commands:
    - mailcraft email list --account ollama@goldencrater.com --folder INBOX
    - mailcraft calendar list --account ollama@goldencrater.com --start 2026-11-01
    - mailcraft todo list --account ollama@goldencrater.com
    - mailcraft contact list --account ollama@goldencrater.com
    """
    
    def __init__(self, mailcraft_bin: str = "mailcraft"):
        self.mailcraft_bin = mailcraft_bin
    
    def run_command(self, cmd: list[str], timeout: int = 30) -> dict:
        """Execute a MailCraft CLI command and parse JSON response."""
        # subprocess.run() → capture JSON
        # Parse and validate response schema
        # Raise MailCraftError on failure
        pass
```

### Phase 2: Data Model Extensions

#### 2.1 Contact Store
**File**: `src/stores/contact_store.py`

```python
"""
SQLite-backed contact store.

Provides CRUD operations for Contact instances.
Supports searching by name, email, phone, organization.
"""

class ContactStore(ChangeTracked):
    """
    Persistent store for contacts backed by SQLite.
    
    Schema:
    - contact_id (TEXT PRIMARY KEY)
    - display_name (TEXT)
    - given_name (TEXT)
    - family_name (TEXT)
    - email_addresses (JSON) - list of {email, label}
    - phone_numbers (JSON) - list of {number, label}
    - addresses (JSON) - list of {address, label}
    - organization (TEXT)
    - job_title (TEXT)
    - photo_url (TEXT)
    - external_id (TEXT) - for sync
    - external_source (TEXT) - "mailcraft", "google", "outlook"
    - created_at (TEXT)
    - updated_at (TEXT)
    """
    
    def search_by_email(self, email: str) -> list[Contact]:
        pass
    
    def search_by_name(self, name: str) -> list[Contact]:
        pass
    
    def get_by_organization(self, org: str) -> list[Contact]:
        pass
```

#### 2.2 Contact Data Contract
**File**: `src/core/contracts.py` (extend existing)

```python
@dataclass
class Contact:
    """Contact information with optional sync metadata."""
    
    contact_id: str
    display_name: str
    given_name: str = ""
    family_name: str = ""
    email_addresses: list[tuple[str, str]] = field(default_factory=list)  # (email, label)
    phone_numbers: list[tuple[str, str]] = field(default_factory=list)   # (number, label)
    organization: str = ""
    job_title: str = ""
    photo_url: str = ""
    external_id: str = ""
    external_source: str = "mailcraft"
    created_at: str = ""
    updated_at: str = ""
```

### Phase 3: Ingestion Plugins

#### 3.1 MailCraft Email Plugin
**File**: `src/plugins/mailcraft_email_plugin.py`

```python
class MailCraftEmailPlugin(DocumentPlugin):
    """
    Email ingestion plugin for MailCraft.
    
    - Fetches emails via MailCraft CLI/MCP
    - Converts to .eml format
    - Caches in unified email cache (data/email_cache/)
    - Deduplicates by message-id
    - Supports incremental sync via MailCraft sync state
    """
    
    name = "mailcraft_email"
    version = "1.0.0"
    
    def discover_documents(self) -> Generator[Path, None, None]:
        # Call MailCraftAdapter.fetch_emails()
        # Convert each to .eml
        # Yield to unified cache
        pass
    
    def load_document(self, file_path: Path) -> PluginDocument:
        # Delegate to EmailPlugin (unified handling)
        pass
```

#### 3.2 MailCraft Contacts Plugin
**File**: `src/plugins/mailcraft_contacts_plugin.py`

```python
class MailCraftContactsPlugin(DocumentPlugin):
    """
    Contacts ingestion plugin for MailCraft.
    
    - Fetches contacts via MailCraft CLI/MCP
    - Stores in ContactStore
    - Indexes for RAG search (contact summaries)
    - Supports search by name, email, organization
    """
    
    name = "mailcraft_contacts"
    version = "1.0.0"
    
    def discover_documents(self) -> Generator[Path, None, None]:
        # Call MailCraftAdapter.fetch_contacts()
        # Yield contact records as "documents" for RAG indexing
        pass
    
    def load_document(self, contact_record: dict) -> PluginDocument:
        # Format contact as markdown
        # Include email, phone, organization
        # Return PluginDocument for RAG corpus
        pass
```

### Phase 4: Sync Services

#### 4.1 MailCraft Calendar Sync
**File**: `src/mailcraft/calendar_sync.py`

```python
def sync_calendar_from_mailcraft(
    adapter: MailCraftAdapter,
    calendar_id: str,
    store: CalendarStore,
    start: str,
    end: str
) -> dict:
    """
    Pull calendar events from MailCraft into local store.
    
    - Fetch events via MailCraft
    - Convert to CalendarEvent contracts
    - Upsert into CalendarStore
    - Return sync summary (created, updated, deleted)
    """
    pass
```

#### 4.2 MailCraft Todo Sync
**File**: `src/mailcraft/todo_sync.py`

```python
def sync_todos_from_mailcraft(
    adapter: MailCraftAdapter,
    store: TodoStore
) -> dict:
    """
    Pull todos from MailCraft into local store.
    
    - Fetch todos via MailCraft
    - Convert to TodoItem contracts
    - Upsert into TodoStore
    - Return sync summary (created, updated, deleted)
    """
    pass
```

#### 4.3 MailCraft Contact Sync
**File**: `src/mailcraft/contact_sync.py`

```python
def sync_contacts_from_mailcraft(
    adapter: MailCraftAdapter,
    store: ContactStore
) -> dict:
    """
    Pull contacts from MailCraft into local store.
    
    - Fetch contacts via MailCraft
    - Convert to Contact contracts
    - Upsert into ContactStore
    - Return sync summary (created, updated, deleted)
    """
    pass
```

### Phase 5: Configuration & Registration

#### 5.1 app.yaml Extensions
**File**: `app.yaml` (mailcraft section)

```yaml
mailcraft:
  enabled: true
  endpoint: "http://localhost:8080"  # MailCraft server
  account: "ollama@goldencrater.com"
  cli_path: "/usr/local/bin/mailcraft"
  
  ingestion:
    email:
      enabled: true
      folder: "INBOX"
      max_results: 50
      cache_path: "data/email_cache"
    
    contacts:
      enabled: true
      groups: []  # Empty = all
      index_for_rag: true
  
  sync:
    calendar:
      enabled: true
      interval_minutes: 15
      calendars: ["primary"]
    
    todo:
      enabled: true
      interval_minutes: 15
      lists: []  # Empty = all
    
    contacts:
      enabled: true
      interval_minutes: 60
```

#### 5.2 Plugin Registry
**File**: `src/plugins/registry.py` (update)

```python
MAILCRAFT_PLUGINS = {
    "mailcraft_email": {
        "class": "MailCraftEmailPlugin",
        "enabled": True,
        "config": {...}
    },
    "mailcraft_contacts": {
        "class": "MailCraftContactsPlugin",
        "enabled": True,
        "config": {...}
    }
}
```

---

## CLI Commands Reference

### Email Operations
```bash
# List recent emails from INBOX
mailcraft email list --account ollama@goldencrater.com --folder INBOX --limit 50

# Get email body
mailcraft email get --account ollama@goldencrater.com --message-id <id>

# Search emails
mailcraft email search --account ollama@goldencrater.com --query "from:sender@example.com"

# Sync state
mailcraft email sync-state --account ollama@goldencrater.com
```

### Calendar Operations
```bash
# List events in date range
mailcraft calendar list --account ollama@goldencrater.com \
  --start 2026-11-01 --end 2026-11-30

# Get event details
mailcraft calendar get --account ollama@goldencrater.com --event-id <id>
```

### Todo Operations
```bash
# List todos
mailcraft todo list --account ollama@goldencrater.com

# Get todo details
mailcraft todo get --account ollama@goldencrater.com --todo-id <id>
```

### Contact Operations
```bash
# List all contacts
mailcraft contact list --account ollama@goldencrater.com

# Search by name
mailcraft contact search --account ollama@goldencrater.com --query "John Doe"

# Search by email
mailcraft contact search-email --account ollama@goldencrater.com --email john@example.com

# Get contact details
mailcraft contact get --account ollama@goldencrater.com --contact-id <id>
```

---

## MCP Server Integration

### Standard MCP Resources
```json
{
  "resources": [
    {
      "uri": "mailcraft://email/list",
      "name": "List emails",
      "description": "Fetch emails from MailCraft"
    },
    {
      "uri": "mailcraft://calendar/list",
      "name": "List calendar events",
      "description": "Fetch calendar events from MailCraft"
    },
    {
      "uri": "mailcraft://todo/list",
      "name": "List todos",
      "description": "Fetch todos from MailCraft"
    },
    {
      "uri": "mailcraft://contact/list",
      "name": "List contacts",
      "description": "Fetch contacts from MailCraft"
    }
  ],
  "tools": [
    {
      "name": "mailcraft_sync_email",
      "description": "Sync emails from MailCraft"
    },
    {
      "name": "mailcraft_sync_calendar",
      "description": "Sync calendar events from MailCraft"
    },
    {
      "name": "mailcraft_sync_todos",
      "description": "Sync todos from MailCraft"
    },
    {
      "name": "mailcraft_sync_contacts",
      "description": "Sync contacts from MailCraft"
    }
  ]
}
```

---

## Implementation Timeline

### Week 1: Foundation
- [ ] Create `src/mailcraft/` package structure
- [ ] Implement `MailCraftCLI` wrapper with error handling
- [ ] Create `MailCraftAdapter` base class
- [ ] Add contact data contract to `src/core/contracts.py`

### Week 2: Email Ingestion
- [ ] Implement `MailCraftEmailPlugin`
- [ ] Create unified email cache for MailCraft emails
- [ ] Add incremental sync via MailCraft sync state
- [ ] Test with ollama@goldencrater.com

### Week 3: Calendar & Todo
- [ ] Implement `MailCraftCalendarSync`
- [ ] Implement `MailCraftTodoSync`
- [ ] Update `CalendarStore` and `TodoStore` for MailCraft source
- [ ] Add scheduler tasks for periodic sync

### Week 4: Contacts & Integration
- [ ] Create `ContactStore` SQLite implementation
- [ ] Implement `MailCraftContactsPlugin` for RAG indexing
- [ ] Add `MailCraftContactSync` service
- [ ] Register all plugins in registry
- [ ] Update `app.yaml` with MailCraft config
- [ ] Add CLI commands for MailCraft operations

### Week 5: Testing & Documentation
- [ ] Integration tests with MailCraft server
- [ ] E2E tests for email → RAG → query flow
- [ ] Documentation for MailCraft setup
- [ ] User guide for config/usage

---

## Comparison with Existing Integrations

| Feature | Google | Outlook | MailCraft |
|---------|--------|---------|-----------|
| **Email** | Gmail API | Graph API | MCP/CLI |
| **Calendar** | Calendar API | Graph API | MCP/CLI |
| **Todo** | Tasks API | Graph API | MCP/CLI |
| **Contacts** | ❌ Not implemented | ❌ Not implemented | ✅ **NEW** |
| **Auth** | OAuth2 | OAuth2 | Account-based |
| **Incremental Sync** | ✅ historyId | ✅ deltaLink | ✅ Supported |
| **Bidirectional** | ✅ | ✅ | ➡️ Pull-only (Phase 1) |

---

## Notes & Considerations

1. **Account Management**:
   - MailCraft uses account-based auth (ollama@goldencrater.com)
   - No OAuth flow needed (simplifies setup)
   - Multiple accounts can be supported by extending adapter

2. **Contacts First Win**:
   - Google/Outlook don't expose contacts in Cora
   - MailCraft contacts → ContactStore → RAG indexing
   - Enables "Find people" / "Company directory" queries

3. **Email Deduplication**:
   - Use message-id as canonical key
   - Prevent re-ingestion across sync passes
   - Share cache with Gmail/Outlook plugins

4. **Error Recovery**:
   - MailCraft CLI may timeout or be unavailable
   - Implement retry logic with exponential backoff
   - Log sync failures for manual investigation

5. **Future Extensions**:
   - Bidirectional sync (create events, todos in MailCraft)
   - Attachment handling (similar to Gmail/Outlook)
   - Meeting notes extraction (calendar → knowledge base)
   - Signature parsing for contact enrichment

---

## Questions for User Validation

1. ✅ Should contacts be **indexed for RAG search**? (Recommended: YES)
2. ❓ Bidirectional sync needed initially, or **pull-only is fine**? (Recommend: Pull-only Phase 1)
3. ❓ Should MailCraft be **primary email source** or **supplementary**?
4. ❓ Contact storage scope: **User-only or shared directory**?
5. ❓ Attachment handling: **Store in cache or link to MailCraft**?

---

## References

- **Google Integration**: `src/google/`
- **Outlook Integration**: `src/microsoft/`
- **Email Plugin**: `src/plugins/email/`
- **Calendar Store**: `src/stores/calendar_store.py`
- **Todo Store**: `src/stores/todo_store.py`
- **Data Contracts**: `src/core/contracts.py`
- **Ingestion Pipeline**: `src/ingestion/`

