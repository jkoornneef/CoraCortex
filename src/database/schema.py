import sqlite3
import threading
from functools import wraps

# src/database/schema.py (additions)


def _synchronized(method):
    """Serialise a DocumentDB method on the connection lock.

    The connection is deliberately shared across threads
    (``check_same_thread=False``) and historically used ONE cursor for
    every operation.  Two threads stepping that same cursor at once made
    SQLite raise ``Recursive use of cursors not allowed`` — seen live
    during concurrent Outlook ingest + background sync (2026-09-28).
    ``RLock`` keeps nested calls (``insert_document`` →
    ``get_document_by_path``) safe.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        lock = getattr(self, "_lock", None)
        if lock is None:
            return method(self, *args, **kwargs)
        with lock:
            return method(self, *args, **kwargs)

    return wrapper


class DocumentDB:
    """
    Lightweight document tracking.
    Now with plugin-specific metadata support.
    """
    
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._lock = threading.RLock()
        self.init_schema()

    @_synchronized
    def close(self) -> None:
        """Close the SQLite connection."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
    
    @_synchronized
    def init_schema(self):
        # Documents - store metadata about files
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            file_path TEXT UNIQUE,
            file_name TEXT,
            source_type TEXT,  -- onenote, pdf, obsidian, etc.
            plugin_id TEXT,    -- ID of plugin that processed this
            file_size_bytes INTEGER,
            detected_language TEXT,
            file_hash TEXT,
            processed_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # Plugin-specific metadata (flexible key-value)
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS plugin_metadata (
            id INTEGER PRIMARY KEY,
            document_id INTEGER,
            metadata_key TEXT,    -- e.g., "notebook", "section", "page"
            metadata_value TEXT,  -- e.g., "Cruise Feb 2026"
            FOREIGN KEY(document_id) REFERENCES documents(id),
            UNIQUE(document_id, metadata_key)
        )
        """)
        
        # Document tags (user-provided or plugin-inferred)
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_tags (
            id INTEGER PRIMARY KEY,
            document_id INTEGER,
            tag TEXT,
            source TEXT,  -- "user" or "plugin_inferred"
            FOREIGN KEY(document_id) REFERENCES documents(id)
        )
        """)
        
        # Indexes for performance
        self.cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_file_path ON documents(file_path)
        """)
        self.cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_plugin_id ON documents(plugin_id)
        """)
        self.cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_source_type ON documents(source_type)
        """)
        
        self.conn.commit()
    
    @_synchronized
    def insert_document(self, metadata: dict) -> int:
        existing = self.get_document_by_path(metadata["file_path"])
        if existing:
            return existing[0]

        self.cursor.execute("""
        INSERT INTO documents 
        (file_path, file_name, source_type, plugin_id, file_size_bytes, 
         detected_language, file_hash, processed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            metadata["file_path"],
            metadata["file_name"],
            metadata["source_type"],
            metadata.get("plugin_id"),
            metadata["file_size_bytes"],
            metadata["detected_language"],
            metadata["file_hash"],
            metadata["processed_at"]
        ))
        self.conn.commit()
        return self.cursor.lastrowid
    
    @_synchronized
    def insert_plugin_metadata(self, doc_id: int, plugin_metadata: dict):
        """
        Store plugin-specific metadata.
        
        Example:
        {
            "notebook": "Cruise Feb 2026 CCL Norfolk",
            "section": "Cruise",
            "page": "All Aboard! Booking",
            "resources": {...}
        }
        """
        
        for key, value in plugin_metadata.items():
            if key == "resources":
                # Store resources separately or skip
                continue
            
            if isinstance(value, (dict, list)):
                value = str(value)  # Flatten complex types
            
            self.cursor.execute("""
            INSERT OR REPLACE INTO plugin_metadata 
            (document_id, metadata_key, metadata_value)
            VALUES (?, ?, ?)
            """, (doc_id, key, value))
        
        self.conn.commit()
    
    @_synchronized
    def get_document_by_path(self, file_path: str):
        self.cursor.execute("SELECT id FROM documents WHERE file_path = ?", (file_path,))
        return [row[0] for row in self.cursor.fetchall()]

    @_synchronized
    def get_document(self, file_path: str):
        self.cursor.execute(
            "SELECT id, file_hash, source_type FROM documents WHERE file_path = ?",
            (file_path,),
        )
        row = self.cursor.fetchone()
        if row is None:
            return None
        return {"id": row[0], "file_hash": row[1], "source_type": row[2]}

    @_synchronized
    def list_documents_with_prefix(self, prefix: str) -> list[dict]:
        r"""Documents whose file_path starts with ``prefix`` (e.g. legacy
        virtual mail paths ``gmail:\...`` / ``outlook:\...``)."""
        self.cursor.execute(
            "SELECT id, file_path FROM documents WHERE file_path LIKE ?",
            (prefix + "%",),
        )
        return [{"id": row[0], "file_path": row[1]} for row in self.cursor.fetchall()]

    @_synchronized
    def list_email_documents(self) -> list[dict]:
        r"""Documents that represent email messages.

        Matches ``.eml``/``.msg`` paths regardless of source (covers
        directory-synced mail) plus provider ``source_type`` values for
        any row whose path is not a plain file.
        """
        self.cursor.execute(
            """
            SELECT id, file_path, source_type
            FROM documents
            WHERE lower(file_path) LIKE '%.eml'
               OR lower(file_path) LIKE '%.msg'
               OR source_type IN ('email', 'gmail', 'outlook', 'outlook_mail')
            """
        )
        return [
            {"id": row[0], "file_path": row[1], "source_type": row[2]}
            for row in self.cursor.fetchall()
        ]

    @_synchronized
    def list_documents_under(self, root_path: str, source_type: str | None = None) -> list[dict]:
        query = "SELECT id, file_path, file_hash FROM documents"
        parameters = ()
        if source_type is not None:
            query += " WHERE source_type = ?"
            parameters = (source_type,)
        self.cursor.execute(query, parameters)
        root = root_path.rstrip("\\/").casefold()
        documents = [
            {"id": row[0], "file_path": row[1], "file_hash": row[2]}
            for row in self.cursor.fetchall()
        ]
        return [
            document for document in documents
            if document["file_path"].casefold() == root
            or document["file_path"].casefold().startswith(root + "\\")
            or document["file_path"].casefold().startswith(root + "/")
        ]
    
    @_synchronized
    def get_documents_by_plugin(self, plugin_id: str) -> list:
        """Get all documents processed by a plugin"""
        self.cursor.execute(
            "SELECT id, file_path, file_name FROM documents WHERE plugin_id = ?",
            (plugin_id,)
        )
        return self.cursor.fetchall()
    
    @_synchronized
    def get_plugin_metadata(self, doc_id: int) -> dict:
        """Retrieve all plugin metadata for a document"""
        self.cursor.execute(
            "SELECT metadata_key, metadata_value FROM plugin_metadata WHERE document_id = ?",
            (doc_id,)
        )
        return {row[0]: row[1] for row in self.cursor.fetchall()}

    # -- attachment lineage -------------------------------------------------
    #
    # Revision history for a logical document (e.g. an offer that arrives,
    # is countered, and is re-sent with the same filename) is tracked in
    # ``plugin_metadata`` rather than a new table.  That table is already a
    # per-document key/value store with a UNIQUE(document_id, key)
    # constraint, so lineage needs no schema migration and travels with the
    # document wherever it is read from.

    #: Metadata key holding the logical-document key shared by all revisions.
    LINEAGE_KEY = "logical_doc_key"
    #: Metadata key flagging the newest revision in a lineage family.
    IS_CURRENT_KEY = "is_current"
    #: Metadata key holding the sha256 of the attachment this doc came from.
    CONTENT_HASH_KEY = "content_sha256"
    #: Metadata key holding the sha256/path of the revision this one replaces.
    SUPERSEDES_KEY = "supersedes"

    @_synchronized
    def find_lineage(self, logical_doc_key: str) -> list[dict]:
        """Every document sharing *logical_doc_key*, newest first.

        Ordered by ``documents.id`` descending: because each revision is a
        distinct content-addressed row inserted when it was seen, the
        highest id is the most recently ingested revision.
        """
        if not logical_doc_key:
            return []
        self.cursor.execute(
            """
            SELECT d.id, d.file_path, pm.metadata_value
            FROM documents d
            JOIN plugin_metadata pm ON pm.document_id = d.id
            WHERE pm.metadata_key = ? AND pm.metadata_value = ?
            ORDER BY d.id DESC
            """,
            (self.LINEAGE_KEY, logical_doc_key),
        )
        return [
            {"id": row[0], "file_path": row[1], "content_sha256": row[2]}
            for row in self.cursor.fetchall()
        ]

    @_synchronized
    def set_metadata(self, doc_id: int, key: str, value) -> None:
        """Insert or replace a single plugin-metadata value for a document."""
        self.cursor.execute(
            """
            INSERT OR REPLACE INTO plugin_metadata
            (document_id, metadata_key, metadata_value)
            VALUES (?, ?, ?)
            """,
            (doc_id, key, str(value)),
        )
        self.conn.commit()

    @_synchronized
    def mark_lineage_current(self, logical_doc_key: str, new_doc_id: int) -> list[int]:
        """Make *new_doc_id* the current revision of *logical_doc_key*.

        Demotes every sibling to ``is_current=0`` and promotes the new
        document.  Returns the ids of the demoted revisions so the caller
        can record which one the new revision ``supersedes``.

        History is deliberately retained — a superseded revision stays
        indexed and searchable, flagged as not current.  This matches the
        wiki doctrine in ``src/wiki/SCHEMA.md``: never silently resolve
        conflicting evidence, record both and cite them.
        """
        if not logical_doc_key:
            return []
        siblings = self.find_lineage(logical_doc_key)
        demoted: list[int] = []
        for sibling in siblings:
            if sibling["id"] == new_doc_id:
                continue
            self.set_metadata(sibling["id"], self.IS_CURRENT_KEY, 0)
            demoted.append(sibling["id"])
        self.set_metadata(new_doc_id, self.IS_CURRENT_KEY, 1)
        return demoted

    @_synchronized
    def find_by_metadata(self, key: str, value: str) -> list[dict]:
        """Documents whose *key* metadata equals *value*."""
        self.cursor.execute(
            """
            SELECT d.id, d.file_path
            FROM documents d
            JOIN plugin_metadata pm ON pm.document_id = d.id
            WHERE pm.metadata_key = ? AND pm.metadata_value = ?
            """,
            (key, str(value)),
        )
        return [
            {"id": row[0], "file_path": row[1]} for row in self.cursor.fetchall()
        ]
    
    @_synchronized
    def add_tag(self, doc_id: int, tag: str, source: str = "user"):
        """Add a tag to a document"""
        self.cursor.execute("""
        INSERT OR IGNORE INTO document_tags (document_id, tag, source)
        VALUES (?, ?, ?)
        """, (doc_id, tag, source))
        self.conn.commit()
    
    @_synchronized
    def delete_document(self, doc_id: int):
        """Delete a document and all associated data"""
        self.cursor.execute("DELETE FROM plugin_metadata WHERE document_id = ?", (doc_id,))
        self.cursor.execute("DELETE FROM document_tags WHERE document_id = ?", (doc_id,))
        self.cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        self.conn.commit()
    
    @_synchronized
    def count_documents(self) -> int:
        self.cursor.execute("SELECT COUNT(*) FROM documents")
        return self.cursor.fetchone()[0]
    
    @_synchronized
    def search_by_metadata(self, key: str, value: str) -> list:
        """
        Search documents by plugin metadata.
        
        Example: search_by_metadata("notebook", "Cruise Feb 2026")
        """
        self.cursor.execute("""
        SELECT DISTINCT d.id, d.file_path, d.file_name
        FROM documents d
        JOIN plugin_metadata pm ON d.id = pm.document_id
        WHERE pm.metadata_key = ? AND pm.metadata_value LIKE ?
        """, (key, f"%{value}%"))
        return self.cursor.fetchall()
    