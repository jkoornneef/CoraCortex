"""Shadow queue: newly ingested documents waiting for venue extraction.

Why a queue, and what it deliberately is not
--------------------------------------------
Phase 2 of the venue-preference work needs to see **new** documents without
(a) slowing ingest, (b) rescanning the corpus, or (c) LLM-ing everything.
This queue is the answer: a cheap, content-addressed insert at the one point
where ingest already decided a document is new/changed, drained by a
scheduled job, **cleared as it is processed** — so steady-state work is
bounded by the delta since the last drain, never by corpus size.

⚠️ **Text, never vectors.** The drain reads rows linearly and runs regex over
them; it never retrieves. A second embedding per document would cost exactly
what the main index costs and buy nothing. Re-embedding every new document
into a parallel collection *would* double ingest latency, which is the
constraint this design exists to respect.

Crash recovery is the table's own state: rows sit in ``processing`` until the
drain marks them done, and :meth:`reclaim_stale` returns abandoned rows to
``pending`` on the next run. A lost watermark — the obvious alternative —
either re-scans everything or silently skips documents; both fail modes
violate the constraints above.

Content-addressing (``content_hash`` PRIMARY KEY) means re-ingesting an
unchanged document is a no-op, mirroring the processor's own dedupe — the
queue cannot double-enqueue what ingest itself refused to reprocess.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Rows claimed in one drain run. Budget, not a limit on what exists — the
#: next scheduled run picks up the remainder, so a backlog delays extraction,
#: never ingest and never planning.
DEFAULT_BATCH_SIZE = 50

#: A row in ``processing`` older than this is presumed abandoned (the process
#: died mid-drain) and is returned to ``pending``.
STALE_PROCESSING_MINUTES = 60

#: Give up on a document after this many failed drain attempts rather than
#: letting one poisoned row retry forever. Logged loudly when dropped.
#:
#: ``attempts`` counts *failures*, incremented in :meth:`mark_failed` only —
#: a claim that is deliberately deferred (budget exhausted) must not burn a
#: strike, or a queue that is simply busy would drop its own work.
MAX_ATTEMPTS = 3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExtractQueue:
    """SQLite-backed FIFO of document text awaiting Tier-1 extraction."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS extract_queue (
                content_hash TEXT PRIMARY KEY,
                file_path    TEXT NOT NULL,
                file_name    TEXT NOT NULL DEFAULT '',
                source_type  TEXT NOT NULL DEFAULT '',
                file_type    TEXT NOT NULL DEFAULT '',
                text         TEXT NOT NULL,
                enqueued_at  TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'pending',
                attempts     INTEGER NOT NULL DEFAULT 0,
                claimed_at   TEXT,
                finished_at  TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_extract_queue_status
                ON extract_queue(status, enqueued_at);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ExtractQueue":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- write side (ingest path) -------------------------------------------

    def enqueue(
        self,
        *,
        content: str,
        content_hash: str,
        file_path: str,
        file_name: str = "",
        source_type: str = "",
        file_type: str = "",
    ) -> bool:
        """Queue one document's text. Returns ``False`` if already queued.

        ⚠️ Called from the ingest hot path — must stay a single INSERT.
        Any failure is swallowed by the caller's guard: a queue that cannot
        be written costs one missed extraction, never a failed ingest.
        """
        if not content_hash or not content:
            return False
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO extract_queue
                    (content_hash, file_path, file_name, source_type,
                     file_type, text, enqueued_at, status, attempts)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0)
                """,
                (
                    content_hash, file_path, file_name, source_type,
                    file_type, content, _now_iso(),
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # -- read side (drain path) ---------------------------------------------

    def claim_batch(self, limit: int = DEFAULT_BATCH_SIZE) -> list[dict[str, Any]]:
        """Claim up to *limit* pending rows for processing.

        Marks them ``processing`` in the same transaction that reads them, so
        two overlapping drains (a manual run and the scheduled one) never
        double-process a row.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT content_hash, file_path, file_name, source_type,
                       file_type, text, attempts
                FROM extract_queue
                WHERE status = 'pending'
                ORDER BY enqueued_at
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            if not rows:
                return []
            now = _now_iso()
            self._conn.executemany(
                """
                UPDATE extract_queue
                SET status = 'processing', claimed_at = ?
                WHERE content_hash = ? AND status = 'pending'
                """,
                [(now, row["content_hash"]) for row in rows],
            )
            self._conn.commit()
        return [dict(row) for row in rows]

    def mark_done(self, content_hash: str) -> None:
        """Clear a processed row — the shadow is emptied as it is drained."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM extract_queue WHERE content_hash = ?",
                (content_hash,),
            )
            self._conn.commit()

    def mark_failed(self, content_hash: str) -> int:
        """Record a drain failure; returns the row's new attempt count.

        Back to ``pending`` until :data:`MAX_ATTEMPTS`, then dropped — a
        document that three runs could not process is logged and let go
        rather than blocking the queue forever. The count is incremented
        HERE (not at claim time) so a claim that the drain deliberately
        releases — see :meth:`release` — never burns an attempt.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT attempts FROM extract_queue WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            attempts = (int(row["attempts"]) if row else 0) + 1
            if attempts >= MAX_ATTEMPTS:
                self._conn.execute(
                    "DELETE FROM extract_queue WHERE content_hash = ?",
                    (content_hash,),
                )
                logger.warning(
                    "Venue extraction gave up on %s after %d attempts",
                    content_hash, attempts,
                )
            else:
                self._conn.execute(
                    "UPDATE extract_queue SET status = 'pending', "
                    "claimed_at = NULL, attempts = ? WHERE content_hash = ?",
                    (attempts, content_hash),
                )
            self._conn.commit()
            return attempts

    def release(self, content_hash: str) -> None:
        """Return a claimed row to ``pending`` without counting an attempt.

        For work that was correctly claimed but must wait for the *next*
        run — the drain's opinion-extraction budget ran out. The alternative
        (marking it done anyway) would silently lose the deferred pass
        forever, and ``mark_failed`` would eventually drop a perfectly good
        document for being unlucky enough to be queued on busy days.

        Deferred rows keep their ``enqueued_at`` order, so the next run
        claims them FIRST — a budget-starved document cannot starve again
        while newer work cuts ahead of it.
        """
        with self._lock:
            self._conn.execute(
                "UPDATE extract_queue SET status = 'pending', claimed_at = NULL "
                "WHERE content_hash = ? AND status = 'processing'",
                (content_hash,),
            )
            self._conn.commit()

    def reclaim_stale(self) -> int:
        """Return abandoned ``processing`` rows to ``pending``. Returns count.

        Runs at the start of every drain. Rows stuck in ``processing`` mean
        the previous run died mid-flight; without this they would never be
        retried and the shadow would silently rot.
        """
        cutoff = (
            datetime.now(timezone.utc)
            - timedelta(minutes=STALE_PROCESSING_MINUTES)
        ).isoformat()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE extract_queue
                SET status = 'pending', claimed_at = NULL
                WHERE status = 'processing'
                  AND (claimed_at IS NULL OR claimed_at < ?)
                """,
                (cutoff,),
            )
            self._conn.commit()
            return cur.rowcount

    def depth(self) -> dict[str, int]:
        """Row counts by status — logged at boot so a stalled drain is visible."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM extract_queue GROUP BY status"
            ).fetchall()
        out = {"pending": 0, "processing": 0}
        for row in rows:
            out[str(row["status"])] = int(row["n"])
        return out
