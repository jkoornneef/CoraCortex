"""
SQLite persistence for the Shopping Coordinator orchestrator.

Follows the same connection pattern as :class:`TripStore` (lazy connect,
``check_same_thread=False``, manual cascade deletes).

Serialisation is a hybrid, but different from ``TripStore``: sessions keep a
JSON blob (with a few indexed columns), while candidates and offers are mostly
real columns because they are queried and updated individually.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.plugins.orchestrators.shopping.models import (
    PriceOffer,
    ProductCandidate,
    ShoppingSession,
)

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ShoppingStore:
    """Persistent store for shopping orchestrator state.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Created if it does not exist.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    # -- connection management ---------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ShoppingStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- schema ------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shopping_sessions (
                session_id TEXT PRIMARY KEY,
                item_name  TEXT NOT NULL,
                data       JSON NOT NULL,
                phase      TEXT NOT NULL DEFAULT 'understanding',
                status     TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shopping_candidates (
                candidate_id   TEXT PRIMARY KEY,
                session_id     TEXT NOT NULL,
                title          TEXT NOT NULL,
                url            TEXT NOT NULL,
                source_domain  TEXT DEFAULT '',
                brand          TEXT DEFAULT '',
                model          TEXT DEFAULT '',
                price          REAL,
                currency       TEXT DEFAULT 'USD',
                availability   TEXT DEFAULT 'unknown',
                rating         REAL,
                review_count   INTEGER,
                price_verified INTEGER DEFAULT 0,
                attributes     JSON NOT NULL DEFAULT '{}',
                pros           JSON NOT NULL DEFAULT '[]',
                cons           JSON NOT NULL DEFAULT '[]',
                excerpt        TEXT DEFAULT '',
                scanned_at     TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES shopping_sessions(session_id)
            );

            CREATE TABLE IF NOT EXISTS shopping_offers (
                offer_id      TEXT PRIMARY KEY,
                session_id    TEXT NOT NULL,
                candidate_id  TEXT NOT NULL,
                retailer      TEXT NOT NULL,
                url           TEXT NOT NULL,
                price         REAL,
                currency      TEXT DEFAULT 'USD',
                shipping      REAL,
                in_stock      INTEGER,
                is_store_only INTEGER DEFAULT 0,
                store_name    TEXT DEFAULT '',
                checked_at    TEXT NOT NULL,
                FOREIGN KEY (candidate_id) REFERENCES shopping_candidates(candidate_id)
            );

            CREATE TABLE IF NOT EXISTS shopping_research_log (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                kind       TEXT NOT NULL,
                query      TEXT DEFAULT '',
                url        TEXT DEFAULT '',
                result     TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_shopping_sessions_status
                ON shopping_sessions(status);
            CREATE INDEX IF NOT EXISTS idx_shopping_sessions_phase
                ON shopping_sessions(phase);
            CREATE INDEX IF NOT EXISTS idx_shopping_candidates_session
                ON shopping_candidates(session_id);
            CREATE INDEX IF NOT EXISTS idx_shopping_candidates_url
                ON shopping_candidates(session_id, url);
            CREATE INDEX IF NOT EXISTS idx_shopping_offers_candidate
                ON shopping_offers(candidate_id);
            CREATE INDEX IF NOT EXISTS idx_shopping_research_session
                ON shopping_research_log(session_id, created_at);
            """
        )
        self.conn.commit()

    # -- sessions ----------------------------------------------------------

    def save_session(self, session: ShoppingSession) -> None:
        """Insert or update a shopping session."""
        now = _now_iso()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO shopping_sessions
                    (session_id, item_name, data, phase, status,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.item_name,
                    json.dumps(session.to_dict(), default=str),
                    session.phase,
                    session.status,
                    session.created_at or now,
                    now,
                ),
            )

    def get_session(self, session_id: str) -> ShoppingSession | None:
        """Return a session by ID, or ``None``."""
        row = self.conn.execute(
            "SELECT data FROM shopping_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row:
            return ShoppingSession.from_dict(json.loads(row[0]))
        return None

    def get_active_session(self) -> ShoppingSession | None:
        """Return the most recently updated active session, or ``None``.

        This is the reload hook the orchestrator calls at the top of every
        ``handle_message``.

        ``rowid DESC`` is a deliberate tiebreaker: two sessions saved within the
        same clock tick share an ``updated_at``, and without it "most recent"
        would be non-deterministic.
        """
        row = self.conn.execute(
            "SELECT data FROM shopping_sessions WHERE status = 'active' "
            "ORDER BY updated_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
        if row:
            return ShoppingSession.from_dict(json.loads(row[0]))
        return None

    def list_sessions(self, *, status: str | None = None) -> list[ShoppingSession]:
        """List sessions, optionally filtered by status."""
        if status:
            rows = self.conn.execute(
                "SELECT data FROM shopping_sessions WHERE status = ? "
                "ORDER BY updated_at DESC, rowid DESC",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT data FROM shopping_sessions "
                "ORDER BY updated_at DESC, rowid DESC"
            ).fetchall()
        return [ShoppingSession.from_dict(json.loads(r[0])) for r in rows]

    def touch(self, session: ShoppingSession) -> None:
        """Set ``updated_at`` without a full write — mid-turn checkpoints."""
        with self.conn:
            self.conn.execute(
                "UPDATE shopping_sessions SET updated_at = ? WHERE session_id = ?",
                (_now_iso(), session.session_id),
            )

    def archive_session(self, session_id: str) -> ShoppingSession | None:
        """Archive a session without deleting its comparison or purchase history."""
        session = self.get_session(session_id)
        if session is None:
            return None
        session.status = "completed"
        session.model_extra["archived"] = True
        session.model_extra["archived_at"] = _now_iso()
        self.save_session(session)
        return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and everything hanging off it.

        Cascades manually — the project does not use ``ON DELETE CASCADE``.
        """
        with self.conn:
            cursor = self.conn.execute(
                "DELETE FROM shopping_sessions WHERE session_id = ?", (session_id,)
            )
            self.conn.execute(
                "DELETE FROM shopping_offers WHERE session_id = ?", (session_id,)
            )
            self.conn.execute(
                "DELETE FROM shopping_candidates WHERE session_id = ?",
                (session_id,),
            )
            self.conn.execute(
                "DELETE FROM shopping_research_log WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount > 0

    # -- candidates --------------------------------------------------------

    def upsert_candidate(
        self,
        candidate: ProductCandidate,
        *,
        session: ShoppingSession | None = None,
    ) -> None:
        """Insert or update a candidate.

        Pass *session* so unsaved in-memory state is preserved — see
        :meth:`replace_candidates`.
        """
        session_id = self._session_id_for_candidate(candidate.candidate_id)
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO shopping_candidates
                    (candidate_id, session_id, title, url, source_domain, brand,
                     model, price, currency, availability, rating, review_count,
                     price_verified, attributes, pros, cons, excerpt, scanned_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    session_id or "",
                    candidate.title,
                    candidate.url,
                    candidate.source_domain,
                    candidate.brand,
                    candidate.model,
                    candidate.price,
                    candidate.currency,
                    candidate.availability,
                    candidate.rating,
                    candidate.review_count,
                    1 if candidate.price_verified else 0,
                    json.dumps(candidate.attributes, default=str),
                    json.dumps(candidate.pros, default=str),
                    json.dumps(candidate.cons, default=str),
                    candidate.excerpt,
                    candidate.scanned_at or _now_iso(),
                ),
            )
        if session is not None:
            self._write_candidates_to_session(
                session.session_id, session.candidates, session=session
            )
        else:
            self._write_candidates_to_session(
                session_id, self.list_candidates(session_id or "")
            )

    def get_candidate(self, candidate_id: str) -> ProductCandidate | None:
        """Return a candidate by ID, or ``None``."""
        row = self.conn.execute(
            "SELECT * FROM shopping_candidates WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()
        if row:
            return self._row_to_candidate(row)
        return None

    def list_candidates(self, session_id: str) -> list[ProductCandidate]:
        """Return every candidate for a session."""
        rows = self.conn.execute(
            "SELECT * FROM shopping_candidates WHERE session_id = ? "
            "ORDER BY scanned_at",
            (session_id,),
        ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def replace_candidates(
        self,
        session_id: str,
        candidates: list[ProductCandidate],
        *,
        session: ShoppingSession | None = None,
    ) -> None:
        """Replace the session's candidate set in one transaction.

        The session JSON is updated in the same call so the two can never
        disagree.

        Parameters
        ----------
        session:
            The caller's authoritative in-memory session.  **Pass this.**
            Without it the store reloads the session from SQLite, which
            discards any unsaved in-memory state (e.g. requirements the
            orchestrator just extracted) and silently rolls it back.
        """
        now = _now_iso()
        with self.conn:
            self.conn.execute(
                "DELETE FROM shopping_candidates WHERE session_id = ?", (session_id,)
            )
            for c in candidates:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO shopping_candidates
                        (candidate_id, session_id, title, url, source_domain,
                         brand, model, price, currency, availability, rating,
                         review_count, price_verified, attributes, pros, cons,
                         excerpt, scanned_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.candidate_id,
                        session_id,
                        c.title,
                        c.url,
                        c.source_domain,
                        c.brand,
                        c.model,
                        c.price,
                        c.currency,
                        c.availability,
                        c.rating,
                        c.review_count,
                        1 if c.price_verified else 0,
                        json.dumps(c.attributes, default=str),
                        json.dumps(c.pros, default=str),
                        json.dumps(c.cons, default=str),
                        c.excerpt,
                        c.scanned_at or now,
                    ),
                )
        self._write_candidates_to_session(session_id, candidates, session=session)

    # -- offers ------------------------------------------------------------

    def upsert_offer(self, offer: PriceOffer) -> None:
        """Insert or update a price offer."""
        session_id = self._session_id_for_candidate(offer.candidate_id)
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO shopping_offers
                    (offer_id, session_id, candidate_id, retailer, url, price,
                     currency, shipping, in_stock, is_store_only, store_name,
                     checked_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    offer.offer_id,
                    session_id or "",
                    offer.candidate_id,
                    offer.retailer,
                    offer.url,
                    offer.price,
                    offer.currency,
                    offer.shipping,
                    None if offer.in_stock is None else int(offer.in_stock),
                    1 if offer.is_store_only else 0,
                    offer.store_name,
                    offer.checked_at or _now_iso(),
                ),
            )
        self._sync_session_offers(session_id)

    def list_offers_for_candidate(self, candidate_id: str) -> list[PriceOffer]:
        """Return every offer for one candidate."""
        rows = self.conn.execute(
            "SELECT * FROM shopping_offers WHERE candidate_id = ? ORDER BY price",
            (candidate_id,),
        ).fetchall()
        return [self._row_to_offer(r) for r in rows]

    def list_offers(self, session_id: str) -> list[PriceOffer]:
        """Return every offer for a session."""
        rows = self.conn.execute(
            "SELECT * FROM shopping_offers WHERE session_id = ? ORDER BY price",
            (session_id,),
        ).fetchall()
        return [self._row_to_offer(r) for r in rows]

    # -- research log ------------------------------------------------------

    def log_research(
        self,
        session_id: str,
        kind: str,
        *,
        query: str = "",
        url: str = "",
        result: str = "",
    ) -> None:
        """Record a research action (search / fetch / store / band)."""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO shopping_research_log
                    (session_id, kind, query, url, result, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, kind, query, url, result, _now_iso()),
            )

    def recent_research(self, session_id: str, limit: int = 20) -> list[dict]:
        """Return the most recent research log entries for a session."""
        rows = self.conn.execute(
            """
            SELECT kind, query, url, result, created_at
            FROM shopping_research_log
            WHERE session_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        return [
            {
                "kind": r["kind"],
                "query": r["query"],
                "url": r["url"],
                "result": r["result"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # -- internals ---------------------------------------------------------

    def _session_id_for_candidate(self, candidate_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT session_id FROM shopping_candidates WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()
        if row and row[0]:
            return str(row[0])
        # Fall back to the most recent session — a new candidate has no row yet.
        row = self.conn.execute(
            "SELECT session_id FROM shopping_sessions "
            "ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        return str(row[0]) if row else None

    def _write_candidates_to_session(
        self,
        session_id: str | None,
        candidates: list[ProductCandidate],
        *,
        session: ShoppingSession | None = None,
    ) -> None:
        """Mirror the candidate list into the session's JSON blob.

        Prefers the caller's in-memory *session* so unsaved state is not
        rolled back; falls back to reloading from SQLite.
        """
        if not session_id:
            return
        target = session if session is not None else self.get_session(session_id)
        if target is None:
            return
        target.candidates = candidates
        self.save_session(target)

    def _sync_session_offers(self, session_id: str | None) -> None:
        """Mirror the offer table into the session's JSON blob."""
        if not session_id:
            return
        session = self.get_session(session_id)
        if session is None:
            return
        session.offers = self.list_offers(session_id)
        self.save_session(session)

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> ProductCandidate:
        def _load(value: Any, fallback: Any) -> Any:
            if not value:
                return fallback
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return fallback

        return ProductCandidate(
            candidate_id=row["candidate_id"],
            title=row["title"],
            url=row["url"],
            source_domain=row["source_domain"] or "",
            brand=row["brand"] or "",
            model=row["model"] or "",
            price=row["price"],
            currency=row["currency"] or "USD",
            availability=row["availability"] or "",
            rating=row["rating"],
            review_count=row["review_count"],
            attributes=_load(row["attributes"], {}),
            pros=_load(row["pros"], []),
            cons=_load(row["cons"], []),
            excerpt=row["excerpt"] or "",
            scanned_at=row["scanned_at"],
            price_verified=bool(row["price_verified"]),
        )

    @staticmethod
    def _row_to_offer(row: sqlite3.Row) -> PriceOffer:
        in_stock = row["in_stock"]
        return PriceOffer(
            offer_id=row["offer_id"],
            candidate_id=row["candidate_id"],
            retailer=row["retailer"],
            url=row["url"],
            price=row["price"],
            currency=row["currency"] or "USD",
            shipping=row["shipping"],
            in_stock=None if in_stock is None else bool(in_stock),
            is_store_only=bool(row["is_store_only"]),
            store_name=row["store_name"] or "",
            checked_at=row["checked_at"],
        )