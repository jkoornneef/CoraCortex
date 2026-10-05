from __future__ import annotations

import json
import logging
import re
import os
import time
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Generator
from src.helper.atomic_write import atomic_write_text

_PAGE_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_LINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class WikiPage:
    """A Markdown page and its metadata."""
    slug: str
    title: str
    page_type: str
    content: str
    relative_path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    links: tuple[str, ...] = ()

class WikiStore:
    """Read and write Markdown wiki pages with structured frontmatter."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def initialize(self) -> None:
        """Ensure the root directory and core files exist."""
        self.root.mkdir(parents=True, exist_ok=True)
        for filename, content in {
            "index.md": "# Wiki Index\n\nNo pages yet.\n",
            "log.md": "# Wiki Log\n\n",
        }.items():
            path = self.root / filename
            if not path.exists():
                path.write_text(content, encoding="utf-8")

    def write_page(
        self,
        *,
        page_type: str,
        slug: str,
        title: str,
        content: str,
        sources: list[str] | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        refresh_index: bool = True,
    ) -> WikiPage:
        self._validate_slug(slug)
        self._validate_slug(page_type)

        rel_path = Path(page_type) / f"{slug}.md"
        full_path = self._safe_path(rel_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        existing = self.read_page(rel_path) if full_path.exists() else None
        today = date.today().isoformat()
        
        merged_metadata = dict(metadata or {})
        merged_metadata.update({
            "title": title,
            "type": page_type,
            "created": existing.metadata.get("created", today) if existing else today,
            "updated": today,
            "sources": sources or [],
            "tags": tags or [],
        })

        # --- REPLACED BLOCK START ---
        rendered = self._render(merged_metadata, content)
        atomic_write_text(full_path, rendered)  # Use the atomic write helper for cross-platform safety
        # --- REPLACED BLOCK END ---

        if refresh_index:
            self.refresh_index()
        
        self.append_log("update" if existing else "create", rel_path, title)
        return self.read_page(rel_path)

    def read_page(self, relative_path: str | Path) -> WikiPage:
        """Read a wiki page from its relative path (e.g., 'places/london.md')."""
        path = self._safe_path(relative_path)
        if not path.exists():
            raise FileNotFoundError(f"Page not found: {relative_path}")
            
        raw_text = path.read_text(encoding="utf-8")
        metadata, content = self._parse(raw_text)
        
        rel_str = path.relative_to(self.root).as_posix()
        return WikiPage(
            slug=path.stem,
            title=str(metadata.get("title", path.stem)),
            page_type=str(metadata.get("type", path.parent.name)),
            content=content,
            relative_path=rel_str,
            metadata=metadata,
            links=tuple(sorted(set(_LINK.findall(content)))),
        )

    def list_all_pages(self) -> Generator[WikiPage, None, None]:
        """Iterate over every valid wiki page."""
        for path in self.root.rglob("*.md"):
            if path.name in {"index.md", "log.md", "SCHEMA.md"}:
                continue
            try:
                yield self.read_page(path.relative_to(self.root))
            except Exception as e:
                logger.error(f"Error reading {path}: {e}")

    def search(self, query: str, limit: int = 10,
               plan_id: str | None = None) -> list[WikiPage]:
        """Search across metadata and content.

        Uses OR matching: a page matches if ANY non-stopword term appears
        in its title, tags, or content.  Results are ranked by the number
        of matching terms (more matches = higher rank).

        ⚠️ *plan_id* withholds **other trips'** pages from the result.

        Observed live on 2026-10-04: planning Baltimore→Raleigh cited
        ``wiki:travel:trip-fa690268d498`` — the Baltimore→Richmond page from
        the previous turn — as its evidence. Nothing was broken in the numbers
        (``plan_render`` owns those), but the citation is the provenance the
        next synthesis turn reads, and that page is searched as context.

        This was invisible until two trips existed minutes apart, because the
        pages are genuinely near-identical: same origin, same date, same
        structure. Nothing in the *content* distinguishes one journey's record
        from another's, so relevance alone cannot do it. ``write_trip_page``
        stamps ``scope: trip`` and the owning ``plan_id`` precisely so it can.

        Deliberately narrow:

        - only ``scope == "trip"`` pages are withheld, so durable knowledge
          (preferences, references, past trips the user is *asking* about)
          stays retrievable;
        - a page whose ``plan_id`` matches is always kept, so the active
          plan can still see its own record;
        - ``plan_id`` empty/``None`` returns everything, unchanged. Any
          question with no active plan keeps today's behaviour.
        """
        # Common English stop words — too short or generic to be useful
        # for matching personal facts.
        _STOP_WORDS = frozenset({
            "a", "an", "the", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can",
            "i", "me", "my", "mine", "we", "our", "ours", "you", "your",
            "yours", "he", "him", "his", "she", "her", "hers", "it",
            "its", "they", "them", "their", "theirs", "what", "which",
            "who", "whom", "whose", "that", "this", "these", "those",
            "am", "in", "on", "at", "to", "for", "of", "with", "by",
            "from", "as", "into", "about", "like", "how", "when", "where",
            "why", "not", "no", "nor", "and", "or", "but", "if", "so",
            "than", "too", "very", "just", "also", "now", "then",
            "remember", "tell", "know", "think",
        })
        terms = [
            t.casefold()
            for t in query.split()
            if t and t.casefold() not in _STOP_WORDS and len(t) > 1
        ]
        if not terms:
            return []

        active = str(plan_id or "").strip()

        def _in_scope(page: WikiPage) -> bool:
            """A trip record is visible only to the trip it records."""
            if not active:
                return True
            meta = page.metadata or {}
            if str(meta.get("scope") or "") != "trip":
                return True
            return str(meta.get("plan_id") or "") == active

        scored: list[tuple[int, WikiPage]] = []
        for page in self.list_all_pages():
            if not _in_scope(page):
                continue
            haystack = f"{page.title} {' '.join(page.metadata.get('tags', []))} {page.content}".casefold()
            hits = sum(1 for term in terms if term in haystack)
            if hits > 0:
                scored.append((hits, page))

        # Rank by most matching terms, then alphabetically
        scored.sort(key=lambda x: (-x[0], x[1].title))
        return [page for _, page in scored[:limit]]

    def get_backlinks(self, target_slug: str) -> list[str]:
        """Find all pages that link to the given slug."""
        backlinks = []
        for page in self.list_all_pages():
            if target_slug in page.links:
                backlinks.append(page.relative_path)
        return backlinks

    def refresh_index(self) -> None:
        """Regenerate index.md with category grouping and snippets."""
        grouped: dict[str, list[WikiPage]] = {}
        for page in sorted(self.list_all_pages(), key=lambda p: p.title):
            grouped.setdefault(page.page_type, []).append(page)

        lines = [f"# Wiki Index", f"Auto-generated on {date.today().isoformat()}", ""]
        for p_type, pages in sorted(grouped.items()):
            lines.extend([f"## {p_type.capitalize()}", "| Page | Summary |", "| --- | --- |"])
            for p in pages:
                # Clean up content for a one-line summary
                summary = re.sub(r"\s+", " ", p.content).strip()[:100] + "..."
                lines.append(f"| [{p.title}]({p.relative_path}) | {summary} |")
            lines.append("")
            
        (self.root / "index.md").write_text("\n".join(lines), encoding="utf-8")

    def append_log(self, operation: str, relative_path: str | Path, title: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry = f"- [{ts}] **{operation.upper()}**: [{title}]({relative_path})\n"
        with (self.root / "log.md").open("a", encoding="utf-8") as f:
            f.write(entry)

    def _safe_path(self, relative_path: str | Path) -> Path:
        candidate = (self.root / relative_path).resolve()
        if self.root not in candidate.parents and candidate != self.root:
            raise ValueError("Path traversal detected.")
        return candidate

    @staticmethod
    def _validate_slug(val: str) -> None:
        if not _PAGE_SLUG.fullmatch(val):
            raise ValueError(f"Invalid slug/type: {val}")

    @staticmethod
    def _render(metadata: dict[str, Any], content: str) -> str:
        # Using JSON inside frontmatter is a clever trick to avoid a YAML dependency
        header = "\n".join(f"{k}: {json.dumps(v)}" for k, v in metadata.items())
        return f"---\n{header}\n---\n\n{content.strip()}\n"

    @staticmethod
    def _parse(text: str) -> tuple[dict[str, Any], str]:
        if not text.startswith("---\n"):
            return {}, text
        parts = text.split("---\n", 2)
        if len(parts) < 3: return {}, text
        
        metadata = {}
        for line in parts[1].splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                try:
                    metadata[k] = json.loads(v)
                except json.JSONDecodeError:
                    metadata[k] = v
        return metadata, parts[2].strip()
    