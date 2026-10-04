"""Trip-scoped memory: wiki pages, one per trip, plus a durable all-trips page.

Why this exists, and why it is not ``memory.json``
-------------------------------------------------
The shared memory store is a flat key/value bag about the *user*. It has no
notion of a second trip: ``apply_llm_reply`` merges into one JSON dict and
replaces ``memory.md`` wholesale, so a second trip silently overwrites the
first. That is not a bug to be filtered — it is a shape that cannot hold two
trips, so trying to make it hold two is the wrong fix.

So trip content does not go there. It goes to the wiki, which already gives
every page a type, a slug, tags, metadata and full-text ``search()``, and
which the rest of the system reads on purpose rather than by accident.

Two levels, deliberately:

``trip`` page
    ``travel/trip-<plan_id>.md`` — what happened on *this* trip. Route, dates,
    the hotels actually chosen, the venues actually visited. Scoped to one
    ``plan_id``, so two trips never collide.

all-trips page
    ``travel/trip-preferences.md`` — durable preferences learned across trips.
    "Likes museums", "prefers an early start", "the Fairfield Inn was a
    mistake". This is the one the ranking code reads, because a preference is
    exactly the kind of thing that should survive every trip.

The split matters: a preference outlives the trip that taught it, and a trip
detail is worthless once the trip is over. Putting both in one place is how
you end up ranking hotels using the specific address of a hotel from last
February.

⚠️ Nothing here writes to ``memory.json`` or ``memory.md``. That segregation is
the point — see ``memories/user/currency-and-plugin-boundary.md``. The trip
planner is a *plugin*; it must not clutter the main system, and the main
system must not leak into the trip.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

#: Wiki page type for all travel content. Already in use by the auto-promote
#: path (``_persist_personal_statement`` and the wiki promote job), so trip
#: pages land beside existing travel notes rather than in a parallel tree.
PAGE_TYPE = "travel"

#: The durable, cross-trip preferences page. A fixed slug, because it is one
#: page forever — not one page per trip.
PREFERENCES_SLUG = "trip-preferences"

#: Tag marking a page as belonging to one specific trip, so
#: ``list_pages(page_type=...)`` and RAG metadata filters can separate the two
#: levels without parsing slugs.
TRIP_TAG = "road-trip"

_SLUG_SAFE = re.compile(r"[^a-z0-9]+")


def trip_slug(plan_id: str) -> str:
    """A stable wiki slug for *plan_id*.

    Derived from the plan id rather than the route, because the route is what
    the user changes — "add a stop", "make it two days" — and a page whose
    name moves every time the plan is edited cannot be linked to or revised.
    """
    cleaned = _SLUG_SAFE.sub("-", str(plan_id or "").strip().lower()).strip("-")
    return f"trip-{cleaned}" if cleaned else "trip-unidentified"


def preferences_path() -> str:
    """Repo-relative path of the durable preferences page.

    ⚠️ **The ``.md`` suffix is required.** ``WikiStore.read_page`` takes a
    *file* path, not a slug — ``write_page`` reads the page back by
    ``Page.relative_path``, which includes the extension. Passing the bare
    slug raises ``FileNotFoundError`` even though the page exists, which reads
    exactly like "the write failed" and sent me looking in the wrong place.
    """
    return f"{PAGE_TYPE}/{PREFERENCES_SLUG}.md"


def trip_path(plan_id: str) -> str:
    """Repo-relative path of one trip's own page. See :func:`preferences_path`."""
    return f"{PAGE_TYPE}/{trip_slug(plan_id)}.md"


# ---------------------------------------------------------------------------
# Durable preferences — the page ranking reads
# ---------------------------------------------------------------------------


def read_preferences(wiki_store: Any) -> list[str]:
    """The durable likes/dislikes, one per line.

    Returns ``[]`` when the page does not exist yet — a first trip has no
    preferences, which is a normal state and not an error.
    """
    if wiki_store is None:
        return []
    try:
        page = wiki_store.read_page(preferences_path())
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001 — a missing read must not break a trip
        logger.warning("Could not read trip preferences: %s", exc)
        return []
    return [line.strip("- ").strip() for line in page.content.splitlines()
            if line.strip().startswith("-")]


_PREFERENCES_HEADER = (
    "# Travel preferences\n\n"
    "Durable likes and dislikes, learned across trips. Read by the road-trip "
    "planner when ranking hotels, attractions and restaurants.\n\n"
)

_PREFERENCES_EMPTY = (
    "# Travel preferences\n\n"
    "Durable likes and dislikes, learned across trips. None recorded yet.\n"
)


def write_preferences(wiki_store: Any, lines: list[str], *, title: str = "Travel preferences") -> bool:
    """Replace the durable preferences page. Returns ``True`` if written.

    Best-effort like the plan store: a wiki that cannot be written must not
    fail the trip that produced the learning.
    """
    if wiki_store is None:
        return False
    kept = [line for line in lines if line and line.strip()]
    if kept:
        body = "".join(f"- {line.strip()}\n" for line in kept)
        content = _PREFERENCES_HEADER + body
    else:
        content = _PREFERENCES_EMPTY
    try:
        wiki_store.write_page(
            page_type=PAGE_TYPE,
            slug=PREFERENCES_SLUG,
            title=title,
            content=content,
            tags=[TRIP_TAG, "preferences"],
            metadata={"scope": "all-trips"},
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write trip preferences: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Per-trip page — the trip's own record
# ---------------------------------------------------------------------------


def write_trip_page(
    wiki_store: Any,
    plan_id: str,
    *,
    title: str,
    body: str,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Record *this* trip's own details on a page scoped to its ``plan_id``.

    Never touches the preferences page — a trip detail is not a preference, and
    letting one leak into the other is how "the Fairfield Inn on Route 1" ends
    up steering a ranking three states away.
    """
    if wiki_store is None or not plan_id:
        return False
    meta = {"scope": "trip", "plan_id": plan_id}
    meta.update(metadata or {})
    try:
        wiki_store.write_page(
            page_type=PAGE_TYPE,
            slug=trip_slug(plan_id),
            title=title,
            content=body,
            tags=[TRIP_TAG, "trip-detail"],
            metadata=meta,
            refresh_index=False,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — persistence is not the answer
        logger.warning("Could not write trip page for %s: %s", plan_id, exc)
        return False


def read_trip_page(wiki_store: Any, plan_id: str) -> str:
    """This trip's own page content, or ``""`` when there is none yet."""
    if wiki_store is None or not plan_id:
        return ""
    try:
        return wiki_store.read_page(trip_path(plan_id)).content
    except FileNotFoundError:
        return ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read trip page for %s: %s", plan_id, exc)
        return ""
