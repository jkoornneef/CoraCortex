"""⚠️ A plan was cited as evidence for a different plan (live, 2026-10-04).

Planning Baltimore MD → Raleigh NC returned::

    Sources: [skill:road_trip_planner] [wiki:travel:trip-fa690268d498]

``trip-fa690268d498`` is the **Baltimore → Richmond** plan from the turn
before. The Raleigh plan is ``9e1d9c2701c3``. Both trips share an origin, a
date and a structure, so the Richmond page is a *legitimate relevance match* —
this is not an indexing fault, and that is exactly why it was invisible until
two plans existed minutes apart.

## Why the numbers were still right

The itinerary is rendered by ``plan_render`` from the measured ``TripPlan``;
no LLM writes a distance or a time. So the schedule was correct. But the
citation is the *provenance* the next synthesis turn reads, and that page is
searched as context. A trip record keyed on one ``plan_id`` is therefore a
slow contamination path for any later question about a different journey.

## The invariant

A ``scope: trip`` page is a record of **one specific journey**. It is not
general knowledge and it is not evidence about any other trip. It may only be
offered as context for the plan it belongs to.

No network, no LLM.
"""

from __future__ import annotations

from src.wiki.store import WikiStore


def _wiki_store(name):
    import tempfile
    from pathlib import Path

    store = WikiStore(Path(tempfile.mkdtemp(prefix= f"wiki-{name}-")) / "root")
    store.initialize()
    return store


def _write_trip_page(store, plan_id, title, origin, destination, miles):
    """Write a page exactly as ``trip_memory.write_trip_page`` does."""
    from src.plugins.skills.trip_memory import write_trip_page

    body = (
        f"# {origin} → {destination}\n\n"
        f"- **Distance:** ~{miles} mi\n"
        f"- **Driving:** ~3h 6m\n"
        f"- **Days:** 1\n\n"
        "## Day 1 — 2026-10-15\n"
        f"- {origin} → {destination}\n"
        "- Depart 2026-10-15 08:00, arrive 2026-10-15 11:21\n"
    )
    assert write_trip_page(
        store, plan_id, title=title, body=body,
        metadata={"origin": origin, "destination": destination,
                  "distance_miles": miles},
    )
    return plan_id


class TestTripPagesAreScopedToTheirOwnPlan:
    def test_the_other_trip_is_found_by_plain_search(self):
        """⚠️ The bug in one line: plain search *does* return the wrong page.

        This is not a bug in itself — the pages really are near-identical in
        wording. It is recorded because it is the reason the citation bug was
        invisible: nothing about the content distinguishes them.
        """
        store = _wiki_store("scope-a")
        richmond = _write_trip_page(
            store, "fa690268d498", "Baltimore MD to Richmond VA Road Trip",
            "Baltimore MD", "Richmond VA", 147.1)
        _write_trip_page(
            store, "9e1d9c2701c3", "Baltimore MD to Raleigh NC Road Trip",
            "Baltimore MD", "Raleigh NC", 300.2)

        hits = store.search("Plan a drive from Baltimore MD to Raleigh NC", limit=10)
        slugs = {getattr(p, "slug", "") for p in hits}
        assert f"trip-{richmond}" in slugs, (
            "the Richmond page is expected to match — that is the hazard, not "
            "a regression in search"
        )

    def test_scoped_search_excludes_every_other_trip(self):
        """The fix: retrieval may not cross a plan boundary."""
        store = _wiki_store("scope-b")
        richmond = _write_trip_page(
            store, "fa690268d498", "Baltimore MD to Richmond VA Road Trip",
            "Baltimore MD", "Richmond VA", 147.1)
        raleigh = _write_trip_page(
            store, "9e1d9c2701c3", "Baltimore MD to Raleigh NC Road Trip",
            "Baltimore MD", "Raleigh NC", 300.2)

        hits = store.search(
            "Plan a drive from Baltimore MD to Raleigh NC",
            limit=10, plan_id=raleigh,
        )
        slugs = {getattr(p, "slug", "") for p in hits}
        assert f"trip-{richmond}" not in slugs, (
            "a different trip leaked into this plan's context"
        )
        assert f"trip-{raleigh}" in slugs, (
            "the plan's own page should still be available"
        )

    def test_scoping_does_not_hide_general_knowledge(self):
        """The gate is narrow: only ``scope: trip`` pages are withheld.

        A durable page — "the user avoids Cici's", an Aruba reference — is
        exactly what retrieval is *for*, and hiding it would break the memory
        system to fix a provenance bug.
        """
        store = _wiki_store("scope-c")
        _write_trip_page(
            store, "fa690268d498", "Baltimore MD to Richmond VA Road Trip",
            "Baltimore MD", "Richmond VA", 147.1)
        store.write_page(
            page_type="travel",
            slug="trip-preferences",
            title="Travel preferences",
            content="Avoids Cici's Pizza. Prefers an early departure.",
            tags=["travel", "preferences"],
            metadata={},
            refresh_index=False,
        )

        hits = store.search(
            "Baltimore travel preferences", limit=10, plan_id="9e1d9c2701c3",
        )
        slugs = {getattr(p, "slug", "") for p in hits}
        assert "trip-preferences" in slugs, (
            "general travel knowledge must remain retrievable while a plan "
            "is active"
        )

    def test_no_active_plan_behaves_exactly_as_before(self):
        """With nothing to scope to, every page stays eligible."""
        store = _wiki_store("scope-d")
        _write_trip_page(
            store, "fa690268d498", "Baltimore MD to Richmond VA Road Trip",
            "Baltimore MD", "Richmond VA", 147.1)

        unscoped = {getattr(p, "slug", "") for p in
                    store.search("Baltimore", limit=10)}
        blank = {getattr(p, "slug", "") for p in
                 store.search("Baltimore", limit=10, plan_id="")}
        assert unscoped == blank
        assert "trip-fa690268d498" in blank


class TestDuckTypedWikiStoresStillWork:
    """``wiki_store`` is a seam, so it may not be a real ``WikiStore``.

    Adding ``plan_id`` to ``WikiStore.search`` broke
    ``tests/test_evidence_bundle.py`` with
    ``FakeWikiStore.search() got an unexpected keyword argument 'plan_id'``.
    That test double was standing in for a plugin-supplied store, and the same
    TypeError would have hit any of them in production.

    So ``search_with_wiki`` passes the keyword **only when it has a plan to
    scope by** — which is also the only time the scoping matters. With no active
    plan the call must stay exactly as it was.
    """

    def _bundle(self, store, plan_id):
        from src.rag.search import RAGSearch

        class _Empty:
            def query(self, *a, **k):
                return []

        search = RAGSearch(_Empty(), metadata_db=None)
        return search.search_with_wiki("Baltimore", wiki_store=store,
                                       plan_id=plan_id)

    def test_a_store_without_plan_id_support_is_called_plainly(self):
        import pytest

        calls = []

        class LegacyStore:
            def search(self, query, limit=10):  # no plan_id parameter
                calls.append((query, limit))
                return []

        # No active plan -> the plain one-argument call, exactly as before.
        self._bundle(LegacyStore(), plan_id="")
        assert calls == [("Baltimore", 10)]

        # An active plan on a store that cannot scope is a loud failure. The
        # alternative — catching the TypeError and falling back to an unscoped
        # search — would silently restore the cross-trip citation bug for any
        # plugin-supplied store, and do it invisibly.
        calls.clear()
        with pytest.raises(TypeError):
            self._bundle(LegacyStore(), plan_id="9e1d9c2701c3")
        assert calls == []

    def test_a_real_store_is_scoped_when_a_plan_is_active(self):
        store = _wiki_store("scope-e")
        _write_trip_page(
            store, "fa690268d498", "Baltimore MD to Richmond VA Road Trip",
            "Baltimore MD", "Richmond VA", 147.1)
        _write_trip_page(
            store, "9e1d9c2701c3", "Baltimore MD to Raleigh NC Road Trip",
            "Baltimore MD", "Raleigh NC", 300.2)

        bundle = self._bundle(store, plan_id="9e1d9c2701c3")
        ids = {w["evidence_id"] for w in bundle.wiki}
        assert "wiki:travel:trip-9e1d9c2701c3" in ids
        assert "wiki:travel:trip-fa690268d498" not in ids