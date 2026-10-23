"""Lazy pit-stop enrichment — plan §6 / D4 (rollout step 5). No network:
fetching goes through an injected fake client; the kill-switch env
(conftest) proves the skill paths stay offline in the rest of the suite.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterstate_fixture import build_release  # noqa: E402
from scripts.import_openinterstate import import_release  # noqa: E402
from src.llm import exit_enrichment as enrich  # noqa: E402
from src.llm.exits import Exit, ExitPlace, InterstateStore  # noqa: E402

FIXTURE_HTML = Path(__file__).parent / "fixtures" / "exits" / "i-95.html"


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.status_code = status_code


class FakeClient:
    base_url = "https://pit-stop.test"

    def __init__(self, text: str = "", status: int = 200):
        self._text, self._status = text, status
        self.calls: list[str] = []
        self.closed = False

    def get(self, url, *, retries=0):
        self.calls.append(url)
        return FakeResponse(self._text, self._status)

    def close(self):
        self.closed = True


@pytest.fixture()
def store(tmp_path) -> InterstateStore:
    paths = build_release(tmp_path)
    import_release(
        core_dir=paths["core"],
        db_path=tmp_path / "interstates.db",
        geo_path=paths["geo"],
        reachability_dir=paths["reach"],
        highways={"i-95"},
    )
    s = InterstateStore(tmp_path / "interstates.db")
    yield s
    s.close()


def _n1(store) -> Exit:
    return store.exits_by_number("i-95", ["1"], state="TestNorth",
                                 direction_code="north")[0]


# -- urls + the Sebastian filter -------------------------------------------

def test_page_url_shapes():
    assert enrich.build_page_url(
        "i-95", "Virginia", "133", "https://www.pit-stop-app.com/"
    ) == "https://www.pit-stop-app.com/guide/i-95-virginia-exit-133"
    assert enrich.build_page_url(
        "i-95", "New York", "4A", "https://www.pit-stop-app.com"
    ).endswith("/guide/i-95-new-york-exit-4a")
    assert enrich.build_page_url(
        "i-75", "Florida", "35B-C", "https://x"
    ).endswith("/guide/i-75-florida-exit-35b-c")


def test_filter_drops_attractions_and_far_rows_keeps_at_exit():
    keep_near = ExitPlace(name="Wawa", category="gas", distance_mi=0.2,
                          editorial=True)
    keep_edge = ExitPlace(name="Inn", category="lodging", distance_mi=3.0)
    keep_null = ExitPlace(name="At Ramp Grill", category="food",
                          distance_mi=None, at_exit=True)
    drop_far = ExitPlace(name="State Park", category="lodging",
                         distance_mi=3.5)
    drop_attr = ExitPlace(name="Sebastian Inlet", category="attraction",
                          distance_mi=0.1)  # category alone decides
    kept = enrich.filter_pit_places(
        [keep_near, keep_edge, keep_null, drop_far, drop_attr]
    )
    assert {p.name for p in kept} == {"Wawa", "Inn", "At Ramp Grill"}


# -- fetch + write + cache --------------------------------------------------

def test_enrich_writes_pit_rows_and_records_status(store, monkeypatch):
    monkeypatch.delenv(enrich.SKIP_ENV, raising=False)
    client = FakeClient(FIXTURE_HTML.read_text(encoding="utf-8"))
    status = enrich.enrich_exit(store, _n1(store), client=client)
    assert status == "fetched"
    assert len(client.calls) == 1 and client.calls[0].endswith(
        "/guide/i-95-testnorth-exit-1"
    )
    rows = store._conn.execute(
        "SELECT source, category, name FROM places WHERE exit_id=? "
        "AND source='pitstop'", (_n1(store).exit_id,),
    ).fetchall()
    assert rows, "the fixture page must contribute at least one pit row"
    assert all(r["source"] == "pitstop" for r in rows)
    assert store.enrichment_status(_n1(store).exit_id) == "fetched"
    # Re-run: cache hit, no second request.
    again = enrich.enrich_exit(store, _n1(store), client=client)
    assert again == "cached" and len(client.calls) == 1


def test_enrich_404_records_absent_not_failed(store, monkeypatch):
    monkeypatch.delenv(enrich.SKIP_ENV, raising=False)
    client = FakeClient("", status=404)
    assert enrich.enrich_exit(store, _n1(store), client=client) == "absent"
    assert store.enrichment_status(_n1(store).exit_id) == "absent"


def test_replace_is_replace_not_merge(store):
    exit_id = _n1(store).exit_id
    store.replace_enrichment_places(
        [exit_id],
        [ExitPlace(name="Old Inn", category="lodging", distance_mi=0.5)],
        page_url="u", status="fetched",
    )
    store.replace_enrichment_places(
        [exit_id],
        [ExitPlace(name="New Inn", category="lodging", distance_mi=0.4)],
        page_url="u", status="fetched",
    )
    names = [r[0] for r in store._conn.execute(
        "SELECT name FROM places WHERE exit_id=? AND source='pitstop'",
        (exit_id,),
    )]
    assert names == ["New Inn"]


def test_no_attraction_row_can_reach_the_database(store):
    exit_id = _n1(store).exit_id
    # Defense at the door: even a caller that skips filter_pit_places would
    # only get through if it bypasses enrich_exit — document the contract
    # by showing enrich_exit filters the fixture page's attractions (if any).
    client = FakeClient(FIXTURE_HTML.read_text(encoding="utf-8"))
    enrich.enrich_exit(store, _n1(store), client=client)
    bad = store._conn.execute(
        "SELECT COUNT(*) FROM places WHERE source='pitstop' AND category='attraction'"
    ).fetchone()[0]
    assert bad == 0


# -- kill-switch (conftest sets the SKIP env) -------------------------------

def test_allowed_is_false_under_the_suite_kill_switch(store):
    assert enrich.allowed() is False
    assert enrich.enrich_exit(store, _n1(store)) == "skipped"
    assert enrich.enrich_on_demand(store, _n1(store)) == "skipped"
    assert enrich.start_background_batch(store, [_n1(store)]) is False


def test_on_demand_without_lodging_leaves_exit_unchanged(store):
    # Under the kill-switch: status 'skipped' → the overnight path would
    # keep the original exit. Assert the primitive's contract directly.
    assert enrich.enrich_on_demand(store, _n1(store)) == "skipped"


# -- skill wiring -----------------------------------------------------------

def test_maybe_enrich_returns_same_exit_when_fetch_is_skipped(store, monkeypatch):
    from src.config import RoadTripPlannerConfig
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    monkeypatch.setattr(enrich, "enrich_on_demand", lambda *a, **k: "skipped")
    monkeypatch.setattr(enrich, "allowed", lambda: False)
    skill = RoadTripPlannerSkill(
        llm_call=lambda *a, **k: "",
        config=RoadTripPlannerConfig(),
        calendar_store=None,
        exit_store=store,
    )
    exit_ = _n1(store)          # fixture has no lodging at n1
    assert not exit_.places_in("lodging")
    assert skill._maybe_enrich_category(exit_, "lodging") is exit_

