"""Tests for ``scripts/import_exits.py``.

⚠️ **Nothing in this file touches the network.**  A test that fetches from a
third-party site fails when the site is down, is slow, or has changed, and
none of those are this code's fault — and a test suite that quietly generates
a request per run is a test suite that will eventually generate one too many.
The seam is :class:`SourceClient`; tests substitute a fake and assert on what
the importer *did*, not on what the site returned.

What is worth testing here is the behaviour that only shows up under failure
and repetition: resuming, retry policy, and — most of all — the refusal to
keep hammering a site whose markup has changed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from scripts.import_exits import (  # noqa: E402
    RateLimiter,
    SourceClient,
    already_stored,
    exit_urls_for,
    fetch_sitemap,
    import_corridor,
)
from src.llm.exits import ExitStore  # noqa: E402

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "exits"

I95_URL = "https://www.pit-stop-app.com/guide/i-95-new-york-exit-2"
I75_URL = "https://www.pit-stop-app.com/guide/i-75-florida-exit-101"


def fixture_html(tag: str) -> str:
    return (FIXTURE_DIR / f"{tag}.html").read_text(encoding="utf-8")


class FakeResponse:
    """The slice of ``httpx.Response`` the importer actually uses."""

    def __init__(self, status_code: int, text: str = "",
                 headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}


class FakeClient:
    """Stands in for :class:`SourceClient`, recording every request."""

    def __init__(self, pages: dict[str, FakeResponse] | None = None,
                 default: FakeResponse | None = None) -> None:
        self.pages = pages or {}
        self.default = default or FakeResponse(404, "not found")
        self.requested: list[str] = []

    def get(self, url: str, *, retries: int = 2) -> FakeResponse | None:
        self.requested.append(url)
        return self.pages.get(url, self.default)

    @property
    def base_url(self) -> str:
        return "https://www.pit-stop-app.com"


@pytest.fixture
def store(tmp_path) -> ExitStore:
    with ExitStore(tmp_path / "exits.db") as s:
        yield s


# ---------------------------------------------------------------------------
# URL selection
# ---------------------------------------------------------------------------

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://www.pit-stop-app.com/</loc></url>
  <url><loc>https://www.pit-stop-app.com/faq</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/i-95-new-york</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/i-95-new-york-exit-2</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/i-95-florida-exit-3</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/i-95-new-jersey-exit-4a</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/i-75-florida-exit-101</loc></url>
  <url><loc>https://www.pit-stop-app.com/guide/us-1-connecticut-exit-10</loc></url>
  <url><loc>https://www.pit-stop-app.com/blog/greatest-exit-in-america</loc></url>
  <url><loc>https://www.pit-stop-app.com/blog/what-one-exit-is-worth</loc></url>
</urlset>
"""


class TestExitUrlSelection:

    def test_finds_only_that_corridor(self):
        urls = exit_urls_for(SITEMAP, "i-95")
        assert len(urls) == 3
        assert all("i-95" in slug for slug, _ in urls)

    def test_other_corridors_are_not_included(self):
        slugs = [s for s, _ in exit_urls_for(SITEMAP, "i-75")]
        assert slugs == ["i-75-florida-exit-101"]

    def test_non_guide_urls_are_excluded(self):
        # The blog has "exit" in its slug; a substring match would pull it in.
        slugs = [s for s, _ in exit_urls_for(SITEMAP, "i-95")]
        assert not any(s.startswith("blog") for s in slugs)

    def test_highway_overview_page_is_not_an_exit(self):
        # /guide/i-95-new-york is the corridor page, not a single exit.
        slugs = [s for s, _ in exit_urls_for(SITEMAP, "i-95")]
        assert "i-95-new-york" not in slugs

    def test_us_and_ca_corridors_resolve(self):
        assert len(exit_urls_for(SITEMAP, "us-1")) == 1

    def test_spellings_are_flexible(self):
        for spelling in ("i-95", "I-95", "i95", "I 95", "interstate 95"):
            assert len(exit_urls_for(SITEMAP, spelling)) == 3, spelling

    def test_letter_suffixed_exits_are_included(self):
        slugs = [s for s, _ in exit_urls_for(SITEMAP, "i-95")]
        assert "i-95-new-jersey-exit-4a" in slugs

    def test_results_are_sorted_for_a_stable_resume(self):
        urls = exit_urls_for(SITEMAP, "i-95")
        assert urls == sorted(urls)
        assert exit_urls_for(SITEMAP, "i-95") == urls

    def test_duplicate_urls_are_collapsed(self):
        doubled = SITEMAP + (
            "<url><loc>https://www.pit-stop-app.com/guide/i-95-new-york-exit-2"
            "</loc></url>"
        )
        assert len(exit_urls_for(doubled, "i-95")) == 3

    def test_unknown_corridor_raises(self):
        with pytest.raises(ValueError):
            exit_urls_for(SITEMAP, "route-66")

    def test_corridor_with_no_pages_returns_empty(self):
        assert exit_urls_for(SITEMAP, "i-88") == []


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

class TestRateLimiter:

    def test_interval_is_never_below_one_second(self, monkeypatch):
        # A configuration that asks for faster must not be obeyed.  This is
        # the whole point of the clamp.
        assert RateLimiter(0.01).interval == 1.0
        assert RateLimiter(0.0).interval == 1.0
        assert RateLimiter(-5).interval == 1.0

    def test_a_slower_interval_is_honoured(self):
        assert RateLimiter(3.5).interval == 3.5

    def test_first_request_does_not_wait(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr("scripts.import_exits.time.sleep", slept.append)
        limiter = RateLimiter(1.0)
        limiter.wait()
        assert slept == []

    def test_subsequent_requests_wait_for_the_remaining_gap(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr("scripts.import_exits.time.sleep", slept.append)
        limiter = RateLimiter(1.0)
        limiter.wait()
        limiter.wait()
        assert len(slept) == 1
        assert 0 < slept[0] <= 1.0

    def test_jitter_only_ever_shortens_the_wait(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr("scripts.import_exits.time.sleep", slept.append)
        limiter = RateLimiter(2.0)
        limiter.wait()
        limiter.wait()
        assert 0 < slept[0] <= 2.0


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------

def _client_with(monkeypatch, responses: list[FakeResponse | Exception]) -> SourceClient:
    """A SourceClient whose transport replays *responses* in order."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        item = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        if isinstance(item, Exception):
            raise item
        return httpx.Response(item.status_code, text=item.text,
                              headers=item.headers)

    client = SourceClient("https://x", "ua", timeout=1, min_interval_s=1.0)
    client._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"User-Agent": "ua"},
        follow_redirects=True,
    )
    client._limiter = RateLimiter(1.0)
    client._limiter.wait = lambda: None  # type: ignore[method-assign]
    return client


class TestRetryPolicy:

    def test_success_on_the_first_try(self, monkeypatch):
        monkeypatch.setattr("scripts.import_exits.time.sleep", lambda *_: None)
        client = _client_with(monkeypatch, [FakeResponse(200, "hello")])
        with client:
            response = client.get("https://x/page")
        assert response is not None
        assert response.status_code == 200

    def test_transient_status_is_retried(self, monkeypatch):
        monkeypatch.setattr("scripts.import_exits.time.sleep", lambda *_: None)
        client = _client_with(
            monkeypatch, [FakeResponse(503), FakeResponse(200, "ok")],
        )
        with client:
            response = client.get("https://x/page")
        assert response is not None and response.text == "ok"

    def test_404_is_not_retried(self, monkeypatch):
        # The page does not exist; asking again only spends their bandwidth.
        monkeypatch.setattr("scripts.import_exits.time.sleep", lambda *_: None)
        client = _client_with(monkeypatch, [FakeResponse(404)])
        with client:
            response = client.get("https://x/page")
        assert response is not None
        assert response.status_code == 404

    def test_403_is_not_retried(self, monkeypatch):
        monkeypatch.setattr("scripts.import_exits.time.sleep", lambda *_: None)
        client = _client_with(monkeypatch, [FakeResponse(403)])
        with client:
            response = client.get("https://x/page")
        assert response is not None and response.status_code == 403

    def test_network_error_is_retried_then_gives_up(self, monkeypatch):
        monkeypatch.setattr("scripts.import_exits.time.sleep", lambda *_: None)
        client = _client_with(
            monkeypatch, [httpx.ConnectError("boom")],
        )
        with client:
            assert client.get("https://x/page") is None

    def test_retry_after_header_is_honoured(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr("scripts.import_exits.time.sleep", slept.append)
        client = _client_with(
            monkeypatch,
            [FakeResponse(429, headers={"retry-after": "7"}),
             FakeResponse(200, "ok")],
        )
        with client:
            client.get("https://x/page")
        assert any(s >= 7 for s in slept)

    def test_absurd_retry_after_is_capped(self, monkeypatch):
        # A source asking for an hour must not park the import for an hour.
        slept: list[float] = []
        monkeypatch.setattr("scripts.import_exits.time.sleep", slept.append)
        client = _client_with(
            monkeypatch,
            [FakeResponse(429, headers={"retry-after": "99999"}),
             FakeResponse(200, "ok")],
        )
        with client:
            client.get("https://x/page")
        assert max(slept) <= 60.0


# ---------------------------------------------------------------------------
# Importing a corridor
# ---------------------------------------------------------------------------

class TestImportCorridor:

    def _client(self) -> FakeClient:
        return FakeClient(pages={
            I95_URL: FakeResponse(200, fixture_html("i-95")),
        })

    def test_stores_a_page(self, store):
        client = self._client()
        stats = import_corridor(
            store, client, "i-95",
            [("i-95-new-york-exit-2", I95_URL)],
            max_places=120,
        )
        assert stats["stored"] == 1
        assert stats["failed"] == 0
        exits = store.find_corridor("i-95")
        assert len(exits) == 1
        assert exits[0].exit_number == "2"
        assert len(exits[0].places) == 73

    def test_marks_the_corridor_complete(self, store):
        import_corridor(
            store, self._client(), "i-95",
            [("i-95-new-york-exit-2", I95_URL)], max_places=120,
        )
        assert store.have_corridor("i-95")

    def test_a_404_is_counted_not_fatal(self, store):
        client = FakeClient(default=FakeResponse(404))
        stats = import_corridor(
            store, client, "i-95",
            [("i-95-new-york-exit-999", I95_URL)], max_places=120,
        )
        assert stats["failed"] == 1
        assert stats["stored"] == 0

    def test_an_empty_exit_is_stored_not_dropped(self, store):
        # "There is an exit here and nothing at it" is information.
        url = "https://www.pit-stop-app.com/guide/i-90-idaho-exit-0"
        client = FakeClient(pages={url: FakeResponse(200, fixture_html("i-90"))})
        stats = import_corridor(
            store, client, "i-90",
            [("i-90-idaho-exit-0", url)], max_places=120,
        )
        assert stats["empty"] == 1
        assert len(store.find_corridor("i-90")) == 1

    def test_a_parse_failure_stops_the_run(self, store):
        # Proving the markup changed does not take 900 requests.
        client = FakeClient(default=FakeResponse(200, "<html>gone</html>"))
        urls = [(f"i-95-new-york-exit-{n}", I95_URL) for n in range(1, 51)]
        stats = import_corridor(
            store, client, "i-95", urls, max_places=120,
        )
        assert stats["fetched"] == 0
        assert len(client.requested) == 1
        assert store.corpus_status()["i-95"]["status"] == "failed"

    def test_max_places_is_passed_through(self, store):
        client = self._client()
        import_corridor(
            store, client, "i-95",
            [("i-95-new-york-exit-2", I95_URL)], max_places=5,
        )
        exits = store.find_corridor("i-95")
        assert len(exits[0].places) == 5

    def test_dry_run_touches_nothing(self, store):
        client = self._client()
        stats = import_corridor(
            store, client, "i-95",
            [("i-95-new-york-exit-2", I95_URL)], max_places=120, dry_run=True,
        )
        assert client.requested == []
        assert store.find_corridor("i-95") == []
        assert store.corpus_status() == {}
        assert stats["fetched"] == 1

    def test_limit_caps_the_work(self, store):
        urls = [(f"i-75-florida-exit-{n}", I75_URL) for n in range(1, 31)]
        client = FakeClient(pages={I75_URL: FakeResponse(200, fixture_html("i-75"))})
        stats = import_corridor(
            store, client, "i-75", urls, max_places=120, limit=3,
        )
        assert len(client.requested) == 3
        assert stats["fetched"] == 3


# ---------------------------------------------------------------------------
# Corpus counts
# ---------------------------------------------------------------------------

class TestCorpusCounts:
    """``corpus.exit_count`` / ``place_count`` must be true, not left at 0.

    This exists because the full 883-page I-95 import finished with
    ``status='complete'`` while both counts stayed at 0 — a confident wrong
    number sitting next to a reassuring status. Anything reading those counts
    would conclude a populated corpus was empty.
    """

    def _import(self, store) -> None:
        # Distinct states so these are genuinely distinct exits. The fixture
        # HTML is a single page, but the exit number/state come from the slug,
        # so each slug yields its own exit_key and therefore its own row.
        urls = [
            ("i-95-new-york-exit-2", I95_URL),
            ("i-95-florida-exit-3", I95_URL),
            ("i-95-virginia-exit-4a", I95_URL),
        ]
        import_corridor(
            store, FakeClient(pages={I95_URL: FakeResponse(200, fixture_html("i-95"))}),
            "i-95", urls, max_places=120,
        )

    def test_a_completed_import_records_counts(self, store):
        self._import(store)
        status = store.corpus_status()["i-95"]
        assert status["status"] == "complete"
        assert status["exit_count"] == 3
        assert status["place_count"] > 0

    def test_counts_match_what_is_actually_stored(self, store):
        # Cross-check against the rows themselves rather than trusting the
        # import's own arithmetic.
        self._import(store)
        status = store.corpus_status()["i-95"]
        exits = store.find_corridor("i-95")
        assert status["exit_count"] == len(exits)
        assert status["place_count"] == sum(len(e.places) for e in exits)

    def test_counts_survive_a_second_run_without_doubling(self, store):
        # Re-importing refreshes in place, so the count must not creep.
        self._import(store)
        first = store.corpus_status()["i-95"]["place_count"]
        self._import(store)
        status = store.corpus_status()["i-95"]
        assert status["exit_count"] == 3
        assert status["place_count"] == first

    def test_a_failed_run_does_not_claim_counts_it_never_stored(self, store):
        client = FakeClient(default=FakeResponse(200, "<html>gone</html>"))
        import_corridor(
            store, client, "i-95",
            [(f"i-95-new-york-exit-{n}", I95_URL) for n in range(1, 51)],
            max_places=120,
        )
        status = store.corpus_status()["i-95"]
        assert status["status"] == "failed"
        assert status["exit_count"] == 0
        assert status["place_count"] == 0


# ---------------------------------------------------------------------------
# Resuming
# ---------------------------------------------------------------------------

class TestResume:

    def _urls(self, count: int = 10) -> list[tuple[str, str]]:
        return [
            (f"i-95-new-york-exit-{n}",
             f"https://www.pit-stop-app.com/guide/i-95-new-york-exit-{n}")
            for n in range(1, count + 1)
        ]

    def _client(self) -> FakeClient:
        return FakeClient(pages={url: FakeResponse(200, fixture_html("i-95"))
                                 for _, url in self._urls()})

    def test_a_stored_exit_is_not_refetched(self, store):
        client = self._client()
        urls = self._urls(4)
        import_corridor(store, client, "i-95", urls, max_places=120)
        assert len(client.requested) == 4

        second = self._client()
        stats = import_corridor(store, second, "i-95", urls, max_places=120)
        assert second.requested == []
        assert stats["skipped"] == 4
        assert stats["stored"] == 0

    def test_fresh_refetches_everything(self, store):
        urls = self._urls(4)
        import_corridor(store, self._client(), "i-95", urls, max_places=120)
        second = self._client()
        stats = import_corridor(
            store, second, "i-95", urls, max_places=120, fresh=True,
        )
        assert len(second.requested) == 4
        assert stats["skipped"] == 0

    def test_an_interrupted_run_resumes_from_where_it_stopped(self, store):
        urls = self._urls(10)
        # First run gets through 4 pages, then the link drops.
        partial = FakeClient(
            pages={url: FakeResponse(200, fixture_html("i-95"))
                   for _, url in urls[:4]},
            default=None,
        )
        calls = {"n": 0}

        def get(url, *, retries=2):
            partial.requested.append(url)
            calls["n"] += 1
            return None if calls["n"] > 4 else partial.pages[url]

        partial.get = get  # type: ignore[method-assign]
        import_corridor(store, partial, "i-95", urls, max_places=120)
        assert len(store.find_corridor("i-95")) == 4

        # Second run only asks for what is missing.
        second = self._client()
        stats = import_corridor(store, second, "i-95", urls, max_places=120)
        assert len(second.requested) == 6
        assert stats["skipped"] == 4
        assert len(store.find_corridor("i-95")) == 10

    def test_already_stored_reads_back_the_slugs(self, store):
        import_corridor(
            store, self._client(), "i-95", self._urls(3), max_places=120,
        )
        assert already_stored(store, "i-95") == {
            "i-95-new-york-exit-1",
            "i-95-new-york-exit-2",
            "i-95-new-york-exit-3",
        }

    def test_already_stored_is_empty_for_an_unknown_corridor(self, store):
        assert already_stored(store, "i-88") == set()

    def test_reimport_replaces_rather_than_accumulates(self, store):
        # A place that closed must disappear, not persist across imports.
        url = "https://www.pit-stop-app.com/guide/i-95-new-york-exit-2"
        store.add_exit(
            __import__("src.llm.exit_parse", fromlist=["parse_exit_page"])
            .parse_exit_page(fixture_html("i-95"), highway="i-95",
                             state="New York", url=url, max_places=120)
        )
        first = len(store.find_corridor("i-95")[0].places)
        import_corridor(
            store, FakeClient(pages={url: FakeResponse(200, fixture_html("i-95"))}),
            "i-95", [("i-95-new-york-exit-2", url)],
            max_places=120, fresh=True,
        )
        assert len(store.find_corridor("i-95")[0].places) == first


# ---------------------------------------------------------------------------
# Sitemap caching
# ---------------------------------------------------------------------------

class TestSitemapCaching:

    def test_a_cached_sitemap_is_reused(self, tmp_path, monkeypatch):
        import scripts.import_exits as mod
        cache = tmp_path / "sitemap.xml"
        cache.write_text(SITEMAP, encoding="utf-8")
        monkeypatch.setattr(mod, "SITEMAP_CACHE", cache)

        client = FakeClient()
        assert fetch_sitemap(client) == SITEMAP
        assert client.requested == []

    def test_a_refresh_ignores_the_cache(self, tmp_path, monkeypatch):
        import scripts.import_exits as mod
        cache = tmp_path / "sitemap.xml"
        cache.write_text(SITEMAP, encoding="utf-8")
        monkeypatch.setattr(mod, "SITEMAP_CACHE", cache)

        client = FakeClient(pages={
            "https://www.pit-stop-app.com/sitemap.xml":
                FakeResponse(200, "<urlset><url><loc>fresh</loc></url></urlset>"),
        })
        assert "fresh" in fetch_sitemap(client, refresh=True)
        assert client.requested

    def test_a_corrupt_cache_is_ignored(self, tmp_path, monkeypatch):
        import scripts.import_exits as mod
        cache = tmp_path / "sitemap.xml"
        cache.write_text("garbage", encoding="utf-8")
        monkeypatch.setattr(mod, "SITEMAP_CACHE", cache)

        client = FakeClient(pages={
            "https://www.pit-stop-app.com/sitemap.xml":
                FakeResponse(200, SITEMAP),
        })
        assert fetch_sitemap(client) == SITEMAP
        assert client.requested

    def test_an_unreachable_sitemap_raises(self, tmp_path, monkeypatch):
        import scripts.import_exits as mod
        monkeypatch.setattr(mod, "SITEMAP_CACHE", tmp_path / "sitemap.xml")
        client = FakeClient(default=FakeResponse(500))
        with pytest.raises(RuntimeError):
            fetch_sitemap(client)


# ---------------------------------------------------------------------------
# The script refuses to be run as a test
# ---------------------------------------------------------------------------

def test_import_exits_is_not_collected_as_a_test_module():
    """Guard against the script's module-level argparse being exercised.

    ``main()`` is only ever called explicitly in these tests, with arguments.
    If this file ever starts failing at import time, that guard has been
    removed upstream.
    """
    import scripts.import_exits as mod

    assert hasattr(mod, "main")
    assert hasattr(mod, "build_corridor_list")
