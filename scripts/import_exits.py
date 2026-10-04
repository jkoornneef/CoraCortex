"""Import highway exit data from pit-stop-app.com into the local exit store.

Run this once per corridor you care about.  It is not part of the running
application: the application only ever *reads* the SQLite file this produces.

    python scripts/import_exits.py i-95 i-75
    python scripts/import_exits.py --dry-run i-95
    python scripts/import_exits.py --limit 20 i-90
    python scripts/import_exits.py --all          # every corridor (slow!)

How this behaves towards the source
-----------------------------------
The site's ``robots.txt`` allows crawling and explicitly welcomes AI crawlers,
while its usage notes describe a crawler that walked 1,400 URLs overnight and
cost the site a Google ranking demotion.  This importer is therefore built to
be a conspicuously smaller and slower visitor than that:

* **One request per second, as a floor.**  Not a default to be tuned down —
  ``min_interval_s`` is clamped so no configuration can make it faster.  A
  full I-95 import is ~900 pages, so that is ~15 minutes of patient fetching.
* **An identifying User-Agent**, as their usage expectations require.  This is
  also the only way an operator there can see who is calling.
* **Only the corridors asked for.**  A route's own road references decide what
  is imported (see ``src.llm.exits.corridors_for_route``); the config list is
  only a seed for what is ready ahead of the first drive.  Nothing is ever
  imported "in the background for later".

⚠️ Licensing: the underlying data is OpenStreetMap, under the ODbL.  An
attribution notice must accompany any use of the resulting database.  The
"worth the stop" editorial flag and the phone numbers may carry rights beyond
ODbL, which is why they are separate columns and not folded together.

Resuming
--------
Progress is recorded per corridor in the ``corpus`` table.  Re-running the
same command skips pages already stored and continues from where it stopped,
so an import interrupted at page 400 of 900 picks up at 401.  Pass ``--fresh``
to discard a corridor and start it over.
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence

# Allow running as ``python scripts/import_exits.py`` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from src.config import AppConfig  # noqa: E402
from src.llm.exit_parse import (  # noqa: E402
    ParseError,
    highway_state_from_slug,
    parse_exit_page,
)
from src.llm.exits import (  # noqa: E402
    ExitStore,
    normalise_highway,
)

log = logging.getLogger("import_exits")

#: The sitemap is ~1.7 MB of XML covering every page on the site.  It is
#: cached on disk so that a run which is resumed, or which imports a second
#: corridor, does not re-fetch it.
SITEMAP_CACHE = Path("./data/pit_stop_sitemap.xml")

_SITEMAP_LOC_RE = re.compile(r"<loc>(.*?)</loc>", re.S)

#: Transient failures worth one more try.  A 404 or a 403 is not transient —
#: retrying those just spends someone else's bandwidth.
_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class RateLimiter:
    """Enforces a minimum gap between requests.

    Sleeps *before* each request rather than after, so the first request of a
    run goes out immediately instead of waiting out an interval the user is
    already sitting through.  A small jitter keeps the cadence from looking
    machine-like, and guards against the burst that happens when a previous
    request finished faster than expected.
    """

    def __init__(self, min_interval_s: float) -> None:
        # Clamped, not merely defaulted: configuration must not be able to
        # make this faster than the rate the source is entitled to.
        self.interval = max(1.0, float(min_interval_s))
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            gap = time.monotonic() - self._last
            # Jitter is subtracted, never added, so the floor still holds.
            sleep_for = (self.interval - gap) * random.uniform(0.95, 1.0)
            if sleep_for > 0:
                time.sleep(sleep_for)
        self._last = time.monotonic()


class SourceClient:
    """Fetches pages from the source, politely and with bounded retries."""

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        *,
        timeout: float = 20.0,
        min_interval_s: float = 1.0,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._limiter = limiter or RateLimiter(min_interval_s)
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SourceClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get(self, url: str, *, retries: int = 2) -> httpx.Response | None:
        """Fetch *url*, returning ``None`` when it is genuinely unavailable.

        Retries only transient failures.  A 404 means the page does not exist
        and re-asking will not change that.
        """
        for attempt in range(retries + 1):
            self._limiter.wait()
            try:
                response = self._client.get(url)
            except httpx.HTTPError as exc:
                if attempt >= retries:
                    log.warning("giving up on %s after %d attempts: %s",
                                url, attempt + 1, exc)
                    return None
                # Back off well past the floor; a network error is not the
                # normal cadence, it is something wrong.
                time.sleep(self._limiter.interval * (2 ** attempt))
                continue

            if response.status_code in _RETRY_STATUS:
                if attempt >= retries:
                    log.warning("giving up on %s: HTTP %d",
                                url, response.status_code)
                    return None
                # Honour Retry-After when the source sends one.
                delay = self._limiter.interval * (2 ** attempt)
                retry_after = response.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(float(retry_after), 60.0))
                time.sleep(delay)
                continue

            return response

        return None


# ---------------------------------------------------------------------------
# Sitemap
# ---------------------------------------------------------------------------

def fetch_sitemap(client: SourceClient, *, refresh: bool = False) -> str:
    """Return the sitemap XML, from cache when possible.

    Cached because it is 1.7 MB and every run needs it, and because a resumed
    import should not re-fetch a document that has not changed.
    """
    if SITEMAP_CACHE.exists() and not refresh:
        try:
            cached = SITEMAP_CACHE.read_text(encoding="utf-8")
            if "<loc>" in cached:
                log.info("using cached sitemap (%d bytes)", len(cached))
                return cached
        except OSError as exc:
            log.warning("could not read cached sitemap: %s", exc)

    response = client.get(f"{client.base_url}/sitemap.xml")
    if response is None or response.status_code != 200:
        raise RuntimeError("could not fetch the sitemap")

    text = response.text
    try:
        SITEMAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        SITEMAP_CACHE.write_text(text, encoding="utf-8")
    except OSError as exc:
        # A read-only data directory must not stop the import.
        log.warning("could not cache the sitemap: %s", exc)
    return text


def exit_urls_for(sitemap_xml: str, highway: str) -> list[tuple[str, str]]:
    """Every exit URL for *highway*, as ``(slug, url)``.

    Filters on ``/guide/`` in the path *and* an ``-exit-`` suffix on the slug.
    Both are needed: the site has blog posts with ``-exit-`` in their titles
    (19,559 of the 21,109 sitemap URLs are exit pages, but a plain substring
    match also picks up the blog), and a ``/guide/`` URL without the suffix is
    a highway overview page rather than a single exit.
    """
    canonical = normalise_highway(highway)
    if canonical is None:
        raise ValueError(f"{highway!r} is not a highway this source covers")

    found: list[tuple[str, str]] = []
    for url in _SITEMAP_LOC_RE.findall(sitemap_xml):
        url = url.strip()
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        if "/guide/" not in url or "-exit-" not in slug:
            continue
        decoded = highway_state_from_slug(slug)
        if decoded is None or decoded[0] != canonical:
            continue
        found.append((slug, url))

    # Sorted so a resumed import walks the same order it did the first time.
    return sorted(set(found))


# ---------------------------------------------------------------------------
# Importing
# ---------------------------------------------------------------------------

def already_stored(store: ExitStore, highway: str) -> set[str]:
    """Slugs already in the database for *highway*.

    Used to resume.  ``Exit.key`` is ``highway|state|exit_number``, so the
    presence of a row means the page was fetched and parsed at least once.
    """
    stored: set[str] = set()
    for exit_ in store.find_corridor(highway):
        if exit_.slug:
            stored.add(exit_.slug)
    return stored


def import_corridor(
    store: ExitStore,
    client: SourceClient,
    highway: str,
    urls: Sequence[tuple[str, str]],
    *,
    max_places: int,
    fresh: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Import one corridor.  Returns counters for reporting."""
    stats = {"fetched": 0, "stored": 0, "empty": 0, "failed": 0, "skipped": 0}

    done: set[str] = set() if fresh else already_stored(store, highway)
    if done:
        log.info("%s: %d exits already stored, resuming", highway, len(done))

    todo: list[tuple[str, str]] = []
    for slug, url in urls:
        if slug in done:
            stats["skipped"] += 1
            continue
        todo.append((slug, url))
    if limit is not None:
        todo = todo[:limit]

    log.info("%s: %d pages to fetch (of %d in the sitemap)",
             highway, len(todo), len(urls))

    if dry_run:
        for slug, _ in todo[:20]:
            log.info("  would fetch %s", slug)
        if len(todo) > 20:
            log.info("  ... and %d more", len(todo) - 20)
        stats["fetched"] = len(todo)
        return stats

    store.record_status(highway, status="in_progress",
                        pages_expected=len(urls), pages_done=len(done))

    # Set when the run is abandoned because the markup moved.  Without this the
    # summary after the loop would overwrite "failed" with "partial" and hide
    # the only fact worth knowing: this corridor needs a parser fix, not a
    # resume.
    aborted = False

    for index, (slug, url) in enumerate(todo, start=1):
        decoded = highway_state_from_slug(slug)
        if decoded is None:  # pragma: no cover - filtered out in exit_urls_for
            stats["failed"] += 1
            continue
        corridor, state = decoded

        response = client.get(url)
        if response is None or response.status_code != 200:
            # A 404 is normal: the sitemap lists exits whose pages have since
            # gone.  It is counted and skipped, never retried.
            stats["failed"] += 1
            if index % 25 == 0:
                store.record_status(highway, status="in_progress",
                                    pages_expected=len(urls),
                                    pages_done=len(done) + index)
            continue

        try:
            exit_ = parse_exit_page(
                response.text,
                highway=corridor,
                state=state,
                url=url,
                max_places=max_places,
            )
        except ParseError as exc:
            stats["failed"] += 1
            log.error("%s: %s", slug, exc)
            # A parse failure means the markup moved.  Every later page will
            # fail the same way, so stop rather than spend 900 requests
            # proving it.
            log.error("stopping %s: the page shape has probably changed",
                      highway)
            store.record_status(highway, status="failed",
                                pages_expected=len(urls),
                                pages_done=len(done) + index)
            aborted = True
            break

        store.add_exit(exit_)
        stats["fetched"] += 1
        stats["empty" if not exit_.places else "stored"] += 1

        if index % 25 == 0 or index == len(todo):
            store.record_status(highway, status="in_progress",
                                pages_expected=len(urls),
                                pages_done=len(done) + index)
            log.info("%s: %d/%d (stored %d, empty %d, failed %d)",
                     highway, index, len(todo), stats["stored"],
                     stats["empty"], stats["failed"])

    if aborted:
        # Leave the "failed" status set above.  Recomputing it here would
        # overwrite the reason the run stopped with a bland "partial", and a
        # resume would then grind through the whole corridor again only to
        # fail on the first page.
        return stats

    complete = stats["failed"] == 0 and stats["stored"] + stats["empty"] >= len(todo)
    store.record_status(
        highway,
        status="complete" if complete else "partial",
        pages_expected=len(urls),
        pages_done=len(done) + stats["stored"] + stats["empty"],
    )
    # Recount so ``corpus.exit_count`` / ``place_count`` reflect the database
    # rather than staying at whatever they were.
    #
    # ⚠️ These were left at 0 after a full 883-page import, which reads as
    # "nothing was stored" while ``status`` cheerfully says ``complete``.  A
    # count of zero next to a complete status is worse than no count at all: it
    # is a confident wrong number, and it is what a caller would show a user.
    # Recounting is one indexed query, and the numbers are then true by
    # construction rather than by accumulated arithmetic across resumable runs.
    try:
        exits, places = store.recount_corridor(highway)
        log.info("%s: %d exits, %d places recorded", highway, exits, places)
    except Exception as exc:  # noqa: BLE001 — a bad recount must not fail an import
        log.warning("%s: could not recount corridor: %s", highway, exc)
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_corridor_list(args: argparse.Namespace, config: AppConfig) -> list[str]:
    """Resolve which corridors to import, in order, deduplicated."""
    if args.corridor:
        raw: Iterable[str] = args.corridor
    elif args.all:
        sitemap = Path(SITEMAP_CACHE)
        if sitemap.exists():
            raw = sorted({
                decoded[0]
                for decoded in (
                    highway_state_from_slug(u.rstrip("/").rsplit("/", 1)[-1])
                    for u in _SITEMAP_LOC_RE.findall(sitemap.read_text(encoding="utf-8"))
                    if "/guide/" in u and "-exit-" in u
                )
                if decoded is not None
            })
        else:
            log.error("--all needs the cached sitemap; run without --all first")
            return []
    else:
        raw = config.exits.normalised_corridors()

    resolved: list[str] = []
    for item in raw:
        canonical = normalise_highway(item)
        if canonical is None:
            log.warning("skipping unrecognised highway: %r", item)
            continue
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import highway exits from pit-stop-app.com.",
        epilog=(
            "Requests are rate limited to one per second and cannot be "
            "configured faster.  This is a third-party site; be a good guest."
        ),
    )
    parser.add_argument(
        "corridor", nargs="*",
        help="Highways to import, e.g. i-95 i-75.  Spellings are flexible.",
    )
    parser.add_argument("--all", action="store_true",
                        help="Import every corridor in the sitemap (slow).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many pages in each corridor.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be fetched; touch nothing.")
    parser.add_argument("--fresh", action="store_true",
                        help="Re-import even what is already stored.")
    parser.add_argument("--refresh-sitemap", action="store_true",
                        help="Ignore and re-download the cached sitemap.")
    parser.add_argument("--db", default=None,
                        help="Override the exit database path.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    config = AppConfig.from_file()
    if not config.exits.enabled:
        log.error("exits are disabled in config; nothing to do")
        return 1

    corridors = build_corridor_list(args, config)
    if not corridors:
        log.error("no corridors to import")
        return 1

    db_path = Path(args.db) if args.db else config.exits_db_path()
    log.info("exit database: %s", db_path)
    log.info("corridors: %s", ", ".join(corridors))
    if not args.dry_run:
        log.info("source data is OpenStreetMap (ODbL) — attribution required")

    store = ExitStore(db_path)
    try:
        with SourceClient(
            config.exits.base_url,
            config.exits.user_agent,
            timeout=config.exits.timeout,
            min_interval_s=config.exits.min_interval_s,
        ) as client:
            sitemap = fetch_sitemap(client, refresh=args.refresh_sitemap)
            total = {"fetched": 0, "stored": 0, "empty": 0, "failed": 0,
                     "skipped": 0}
            for highway in corridors:
                urls = exit_urls_for(sitemap, highway)
                if not urls:
                    log.warning("%s: no exit pages in the sitemap", highway)
                    continue
                stats = import_corridor(
                    store, client, highway, urls,
                    max_places=config.exits.max_places_per_exit,
                    fresh=args.fresh,
                    limit=args.limit,
                    dry_run=args.dry_run,
                )
                for key, value in stats.items():
                    total[key] += value
                log.info(
                    "%s done: %d stored, %d empty, %d failed, %d skipped",
                    highway, stats["stored"], stats["empty"],
                    stats["failed"], stats["skipped"],
                )

        log.info("total: %s", ", ".join(f"{k}={v}" for k, v in total.items()))
        if not args.dry_run:
            log.info("remember: attribute the data to OpenStreetMap (ODbL)")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
