"""Lazy per-exit pit-stop enrichment (plan §6, rollout step 5).

OpenInterstate is the skeleton — every exit, coordinates, ranked links,
reachability. pit-stop is fetched **only for exits an itinerary actually
touches**, at 1 req/s, cached in ``data/interstates.db`` (``places`` rows
with ``source='pitstop'`` + the ``enrichment`` status table). No crawl, no
sitemap: the URL is built from the store's own
``(highway, state, exit_number)``.

The distance filter is mandatory and runs **at write time** (plan §6,
field-verified): pit-stop's attraction radius padded sights 4–16 mi from
the named exit (Sebastian Inlet, Canaveral), and its flat "distance from
exit" ignores interchange topology (Florence's cloverleaf). So:

* ``attraction`` rows are **dropped entirely** — they come back only via
  an explicit on-request path in a later step if ever;
* any row whose ``distance_mi`` exceeds :data:`FILTER_MI` is dropped;
* ``distance_mi IS NULL`` means "at the exit" on the source — kept.

Never on a hot path as a blocking call: the overnight gap-fill waits at
most :data:`DEMAND_BUDGET_S` (D4) and answers from OpenInterstate alone
when the fetch misses; the itinerary batch runs in a daemon thread.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

logger = logging.getLogger(__name__)

#: Same kill-switch family as the bootstrap (tests/conftest sets it).
SKIP_ENV = "CORA_SKIP_OPENINTERSTATE_BOOTSTRAP"

#: On-demand wait ceiling (D4: "wait 3 seconds").
DEMAND_BUDGET_S = 3.0

#: Enrichment rows further than this from the exit are dropped (plan §6).
FILTER_MI = 3.0
FILTER_M = FILTER_MI * 1609.344

#: Cap for the background itinerary batch — 40 exits is a typical trip's
#: shortlist-plus-boundaries, and 40 s at 1 req/s is polite to the source.
BATCH_LIMIT = 40

_BATCH_LOCK = threading.Lock()
_BATCH_THREAD: threading.Thread | None = None


def allowed() -> bool:
    """False under the test-suite kill-switch or when enrichment is off."""
    if os.environ.get(SKIP_ENV, "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        from src.config import AppConfig

        exits = AppConfig.from_file().exits
        if not getattr(exits, "enrich_enabled", True):
            return False
        return bool(exits.enabled)
    except Exception:  # noqa: BLE001 — enrichment is never load-bearing
        return False


def _cfg() -> Any:
    from src.config import AppConfig

    return AppConfig.from_file().exits


# ---------------------------------------------------------------------------
# URLs and the filter
# ---------------------------------------------------------------------------

def state_slug(state: str) -> str:
    return "-".join(str(state or "").split()).strip("-").lower()


def number_slug(exit_number: str) -> str:
    # Sitemap shapes: 'exit-4a', 'exit-205ab', 'exit-35b-c'. Letters go
    # lowercase, spaces collapse; hyphens inside the number survive.
    return "-".join(str(exit_number or "").split()).strip("-").lower()


def build_page_url(highway: str, state: str, exit_number: str,
                   base_url: str) -> str:
    """``…/guide/i-95-virginia-exit-133`` — constructible, no sitemap needed."""
    return (
        f"{str(base_url).rstrip('/')}/guide/"
        f"{highway}-{state_slug(state)}-exit-{number_slug(exit_number)}"
    )


def filter_pit_places(places: Iterable[Any]) -> list[Any]:
    """Apply plan §6's distance filter. Run at write time — filtered rows
    are the only pit-stop rows that ever reach the database, so every
    reader (``Exit.places``, ``candidates_for``, stay offers) is covered
    without a second filter to forget."""
    kept: list[Any] = []
    for place in places:
        if str(getattr(place, "category", "") or "") == "attraction":
            continue  # field-verified padding: 4–16 mi "attractions"
        distance_mi = getattr(place, "distance_mi", None)
        if distance_mi is not None and float(distance_mi) > FILTER_MI:
            continue
        kept.append(place)
    return kept


# ---------------------------------------------------------------------------
# Fetch + write
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def enrichment_status(store: Any, exit_id: str) -> str:
    row = store.enrichment_status(exit_id)
    return str(row or "")


def enrich_exit(
    store: Any,
    exit_: Any,
    *,
    client: Any = None,
    force: bool = False,
    timeout_s: float | None = None,
) -> str:
    """Fetch, parse, filter and cache one exit's pit-stop page.

    *exit_* needs ``exit_id``/``highway``/``state``/``exit_number`` (any row
    from the interstate store). Returns a status:
    ``cached`` | ``fetched`` | ``absent`` (404 or no such exit in store) |
    ``failed`` | ``skipped`` (disallowed) | ``blocked`` (client error).
    Never raises — advice is never load-bearing on this fetch.
    """
    highway = str(getattr(exit_, "highway", "") or "")
    state = str(getattr(exit_, "state", "") or "")
    number = str(getattr(exit_, "exit_number", "") or "")
    targets = store.exits_by_number(highway, [number], state=state)
    targets = [t for t in targets if t.exit_id]
    if not targets:
        return "absent"

    if not force and all(
        enrichment_status(store, t.exit_id) in ("fetched", "absent")
        for t in targets
    ):
        return "cached"

    if client is None:
        if not allowed():
            return "skipped"
        cfg = _cfg()
        client = _make_client(cfg, timeout_s)
        owns_client = True
    else:
        owns_client = False

    url = build_page_url(highway, state, number, cfg_base(client))
    try:
        response = client.get(url, retries=0)
        if response is None or getattr(response, "status_code", 0) != 200:
            _record(store, targets, status="absent", page_url=url)
            return "absent"
        from src.llm.exit_parse import ParseError, parse_exit_page

        try:
            parsed = parse_exit_page(
                response.text, highway=highway, state=state, url=url,
                max_places=int(getattr(cfg_safe(), "max_places_per_exit", 120)),
            )
        except ParseError as exc:
            logger.info("pit-stop parse failed for %s: %s", url, exc)
            _record(store, targets, status="failed", page_url=url)
            return "failed"
        kept = filter_pit_places(parsed.places)
        store.replace_enrichment_places(
            [t.exit_id for t in targets], kept, page_url=url, status="fetched",
        )
        return "fetched"
    except Exception as exc:  # noqa: BLE001 — network/parse never crash a plan
        logger.info("enrichment failed for %s: %s", highway, exc)
        _record(store, targets, status="failed", page_url=url)
        return "failed"
    finally:
        if owns_client:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass


def cfg_base(client: Any) -> str:
    return str(getattr(client, "base_url", "") or "")


def cfg_safe() -> Any:
    try:
        return _cfg()
    except Exception:  # noqa: BLE001
        class _D:
            max_places_per_exit = 120
        return _D()


def _make_client(cfg: Any, timeout_s: float | None) -> Any:
    return SourceClient(
        str(cfg.base_url),
        str(cfg.user_agent),
        timeout=float(timeout_s if timeout_s is not None else cfg.timeout),
        min_interval_s=float(cfg.min_interval_s),
    )


def _record(store: Any, targets: Sequence[Any], *, status: str, page_url: str) -> None:
    store.record_enrichment(
        [t.exit_id for t in targets], status=status, page_url=page_url,
    )


# ---------------------------------------------------------------------------
# Entry points: budgeted on-demand + background batch
# ---------------------------------------------------------------------------

def enrich_on_demand(store: Any, exit_: Any) -> str:
    """D4: one exit, bounded wall-clock. Opens with a fresh client so the
    first request has no rate-limit wait, timeout pinned to the budget."""
    if not allowed():
        return "skipped"
    started = time.monotonic()
    try:
        cfg = _cfg()
        client = _make_client(cfg, timeout_s=max(1.0, DEMAND_BUDGET_S - 0.5))
        try:
            return enrich_exit(store, exit_, client=client)
        finally:
            client.close()
            elapsed = time.monotonic() - started
            if elapsed > DEMAND_BUDGET_S:
                logger.info("enrichment on-demand took %.1fs (budget %.0fs)",
                            elapsed, DEMAND_BUDGET_S)
    except Exception as exc:  # noqa: BLE001
        logger.info("on-demand enrichment failed: %s", exc)
        return "failed"


def start_background_batch(store: Any, exits: Iterable[Any]) -> bool:
    """Enrich up to :data:`BATCH_LIMIT` itinerary exits in a daemon thread.

    Fire-and-forget from the projection memo (the moment the trip's exits
    are first known): the plan does not wait for it; later renders see the
    cached rows. Shared client = shared 1 req/s limiter.
    """
    if not allowed():
        return False
    wanted: list[Any] = []
    seen: set[str] = set()
    for exit_ in exits:
        key = "|".join((
            str(getattr(exit_, "highway", "")),
            str(getattr(exit_, "state", "")),
            str(getattr(exit_, "exit_number", "")),
        ))
        if key in seen or not getattr(exit_, "exit_number", ""):
            continue
        seen.add(key)
        wanted.append(exit_)
    if not wanted:
        return False
    if len(wanted) > BATCH_LIMIT:
        # Even stride across the route so boundary exits survive the cut.
        stride = len(wanted) / float(BATCH_LIMIT)
        wanted = [wanted[int(i * stride)] for i in range(BATCH_LIMIT)]

    with _BATCH_LOCK:
        global _BATCH_THREAD
        if _BATCH_THREAD is not None and _BATCH_THREAD.is_alive():
            return False

        def worker() -> None:
            try:
                cfg = _cfg()
                with _make_client(cfg, timeout_s=None) as client:
                    for exit_ in wanted:
                        enrich_exit(store, exit_, client=client)
                logger.info("background enrichment done (%d exits)", len(wanted))
            except Exception:  # noqa: BLE001
                logger.exception("background enrichment failed")

        _BATCH_THREAD = threading.Thread(
            target=worker, name="pitstop-enrichment", daemon=True,
        )
        _BATCH_THREAD.start()
        return True


def wait_for_batch(timeout: float | None = None) -> bool:
    with _BATCH_LOCK:
        thread = _BATCH_THREAD
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


# ---------------------------------------------------------------------------
# Polite fetch client (moved from the deleted crawl script, step 7)
# ---------------------------------------------------------------------------

#: Transient failures worth one more try.  A 404 or 403 is not transient —
#: retrying those just spends someone else's bandwidth.
_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class RateLimiter:
    """Enforces a minimum gap between requests.

    Sleeps *before* each request rather than after, so the first request of
    a run goes out immediately instead of waiting out an interval the user
    is already sitting through.  A small jitter keeps the cadence from
    looking machine-like, and guards against the burst that happens when a
    previous request finished faster than expected.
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
                    logger.warning(
                        "giving up on %s after %d attempts: %s",
                        url, attempt + 1, exc,
                    )
                    return None
                # Back off well past the floor; a network error is not the
                # normal cadence, it is something wrong.
                time.sleep(self._limiter.interval * (2 ** attempt))
                continue

            if response.status_code in _RETRY_STATUS:
                if attempt >= retries:
                    logger.warning(
                        "giving up on %s: HTTP %d", url, response.status_code,
                    )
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
