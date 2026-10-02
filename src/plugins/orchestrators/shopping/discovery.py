"""
Candidate discovery for the Shopping Coordinator.

Hybrid by design:

* **Web search** — the existing ``WebSearchSkill``, which already has provider
  failover, quota tracking, and works with no API key out of the box.
* **Retailer search** — each retailer's own search URL, via
  :mod:`.retailers`.  Direct, precise, and it survives search-engine ranking
  shifts.

Both feed a URL filter that drops search-result and category pages and dedupes
on ``netloc + path``.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse, urlunparse

from src.plugins.orchestrators.shopping.retailers import (
    BotHostility,
    RetailerProfile,
    profile_for_domain,
)

logger = logging.getLogger(__name__)


# Path fragments that indicate a listing or navigation page rather than a
# single product.  A product URL that contained these would be rare.
_LISTING_MARKERS = (
    "/search",
    "/s?",
    "/category",
    "/categories",
    "/browse",
    "/stores",
    "/store-locator",
    "/deals",
    "/brands",
    "/collections",
    "/shop",
    "/results",
    "/list",
)


def is_product_url(url: str) -> bool:
    """Is *url* plausibly a single product page?"""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False

    if parsed.scheme not in ("http", "https"):
        return False
    if not parsed.netloc:
        return False

    low_path = (parsed.path or "").lower()
    low_query = (parsed.query or "").lower()
    if any(marker in low_path for marker in _LISTING_MARKERS):
        return False
    # ``parsed.query`` has no leading '?', so match on the parameter names and
    # values a retailer's search endpoint uses.
    if any(marker in low_query for marker in ("k=", "searchterm", "q=", "ntt=")):
        return False
    # A bare domain root is a listing page, never a product.
    if not low_path.strip("/"):
        return False
    # A path with an ID-like final segment looks like a product page.
    return True


def dedupe_key(url: str) -> str:
    """Normalise *url* for dedupe: lowercased ``netloc + path``, no query.

    Tracking parameters are the main source of near-duplicate product URLs.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return url.lower()
    return urlunparse(("", parsed.netloc.lower(), parsed.path, "", "", "")).lower()


class CandidateDiscovery:
    """Resolve search queries to a ranked list of candidate product URLs."""

    def __init__(self, *, web_search_skill: Any = None) -> None:
        self._web_search = web_search_skill

    # -- main entry point --------------------------------------------------

    def find_urls(
        self,
        *,
        queries: list[str],
        profiles: list[RetailerProfile],
        max_results: int = 20,
    ) -> list[str]:
        """Return candidate product URLs, best-behaved sources first.

        Web-search results come first because they are cheap and already
        ranked; retailer search results follow, ordered by ``bot_hostility`` so
        the cheap sites are attempted before the bot-protected ones.
        """
        seen: set[str] = set()
        ordered: list[tuple[str, int]] = []  # (url, hostility rank)

        for query in queries:
            for url in self._web_search_urls(query):
                key = dedupe_key(url)
                if key in seen or not is_product_url(url):
                    continue
                seen.add(key)
                ordered.append((url, 0))

        for profile in profiles:
            rank = {
                BotHostility.LOW: 1,
                BotHostility.MEDIUM: 2,
                BotHostility.HIGH: 3,
            }.get(profile.bot_hostility, 2)
            if not profile.search_url_template:
                continue
            for query in queries[:2]:  # one or two retailer queries is plenty
                try:
                    url = profile.search_url(query)
                except (KeyError, ValueError) as exc:
                    logger.debug("Bad search template for %s: %s", profile.name, exc)
                    continue
                if not url:
                    continue
                key = dedupe_key(url)
                if key in seen:
                    continue
                seen.add(key)
                # Retailer *search* pages are listings, so they are kept as
                # leads to be filtered downstream rather than fetched directly.
                ordered.append((url, rank))

        # Web-search hits first, then LOW → MEDIUM → HIGH retailer pages.
        ordered.sort(key=lambda pair: pair[1])
        return [url for url, _ in ordered[:max_results]]

    # -- web search --------------------------------------------------------

    def _web_search_urls(self, query: str) -> list[str]:
        """Run the existing web search skill and pull URLs from the results."""
        if self._web_search is None:
            return []
        try:
            response = self._web_search.execute(query)
        except Exception as exc:
            logger.debug("Web search failed for %r: %s", query, exc)
            return []

        results = getattr(response, "results", None) or []
        urls: list[str] = []
        for item in results:
            url = getattr(item, "url", None)
            if not url and isinstance(item, dict):
                url = item.get("url")
            if url:
                urls.append(str(url))
        return urls

    # -- helpers used by the coordinator ----------------------------------

    @staticmethod
    def notes_for(url: str) -> str:
        """Retailer notes for *url*, passed through to the extraction prompt."""
        try:
            domain = urlparse(url).netloc.lower()
        except ValueError:
            return ""
        profile = profile_for_domain(domain)
        if profile is None:
            return ""
        base = f"{profile.name}: {profile.notes}"
        if profile.bot_hostility is BotHostility.HIGH:
            base += (
                " This site is bot-protected — prices are frequently absent "
                "from the page. Do not invent one; report the link only."
            )
        return base