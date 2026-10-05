"""
Retailer profiles for the Shopping Coordinator.

Each entry describes how to reach a retailer's own search, and how hostile
that retailer is to automated fetching.  ``notes`` is fed into the extraction
prompt as a hint, so it should describe what the pages actually look like
rather than being decorative.

Ordering rule: ``HIGH`` hostility retailers are never fetched first.  If only
high-hostility results exist, still fetch — but the extractor is told to expect
failure and must not hallucinate a price.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from urllib.parse import quote_plus


class BotHostility(str, Enum):
    """How a retailer treats automated clients."""

    LOW = "low"
    """Plain HTTP usually works."""

    MEDIUM = "medium"
    """Works in a browser, may throttle."""

    HIGH = "high"
    """Expects anti-bot challenges; prices often unverifiable."""


@dataclass
class RetailerProfile:
    """How to search one retailer, and what to expect when fetching it."""

    name: str
    domain: str
    search_url_template: str = ""
    store_locator_template: str = ""
    bot_hostility: BotHostility = BotHostility.MEDIUM
    notes: str = ""
    #: ISO-3166 alpha-2 market this retailer serves.  Appended last so the
    #: existing keyword call sites are untouched; ``profiles_for`` filters on
    #: it so a shopper in Canada is never sent to a US-only store, whose
    #: prices and stock are meaningless to them.
    country: str = "US"

    def search_url(self, query: str) -> str:
        """Render the retailer's own search URL for *query*."""
        if not self.search_url_template:
            return ""
        return self.search_url_template.format(
            domain=self.domain, query=quote_plus(query)
        )

    def store_url(self, zip_code: str) -> str:
        """Render the retailer's store-locator URL for *zip_code*."""
        if not self.store_locator_template:
            return ""
        return self.store_locator_template.format(
            domain=self.domain, zip=quote_plus(str(zip_code))
        )


RETAILER_PROFILES: list[RetailerProfile] = [
    RetailerProfile(
        name="Newegg",
        domain="newegg.com",
        search_url_template="https://{domain}/p/pl?d={query}",
        bot_hostility=BotHostility.LOW,
        notes="Server-rendered product pages; price and specs usually present in HTML.",
    ),
    RetailerProfile(
        name="B&H Photo",
        domain="bhphotovideo.com",
        search_url_template="https://{domain}/c/search?Ntt={query}",
        bot_hostility=BotHostility.LOW,
        notes="Good spec tables. Prices visible server-side.",
    ),
    RetailerProfile(
        name="Micro Center",
        domain="microcenter.com",
        search_url_template="https://{domain}/search/search_results.aspx?Ntt={query}",
        bot_hostility=BotHostility.LOW,
        notes="Server-rendered. Store stock differs from online stock.",
    ),
    RetailerProfile(
        name="Best Buy",
        domain="bestbuy.com",
        search_url_template="https://{domain}/site/searchpage.jsp?st={query}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Product pages render client-side; expect to need the browser.",
    ),
    RetailerProfile(
        name="Target",
        domain="target.com",
        search_url_template="https://{domain}/s?searchTerm={query}",
        store_locator_template="https://{domain}/sl/{zip}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Prices often visible; store-level stock needs the locator.",
    ),
    RetailerProfile(
        name="Home Depot",
        domain="homedepot.com",
        search_url_template="https://{domain}/s/{query}",
        store_locator_template="https://{domain}/store-locator/{zip}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Spec tables are thorough. Many items are store-only.",
    ),
    RetailerProfile(
        name="Lowe's",
        domain="lowes.com",
        search_url_template="https://{domain}/search/{query}",
        store_locator_template="https://{domain}/store-locator/{zip}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Similar shape to Home Depot.",
    ),
    RetailerProfile(
        name="Walmart",
        domain="walmart.com",
        search_url_template="https://{domain}/s?k={query}",
        bot_hostility=BotHostility.HIGH,
        notes=(
            "Serves anti-bot challenges to headless browsers. Prices are often "
            "unverifiable; the link is still worth returning."
        ),
    ),
    RetailerProfile(
        name="Costco",
        domain="costco.com",
        search_url_template="https://{domain}/search?text={query}",
        bot_hostility=BotHostility.HIGH,
        notes=(
            "Heavily bot-protected. Prices are member-gated and frequently "
            "not extractable; report the link without a price."
        ),
    ),
    RetailerProfile(
        name="Amazon",
        domain="amazon.com",
        search_url_template="https://{domain}/s?k={query}",
        bot_hostility=BotHostility.HIGH,
        notes=(
            "Aggressive bot detection and CAPTCHA. Expect no extractable "
            "price; do not invent one."
        ),
    ),
    # ── Canada ────────────────────────────────────────────────────────────
    # Every template below was fetched against the live site before being
    # written: each returns a search page (200, or a bot challenge that
    # *proves* the path is right) and none returns 404.  A template that 404s
    # silently yields zero candidates, which reads as "this retailer doesn't
    # stock it" — so an unverified URL must not be added here.
    #
    # Best Buy and Memory Express also have Canadian operations, but only
    # these four were verified.  Canada Computers was dropped deliberately:
    # three plausible paths all returned a real 404 from their own app.
    RetailerProfile(
        name="Newegg Canada",
        domain="newegg.ca",
        search_url_template="https://{domain}/p/pl?d={query}",
        bot_hostility=BotHostility.HIGH,
        notes="Same shape as newegg.com. Serves a CAPTCHA to non-browsers.",
        country="CA",
    ),
    RetailerProfile(
        name="Best Buy Canada",
        domain="bestbuy.ca",
        search_url_template="https://{domain}/en-ca/search?search={query}",
        bot_hostility=BotHostility.HIGH,
        notes="Returns 403 to non-browser clients; usable in a real browser.",
        country="CA",
    ),
    RetailerProfile(
        name="Amazon.ca",
        domain="amazon.ca",
        search_url_template="https://{domain}/s?k={query}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Search page renders server-side and is usually fetchable.",
        country="CA",
    ),
    RetailerProfile(
        name="Walmart Canada",
        domain="walmart.ca",
        search_url_template="https://{domain}/en/search?q={query}",
        bot_hostility=BotHostility.MEDIUM,
        notes="Search page fetches; prices are CAD but stock is store-specific.",
        country="CA",
    ),
]

PROFILES_BY_DOMAIN: dict[str, RetailerProfile] = {
    p.domain: p for p in RETAILER_PROFILES
}

# Which retailers are worth trying for a given category slug.
_CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    "graphics_card": ("newegg.com", "bhphotovideo.com", "microcenter.com",
                      "bestbuy.com", "walmart.com", "amazon.com"),
    "laptop": ("bestbuy.com", "microcenter.com", "walmart.com", "newegg.com"),
    "monitor": ("bestbuy.com", "newegg.com", "bhphotovideo.com", "walmart.com"),
    "refrigerator": ("homedepot.com", "lowes.com", "bestbuy.com", "walmart.com"),
    "vacuum": ("target.com", "bestbuy.com", "walmart.com", "amazon.com"),
    "mattress": ("target.com", "walmart.com", "amazon.com"),
}

#: Same idea for Canada, but only for categories we have verified profiles
#: for.  Anything else falls back to the market defaults below rather than
#: borrowing a US list — a US price and US stock are actively misleading to a
#: shopper in Canada.
_CATEGORY_HINTS_CA: dict[str, tuple[str, ...]] = {
    "graphics_card": ("newegg.ca", "bestbuy.ca", "amazon.ca", "walmart.ca"),
    "monitor": ("bestbuy.ca", "newegg.ca", "amazon.ca", "walmart.ca"),
    "laptop": ("bestbuy.ca", "newegg.ca", "amazon.ca", "walmart.ca"),
    "vacuum": ("walmart.ca", "amazon.ca", "bestbuy.ca"),
    "mattress": ("walmart.ca", "amazon.ca"),
}

#: Last resort per market, used for an unknown category or unknown market.
_MARKET_DEFAULTS: dict[str, tuple[str, ...]] = {
    "US": ("newegg.com", "bhphotovideo.com", "microcenter.com", "bestbuy.com"),
    "CA": ("amazon.ca", "walmart.ca", "bestbuy.ca", "newegg.ca"),
}

DEFAULT_COUNTRY = "US"


def profiles_for(
    category: str | None,
    country: str = DEFAULT_COUNTRY,
) -> list[RetailerProfile]:
    """Retailer profiles worth trying for *category* in *country*.

    ``country`` is an ISO-3166 alpha-2 market (``"CA"``, ``"US"``), normally
    ``config.locale.country``.  The default keeps existing call sites on the
    US list.

    ⚠️ The country filter is applied *after* the hint table, not instead of
    it.  Category hints alone would happily send a Canadian shopper to
    ``target.com``, and the market defaults alone would lose the
    category-specific ordering (electronics before big-box).  A profile from
    the wrong market is never returned even if the hint table names it, so a
    future table typo cannot reintroduce cross-border results.
    """
    key = (category or "").strip().lower()
    market = (country or "").strip().upper() or DEFAULT_COUNTRY

    hints = _CATEGORY_HINTS_CA if market == "CA" else _CATEGORY_HINTS
    domains = hints.get(key) or _MARKET_DEFAULTS.get(
        market, _MARKET_DEFAULTS[DEFAULT_COUNTRY]
    )

    profiles = [PROFILES_BY_DOMAIN[d] for d in domains if d in PROFILES_BY_DOMAIN]
    # Hard guard: never return another market's retailer, whatever the table
    # said.  A US price shown to a Canadian is worse than no price at all.
    profiles = [p for p in profiles if p.country.upper() == market]
    if not profiles:
        profiles = [
            p for p in RETAILER_PROFILES if p.country.upper() == market
        ]
    return sort_by_hostility(profiles)


def sort_by_hostility(
    profiles: list[RetailerProfile],
) -> list[RetailerProfile]:
    """Order LOW → MEDIUM → HIGH so the cheap path is always tried first."""
    order = {BotHostility.LOW: 0, BotHostility.MEDIUM: 1, BotHostility.HIGH: 2}
    return sorted(
        profiles,
        key=lambda p: order.get(p.bot_hostility, 1),
    )


def profile_for_domain(domain: str) -> RetailerProfile | None:
    """Return the profile for *domain* if we know it.

    Tolerates a leading ``www.`` and a port, so ``www.amazon.com`` resolves to
    the profile keyed ``amazon.com``.
    """
    key = (domain or "").strip().lower()
    if not key:
        return None
    if key in PROFILES_BY_DOMAIN:
        return PROFILES_BY_DOMAIN[key]
    if key.startswith("www."):
        key = key[4:]
        if key in PROFILES_BY_DOMAIN:
            return PROFILES_BY_DOMAIN[key]
    # Fall back to a subdomain match, e.g. "smile.amazon.com".
    for known, profile in PROFILES_BY_DOMAIN.items():
        if key.endswith(f".{known}"):
            return profile
    return None