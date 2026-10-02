"""
Page fetching for the Shopping Coordinator.

Two-stage strategy:

1. ``httpx.get`` — cheap and fast, correct for server-rendered pages and most
   retailer search results.
2. Escalate to the browser when the httpx response looks thin — too little
   text, or an obvious JS-shell marker in the body.

House conventions follow ``src/llm/currency.py``: a fixed User-Agent,
``follow_redirects=True``, and a bounded timeout.  Conversion goes through the
existing :func:`html_to_markdown`, which is a pure string→string function that
already handles tables and strips residual tags.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from src.ingestion.html_to_md import html_to_markdown

logger = logging.getLogger(__name__)

BROWSER_ENV_VAR = "CORA_SHOPPING_ENABLE_BROWSER"
"""Opt-in switch for launching a real browser.

Escalating to Playwright opens a Chromium process on the operator's desktop,
which triggers a visible permission prompt on Windows.  It must therefore never
happen implicitly: it requires either ``allow_browser=True`` passed by a caller
that genuinely needs it, or this environment variable set to a truthy value.
Tests leave both unset.
"""


def _browser_opt_in() -> bool:
    """Has the operator explicitly enabled browser escalation?"""
    return os.environ.get(BROWSER_ENV_VAR, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_USER_AGENT = "CoraCortex/1.0 (+https://github.com/coracortex)"
_DEFAULT_TIMEOUT = 20.0

# Markers that mean "the real content arrives via JavaScript".
_JS_SHELL_MARKERS = (
    "enable javascript",
    "javascript is disabled",
    "please enable js",
    "you need to enable javascript",
    "<div id=\"root\"></div>",
    "<div id='root'></div>",
    "loading...</div>",
)


@dataclass
class FetchedPage:
    """One retrieved page, already converted to text."""

    url: str
    final_url: str
    title: str
    text: str
    status: int
    method: str  # "httpx" | "browser"
    fetched_at: str
    error: str = ""
    profile_notes: str = ""
    """Retailer hints, fed to the extraction prompt."""

    @property
    def ok(self) -> bool:
        """Did we get usable text?"""
        return not self.error and bool(self.text.strip())


@dataclass
class FetchStats:
    """Counters for one discovery turn — logged to the research table."""

    httpx_attempts: int = 0
    browser_escalations: int = 0
    failures: int = 0
    thin_pages: list[str] = field(default_factory=list)


class PageFetcher:
    """Fetch pages cheaply, escalating to a real browser only when needed.

    Parameters
    ----------
    min_text_length:
        Below this many characters of extracted text, the response is treated
        as a JS shell and escalated to the browser.
    allow_browser:
        Escalate thin responses to Playwright.  Defaults to **off** unless
        ``CORA_SHOPPING_ENABLE_BROWSER`` is set — launching a browser is a
        visible, side-effecting action, so it is always opt-in.
    browser_idle_timeout:
        Seconds of browser inactivity before auto-close.  Applied when the
        process-wide browser is first created.
    """

    def __init__(
        self,
        *,
        min_text_length: int = 400,
        timeout: float = _DEFAULT_TIMEOUT,
        allow_browser: bool | None = None,
        browser_idle_timeout: float = 120.0,
    ) -> None:
        self._min_text_length = min_text_length
        self._timeout = timeout
        self._allow_browser = (
            _browser_opt_in() if allow_browser is None else allow_browser
        )
        self._browser_idle_timeout = browser_idle_timeout
        self._browser: object | None = None
        self.stats = FetchStats()

    @property
    def browser_enabled(self) -> bool:
        """Will thin responses be escalated to a real browser?"""
        return self._allow_browser

    def _get_browser(self) -> object:
        """Import and construct the browser lazily — never at module import."""
        if self._browser is None:
            from src.plugins.orchestrators.shopping.browser import get_browser

            self._browser = get_browser(idle_timeout=self._browser_idle_timeout)
        return self._browser

    def fetch(self, url: str, *, notes: str = "") -> FetchedPage:
        """Fetch *url*, escalating to the browser if the cheap path is thin.

        Never raises: transport failures are reported on the returned
        :class:`FetchedPage` so one bad URL cannot abort a discovery turn.
        """
        if not _is_http_url(url):
            return FetchedPage(
                url=url, final_url=url, title="", text="", status=0,
                method="httpx", fetched_at=_now_iso(),
                error=f"Unsupported URL scheme: {url}",
            )

        try:
            page = self._fetch_httpx(url, notes=notes)
        except Exception as exc:
            logger.debug("httpx fetch failed for %s: %s", url, exc)
            page = FetchedPage(
                url=url, final_url=url, title="", text="", status=0,
                method="httpx", fetched_at=_now_iso(), error=str(exc),
            )

        if not self._looks_thin(page):
            return page

        if not self._allow_browser:
            page.error = page.error or "thin response (browser disabled)"
            return page

        try:
            return self._fetch_browser(url, notes=notes)
        except Exception as exc:
            logger.debug("Browser fetch failed for %s: %s", url, exc)
            self.stats.failures += 1
            # Keep whatever the cheap path managed to retrieve.
            page.error = f"browser escalation failed: {exc}"
            return page

    # -- stage 1: httpx ----------------------------------------------------

    def _fetch_httpx(self, url: str, *, notes: str = "") -> FetchedPage:
        self.stats.httpx_attempts += 1
        response = httpx.get(
            url,
            timeout=self._timeout,
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=True,
        )
        text = html_to_markdown(response.text or "")
        title = _extract_title(response.text or "")
        return FetchedPage(
            url=url,
            final_url=str(response.url),
            title=title,
            text=text,
            status=response.status_code,
            method="httpx",
            fetched_at=_now_iso(),
            profile_notes=notes,
        )

    # -- stage 2: browser --------------------------------------------------

    def _fetch_browser(self, url: str, *, notes: str = "") -> FetchedPage:
        self.stats.browser_escalations += 1
        browser = self._get_browser()
        result = browser.fetch(url, timeout=self._timeout)  # type: ignore[attr-defined]
        text = result.get("text", "") or ""
        return FetchedPage(
            url=url,
            final_url=result.get("final_url", url),
            title=result.get("title", ""),
            text=text,
            status=int(result.get("status", 200)),
            method="browser",
            fetched_at=_now_iso(),
            error="" if text.strip() else "browser returned no text",
            profile_notes=notes,
        )

    # -- heuristics --------------------------------------------------------

    def _looks_thin(self, page: FetchedPage) -> bool:
        """Is this response too thin to trust without a real browser?"""
        if page.error and not page.text:
            return True
        stripped = page.text.strip()
        if len(stripped) < self._min_text_length:
            self.stats.thin_pages.append(page.url)
            return True
        low = stripped[:1500].lower()
        return any(marker in low for marker in _JS_SHELL_MARKERS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_http_url(url: str) -> bool:
    try:
        return urlparse(url).scheme in ("http", "https")
    except ValueError:
        return False


def _extract_title(html: str) -> str:
    """Pull ``<title>`` out of raw HTML without a full parse."""
    lowered = html.lower()
    start = lowered.find("<title")
    if start == -1:
        return ""
    gt = lowered.find(">", start)
    end = lowered.find("</title>", gt)
    if gt == -1 or end == -1:
        return ""
    return html[gt + 1:end].strip()[:300]


def domain_of(url: str) -> str:
    """Lowercased hostname for *url*, or ``""`` when it has none."""
    try:
        return (urlparse(url).netloc or "").lower()
    except ValueError:
        return ""