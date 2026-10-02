"""
Process-wide Playwright browser for the Shopping Coordinator.

CoraCortex cannot fetch URLs today; this is the new capability that makes
product research possible at all.

Why async Playwright rather than its sync API: ``WebSearchSkill`` already runs
on fresh event loops, and Gradio dispatches handlers in a threadpool — the
sync API raises ``Error: It looks like you are using Playwright Sync API
inside the asyncio loop`` in exactly that situation.  The async API has no such
constraint.

Lifecycle is self-managing so ``main.py`` needs no teardown edit: lazy start on
first use, idle auto-close, and an ``atexit`` hook.

The Playwright import is deliberately *inside* :meth:`BrowserService._start`,
because importing this module must stay cheap — ``main.py`` imports the
coordinator at startup.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import threading
from typing import Any, Coroutine

logger = logging.getLogger(__name__)


_LAUNCH_ARGS = [
    "--disable-blink-features=AutomationControlled",
    "--disable-dev-shm-usage",
    "--no-sandbox",
]

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

DEFAULT_IDLE_TIMEOUT = 120.0
"""Seconds of inactivity before the browser is closed automatically."""


class BrowserService:
    """Owns an async Playwright instance, driven synchronously.

    A single instance is shared process-wide (:func:`get_browser`).
    """

    def __init__(
        self,
        *,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    ) -> None:
        self._idle_timeout = idle_timeout
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._idle_timer: threading.Timer | None = None

    # -- public API --------------------------------------------------------

    def fetch(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        wait_ms: int = 1200,
    ) -> dict[str, Any]:
        """Navigate to *url* and return ``{title, text, final_url, status}``.

        This is the synchronous entry point :class:`PageFetcher` calls when the
        cheap ``httpx`` path comes back thin.
        """
        return self.run(
            self._fetch(url, timeout=timeout, wait_ms=wait_ms),
            timeout=timeout + 15.0,
        )

    def run(self, coro: Coroutine[Any, Any, Any], timeout: float = 45.0) -> Any:
        """Run *coro* on the browser's loop from synchronous code."""
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=timeout)
        except asyncio.TimeoutError as exc:
            future.cancel()
            raise TimeoutError(
                f"Browser operation timed out after {timeout}s"
            ) from exc
        finally:
            self._touch()

    def shutdown(self) -> None:
        """Close the browser, Playwright, and the loop thread."""
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None

            loop = self._loop
            if loop is None or loop.is_closed():
                self._reset_state()
                return

            try:
                self._schedule(self._close_all())
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug("Error scheduling browser teardown: %s", exc)

            loop.call_soon_threadsafe(loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=5.0)
            try:
                loop.close()
            except Exception:  # pragma: no cover - already closed
                pass
            self._reset_state()

    # -- loop management ---------------------------------------------------

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Start the background event-loop thread if it is not running."""
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            ready = threading.Event()

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                loop.call_soon(ready.set)
                loop.run_forever()

            self._thread = threading.Thread(
                target=_runner, name="cora-browser-loop", daemon=True
            )
            self._thread.start()
            if not ready.wait(timeout=10.0) or self._loop is None:
                raise RuntimeError("Browser event loop failed to start")
            return self._loop

    def _schedule(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Schedule *coro* on the browser loop.  Caller must hold the lock."""
        loop = self._loop
        if loop is None or loop.is_closed():
            coro.close()
            return None
        return asyncio.run_coroutine_threadsafe(coro, loop)

    # -- Playwright lifecycle (runs on the browser loop) -------------------

    async def _start(self) -> Any:
        """Return a live browser, launching Playwright/Chromium if needed."""
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "Playwright is not installed. Run `pip install playwright` and "
                "`playwright install chromium`."
            ) from exc

        if self._playwright is None:
            self._playwright = await async_playwright().start()
        if self._browser is None or not self._browser.is_connected():
            self._browser = await self._playwright.chromium.launch(
                headless=True, args=_LAUNCH_ARGS
            )
            self._context = await self._browser.new_context(user_agent=_USER_AGENT)
        self._touch()
        return self._browser

    async def _close_all(self) -> None:
        """Tear down context, browser, and Playwright."""
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:  # pragma: no cover - best effort
                pass
            self._context = None
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:  # pragma: no cover - best effort
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:  # pragma: no cover - best effort
                pass
            self._playwright = None

    async def _fetch(
        self, url: str, *, timeout: float = 30.0, wait_ms: int = 1200
    ) -> dict[str, Any]:
        """Navigate and scrape one page.  Runs on the browser loop."""
        browser = await self._start()
        page = await self._context.new_page()
        try:
            await page.goto(url, timeout=timeout * 1000, wait_until="domcontentloaded")
            if wait_ms:
                await page.wait_for_timeout(wait_ms)
            return {
                "title": await page.title() or "",
                "text": await page.inner_text("body") or "",
                "final_url": page.url or url,
                "status": 200,
            }
        finally:
            try:
                await page.close()
            except Exception:  # pragma: no cover - best effort
                pass

    # -- idle management ---------------------------------------------------

    def _touch(self) -> None:
        """Mark the browser as used and restart the idle countdown."""
        if self._idle_timeout <= 0:
            return
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

        def _idle() -> None:
            logger.info(
                "Shopping browser idle for %ss — closing.", self._idle_timeout
            )
            shutdown_browser()

        self._idle_timer = threading.Timer(self._idle_timeout, _idle)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _reset_state(self) -> None:
        self._browser = None
        self._playwright = None
        self._context = None
        self._loop = None
        self._thread = None


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------

_BROWSER: BrowserService | None = None
_BROWSER_LOCK = threading.Lock()


def get_browser(idle_timeout: float | None = None) -> BrowserService:
    """Return the process-wide :class:`BrowserService`, creating it if needed.

    *idle_timeout* only applies when the instance is first created; a later
    call with a different value does not reconfigure an existing browser.
    """
    global _BROWSER
    with _BROWSER_LOCK:
        if _BROWSER is None:
            if idle_timeout is None:
                _BROWSER = BrowserService()
            else:
                _BROWSER = BrowserService(idle_timeout=idle_timeout)
        return _BROWSER


def shutdown_browser() -> None:
    """Shut down the process-wide browser.  Safe to call when never started."""
    global _BROWSER
    with _BROWSER_LOCK:
        if _BROWSER is not None:
            try:
                _BROWSER.shutdown()
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug("Browser shutdown failed: %s", exc)
        _BROWSER = None


atexit.register(shutdown_browser)