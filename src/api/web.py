from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from src.channels.web import WebChatAdapter
from src.health import check_all

logger = logging.getLogger(__name__)


class _RateLimiter:
    """Simple sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window
        self._hits[key] = [t for t in self._hits[key] if t > cutoff]
        if len(self._hits[key]) >= self.max_requests:
            return False
        self._hits[key].append(now)
        return True


def create_web_server(
    adapter: WebChatAdapter,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    api_key: str = "",
    max_body_bytes: int = 4 * 1024 * 1024,
    rate_limit: int = 30,
    rate_window: int = 60,
    config: Any = None,
    chroma_client: Any = None,
    scheduler: Any = None,
) -> ThreadingHTTPServer:
    """Create a small JSON HTTP server around the shared web adapter.

    Parameters
    ----------
    api_key:
        When non-empty, ``POST /chat`` requires a matching ``Authorization: Bearer <key>``
        header.  ``GET /health`` is always unauthenticated.
    """
    use_auth = bool(api_key)

    class Handler(BaseHTTPRequestHandler):
        # ---- helpers ----

        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            """Return True if auth is valid (or not required)."""
            if not use_auth:
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and auth[7:] == api_key:
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        # ---- routes ----

        def do_GET(self):
            if self.path == "/health":
                report = check_all(
                    config=config,
                    chroma_client=chroma_client,
                    scheduler=scheduler,
                )
                status_code = 200 if report.overall.value == "ok" else 503
                self._send_json(status_code, report.to_dict())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/chat":
                self._send_json(404, {"error": "not found"})
                return

            # --- Auth ---
            if not self._check_auth():
                return

            # --- Rate limit ---
            client_ip = self.client_address[0]
            limiter = getattr(self.server, "_rate_limiter", None)
            if limiter and not limiter.allow(client_ip):
                logger.warning("Rate limit exceeded for %s", client_ip)
                self._send_json(429, {"error": "rate limit exceeded"})
                return

            # --- Request size limit ---
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > max_body_bytes:
                self._send_json(413, {"error": f"Request too large (max {max_body_bytes} bytes)"})
                return

            try:
                raw = self.rfile.read(content_length)
                payload = json.loads(raw)
                result = adapter.handle(payload)
            except (ValueError, json.JSONDecodeError) as exc:
                logger.warning("Bad request: %s", exc)
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                logger.exception("Internal error handling /chat")
                self._send_json(500, {"error": "internal server error"})
                return

            self._send_json(200, result)

        def log_message(self, format, *args):
            logger.debug(format, *args)

    server = ThreadingHTTPServer((host, port), Handler)
    server._rate_limiter = _RateLimiter(
        max_requests=rate_limit, window_seconds=rate_window,
    )
    logger.info("Web server listening on %s:%d (auth=%s)", host, port, "on" if use_auth else "off")
    return server
