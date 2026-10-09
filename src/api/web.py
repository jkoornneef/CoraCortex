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


def _todo_dict(item: Any) -> dict:
    """Serialise a TodoItem for JSON responses."""
    return {
        "todo_id": item.todo_id,
        "title": item.title,
        "description": item.description,
        "priority": item.priority.value,
        "status": item.status.value,
        "due_date": item.due_date or "",
        "tags": list(item.tags),
        "created_at": item.created_at,
        "updated_at": item.updated_at,
        "completed_at": item.completed_at,
        "scope": getattr(item, "scope", "user"),
        "target_list": getattr(item, "target_list", None) or "",
        "external_source": item.external_source or "internal",
    }


def _event_dict(evt: Any) -> dict:
    """Serialise a CalendarEvent for JSON responses."""
    return {
        "event_id": evt.event_id,
        "summary": evt.summary,
        "description": evt.description,
        "location": evt.location,
        "start_time": evt.start_time,
        "end_time": evt.end_time,
        "all_day": evt.all_day,
        "calendar_id": evt.calendar_id,
        "tags": list(evt.tags),
        "created_at": evt.created_at,
        "timezone": getattr(evt, "timezone", "UTC"),
        "scope": getattr(evt, "scope", "user"),
        "external_source": evt.external_source or "internal",
    }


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
    allowed_origins: Any = ("*",),
    max_body_bytes: int = 4 * 1024 * 1024,
    rate_limit: int = 30,
    rate_window: int = 60,
    config: Any = None,
    chroma_client: Any = None,
    scheduler: Any = None,
    todo_store: Any = None,
    calendar_store: Any = None,
    web_root: str = "",
    choice_provider: Optional[Callable[[], Optional[dict]]] = None,
    choice_handler: Optional[Callable[[str], str]] = None,
) -> ThreadingHTTPServer:
    """Create a small JSON HTTP server around the shared web adapter.

    Parameters
    ----------
    api_key:
        When non-empty, ``POST /chat`` requires a matching ``Authorization: Bearer <key>``
        header.  ``GET /health`` is always unauthenticated.
    allowed_origins:
        CORS allow-list for browser clients (e.g. a React dev server).
        ``["*"]`` (default) allows any origin; a list of origins such as
        ``["http://localhost:5173"]`` restricts to those origins only;
        an empty list disables CORS headers entirely.
    choice_provider:
        Zero-arg callable returning the pending structured choice request
        (or ``None``).  When set, ``POST /chat`` responses carry it under
        ``"choice"`` so non-Gradio clients (SPA, CLI) can render buttons.
    choice_handler:
        Callable mapping an opaque option id to the reply string — the
        API equivalent of a picker click.  Powers ``POST /chat/choice``;
        when absent that route answers 503.
    """
    use_auth = bool(api_key)

    # Normalise CORS origin config: single string, list/tuple, or empty.
    if isinstance(allowed_origins, str):
        allowed_origins = [allowed_origins]
    origins: list[str] = list(allowed_origins) if allowed_origins else []

    class Handler(BaseHTTPRequestHandler):
        # ---- helpers ----

        def _cors_headers(self) -> list[tuple[str, str]]:
            """CORS response headers, honouring the origin allow-list."""
            origin = self.headers.get("Origin", "")
            if not origins or not origin:
                return []          # not a CORS request, or CORS disabled
            if "*" not in origins and origin not in origins:
                return []          # origin not allowed — browser will block
            allow = "*" if "*" in origins else origin
            return [
                ("Access-Control-Allow-Origin", allow),
                ("Vary", "Origin"),
                ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"),
                ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
                ("Access-Control-Max-Age", "600"),
            ]

        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in self._cors_headers():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, html: str):
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for name, value in self._cors_headers():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> dict:
            """Read and parse JSON body. Raises on failure."""
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > max_body_bytes:
                raise ValueError(f"Request too large (max {max_body_bytes} bytes)")
            if content_length == 0:
                return {}
            raw = self.rfile.read(content_length)
            return json.loads(raw)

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
            path = self.path.split("?")[0]  # strip query string

            # --- Health ---
            if path == "/health":
                report = check_all(
                    config=config,
                    chroma_client=chroma_client,
                    scheduler=scheduler,
                )
                status_code = 200 if report.overall.value == "ok" else 503
                self._send_json(status_code, report.to_dict())

            # --- Dashboard (combined view) ---
            elif path == "/api/dashboard":
                self._handle_dashboard()

            # --- Request progress ---
            elif path == "/status":
                self._handle_status()

            # --- Calendar list ---
            elif path == "/api/calendar":
                self._handle_calendar_list()

            # --- Calendar today ---
            elif path == "/api/calendar/today":
                self._handle_calendar_today()

            # --- Calendar week ---
            elif path == "/api/calendar/week":
                self._handle_calendar_week()

            # --- Todo list ---
            elif path == "/api/todos":
                self._handle_todo_list()

            # --- Static files (SPA) ---
            elif path == "/" or path == "/index.html":
                self._serve_spa()

            else:
                self._send_json(404, {"error": "not found"})

        def do_OPTIONS(self):
            """Answer CORS preflight requests (no auth required)."""
            self.send_response(204)
            for name, value in self._cors_headers():
                self.send_header(name, value)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            path = self.path.split("?")[0]

            # --- Auth (for all POST routes) ---
            if not self._check_auth():
                return

            # --- Rate limit ---
            client_ip = self.client_address[0]
            limiter = getattr(self.server, "_rate_limiter", None)
            if limiter and not limiter.allow(client_ip):
                logger.warning("Rate limit exceeded for %s", client_ip)
                self._send_json(429, {"error": "rate limit exceeded"})
                return

            try:
                payload = self._read_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if path == "/chat":
                self._handle_chat(payload)
            elif path == "/chat/choice":
                self._handle_chat_choice(payload)
            elif path == "/api/todos":
                self._handle_todo_create(payload)
            elif path == "/api/calendar":
                self._handle_calendar_create(payload)
            else:
                self._send_json(404, {"error": "not found"})

        def do_PUT(self):
            path = self.path.split("?")[0]
            if not self._check_auth():
                return

            try:
                payload = self._read_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if path.startswith("/api/todos/"):
                todo_id = path.split("/api/todos/")[1]
                self._handle_todo_update(todo_id, payload)
            elif path.startswith("/api/calendar/"):
                event_id = path.split("/api/calendar/")[1]
                self._handle_calendar_update(event_id, payload)
            else:
                self._send_json(404, {"error": "not found"})

        def do_DELETE(self):
            path = self.path.split("?")[0]
            if not self._check_auth():
                return

            if path.startswith("/api/todos/"):
                todo_id = path.split("/api/todos/")[1]
                self._handle_todo_delete(todo_id)
            elif path.startswith("/api/calendar/"):
                event_id = path.split("/api/calendar/")[1]
                self._handle_calendar_delete(event_id)
            else:
                self._send_json(404, {"error": "not found"})

        # ---- todo handlers ----

        def _handle_todo_list(self):
            if todo_store is None:
                self._send_json(503, {"error": "todo store not available"})
                return
            from src.core.contracts import TodoStatus
            status_filter = None
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            for param in qs.split("&"):
                if param.startswith("status="):
                    try:
                        status_filter = TodoStatus(param.split("=", 1)[1])
                    except ValueError:
                        pass
            items = todo_store.list(status=status_filter, limit=100)
            self._send_json(200, {
                "count": len(items),
                "todos": [_todo_dict(t) for t in items],
            })

        def _handle_todo_create(self, payload: dict):
            if todo_store is None:
                self._send_json(503, {"error": "todo store not available"})
                return
            title = payload.get("title", "").strip()
            if not title:
                self._send_json(400, {"error": "title is required"})
                return
            from src.core.contracts import TodoPriority
            try:
                priority = TodoPriority(payload.get("priority", "medium"))
            except ValueError:
                priority = TodoPriority.MEDIUM
            scope = str(payload.get("scope") or "user")
            if scope not in ("user", "system"):
                self._send_json(400, {"error": "scope must be 'user' or 'system'"})
                return
            item = todo_store.create(
                title=title,
                description=payload.get("description", ""),
                priority=priority,
                due_date=payload.get("due_date"),
                tags=tuple(payload.get("tags", [])),
                scope=scope,
                target_list=str(payload.get("target_list") or "").strip() or None,
            )
            self._send_json(201, _todo_dict(item))

        def _handle_todo_update(self, todo_id: str, payload: dict):
            if todo_store is None:
                self._send_json(503, {"error": "todo store not available"})
                return
            updated = todo_store.update(todo_id, **payload)
            if updated is None:
                self._send_json(404, {"error": f"Todo {todo_id} not found"})
                return
            self._send_json(200, _todo_dict(updated))

        def _handle_todo_delete(self, todo_id: str):
            if todo_store is None:
                self._send_json(503, {"error": "todo store not available"})
                return
            deleted = todo_store.delete(todo_id)
            if not deleted:
                self._send_json(404, {"error": f"Todo {todo_id} not found"})
                return
            self._send_json(200, {"deleted": todo_id})

        # ---- calendar handlers ----

        def _handle_calendar_list(self):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            from datetime import datetime, timedelta, timezone
            from src.clock import now as _clock_now
            now = _clock_now()
            start = now.isoformat()
            end = (now + timedelta(days=30)).isoformat()
            # Parse optional query params
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            for param in qs.split("&"):
                if param.startswith("start="):
                    start = param.split("=", 1)[1]
                elif param.startswith("end="):
                    end = param.split("=", 1)[1]
            events = calendar_store.list_range(start, end, limit=100)
            self._send_json(200, {
                "count": len(events),
                "events": [_event_dict(e) for e in events],
            })

        def _handle_calendar_today(self):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            events = calendar_store.today()
            self._send_json(200, {
                "count": len(events),
                "events": [_event_dict(e) for e in events],
            })

        def _handle_calendar_week(self):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            events = calendar_store.this_week()
            self._send_json(200, {
                "count": len(events),
                "events": [_event_dict(e) for e in events],
            })

        def _handle_calendar_create(self, payload: dict):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            summary = payload.get("summary", "").strip()
            if not summary:
                self._send_json(400, {"error": "summary is required"})
                return
            start_time = payload.get("start_time", "")
            if not start_time:
                self._send_json(400, {"error": "start_time is required"})
                return
            end_time = payload.get("end_time", "")
            if not end_time:
                # Auto-derive end_time
                from datetime import datetime, timedelta
                try:
                    dt = datetime.fromisoformat(start_time)
                    end_time = (dt + timedelta(hours=1)).isoformat()
                except (ValueError, TypeError):
                    end_time = start_time
            scope = str(payload.get("scope") or "user")
            if scope not in ("user", "system"):
                self._send_json(400, {"error": "scope must be 'user' or 'system'"})
                return
            trigger = payload.get("trigger")
            action_json = None
            if trigger:
                if scope != "system":
                    self._send_json(
                        400, {"error": "trigger only applies to scope='system' events"}
                    )
                    return
                try:
                    action_json = (
                        trigger if isinstance(trigger, str) else json.dumps(trigger)
                    )
                except (TypeError, ValueError) as exc:
                    self._send_json(
                        400, {"error": f"trigger must be JSON-serialisable: {exc}"}
                    )
                    return
            try:
                event = calendar_store.create(
                    summary=summary,
                    start_time=start_time,
                    end_time=end_time,
                    description=payload.get("description", ""),
                    location=payload.get("location", ""),
                    all_day=payload.get("all_day", False),
                    timezone=payload.get("timezone", "UTC"),
                    scope=scope,
                    action=action_json,
                )
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(201, _event_dict(event))

        def _handle_calendar_update(self, event_id: str, payload: dict):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            updated = calendar_store.update(event_id, **payload)
            if updated is None:
                self._send_json(404, {"error": f"Event {event_id} not found"})
                return
            self._send_json(200, _event_dict(updated))

        def _handle_calendar_delete(self, event_id: str):
            if calendar_store is None:
                self._send_json(503, {"error": "calendar store not available"})
                return
            deleted = calendar_store.delete(event_id)
            if not deleted:
                self._send_json(404, {"error": f"Event {event_id} not found"})
                return
            self._send_json(200, {"deleted": event_id})

        # ---- dashboard ----

        def _handle_status(self):
            """Report the current in-flight request stage.

            Optional ``?conversation_id=`` narrows to one conversation;
            without it the most recently updated conversation is returned.
            Always 200 — "nothing is running" is a normal answer, not an
            error.
            """
            from src.core.progress import progress_tracker

            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            conv_id = None
            for pair in query.split("&"):
                if pair.startswith("conversation_id="):
                    conv_id = pair.split("=", 1)[1] or None
                    break
            update = progress_tracker.current(conv_id)
            if update is None:
                self._send_json(200, {"active": False, "stage": None})
            else:
                payload = {"active": not update.is_terminal(), **update.to_dict()}
                self._send_json(200, payload)

        def _handle_dashboard(self):
            from datetime import datetime, timedelta, timezone
            now = datetime.now(timezone.utc)
            result: dict[str, Any] = {}

            # Today's events
            if calendar_store:
                today = calendar_store.today()
                result["today_events"] = [_event_dict(e) for e in today]

            # Upcoming events (7 days)
            if calendar_store:
                end = (now + timedelta(days=7)).isoformat()
                upcoming = calendar_store.list_range(now.isoformat(), end)
                result["upcoming_events"] = [_event_dict(e) for e in upcoming]

            # Open todos
            if todo_store:
                due_before = (now + timedelta(days=7)).isoformat()
                todos = todo_store.list(due_before=due_before, limit=50)
                result["open_todos"] = [_todo_dict(t) for t in todos]

            # Overdue
            if todo_store:
                overdue = todo_store.overdue()
                result["overdue_todos"] = [_todo_dict(t) for t in overdue]

            result["generated_at"] = now.isoformat()
            self._send_json(200, result)

        # ---- chat ----

        def _handle_chat(self, payload: dict):
            try:
                result = adapter.handle(payload)
            except (ValueError, json.JSONDecodeError) as exc:
                logger.warning("Bad request: %s", exc)
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                logger.exception("Internal error handling /chat")
                self._send_json(500, {"error": "internal server error"})
                return
            # Attach the pending picker question, if any, so a terminal or
            # SPA client can render stacked buttons.  A broken provider must
            # never take the chat answer down with it.
            if choice_provider is not None and isinstance(result, dict):
                result = dict(result)
                try:
                    pending = choice_provider()
                except Exception:
                    logger.exception("choice_provider failed")
                    pending = None
                if pending:
                    result["choice"] = pending
            self._send_json(200, result)

        def _handle_chat_choice(self, payload: dict):
            """Answer the outstanding picker question by opaque option id.

            This is the API twin of a button click in the Gradio UI: the
            client sends the opaque id it was shown, never a label or an
            ordinal, so a stale list cannot make the wrong choice stick.
            """
            if choice_handler is None:
                self._send_json(503, {"error": "choice handling not available"})
                return
            ref = str(payload.get("ref") or "").strip()
            if not ref:
                self._send_json(400, {"error": "ref is required"})
                return
            try:
                answer = choice_handler(ref)
            except Exception:
                logger.exception("Internal error handling /chat/choice")
                self._send_json(500, {"error": "internal server error"})
                return
            # A flow can ask a second question immediately; hand it back so
            # the client's next render needs no extra round-trip.
            refreshed = None
            if choice_provider is not None:
                try:
                    refreshed = choice_provider()
                except Exception:
                    logger.exception("choice_provider failed")
            self._send_json(200, {
                "answer": str(answer or ""),
                "choice": refreshed,
            })

        # ---- static file serving ----

        def _serve_spa(self):
            """Serve the calendar-todo SPA from the web/ directory."""
            if not web_root:
                self._send_json(404, {"error": "web UI not configured"})
                return
            from pathlib import Path
            spa_path = Path(web_root) / "calendar-todo.html"
            if not spa_path.exists():
                self._send_json(404, {"error": "SPA not found"})
                return
            html = spa_path.read_text(encoding="utf-8")
            self._send_html(200, html)

        def log_message(self, format, *args):
            logger.debug(format, *args)

    server = ThreadingHTTPServer((host, port), Handler)
    server._rate_limiter = _RateLimiter(
        max_requests=rate_limit, window_seconds=rate_window,
    )
    logger.info("Web server listening on %s:%d (auth=%s)", host, port, "on" if use_auth else "off")
    return server
