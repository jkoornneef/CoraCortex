# src/cli_chat.py
"""Interactive terminal client for the CoraCortex web API.

``cora chat`` connects to the already-running server — the same one the
Gradio UI and the SPA talk to — and gives a Claude/Copilot-style REPL in
the terminal:

* a prompt, a spinner while the pipeline works, and the answer as text;
* when a skill or orchestrator asks a structured question, it is rendered
  as **stacked buttons** — one numbered option per line — and pressing a
  number answers it, exactly like clicking in the web UI;
* slash commands cover the rest of the API (health, todos, calendar).

The client is deliberately thin: routing, skills, memory and the choice
dispatch all stay server-side.  This file only formats and transports,
which is why the choice plumbing arrived in ``src/api/web.py`` rather
than being reimplemented here.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable, Optional

import click
import httpx

from src.banner import print_startup_banner
from src.ui.choice_picker import OTHER_LABEL, option_labels, option_refs

DEFAULT_BASE_URL = "http://127.0.0.1:8765"

HELP_TEXT = """\
Type a message and Cora answers.  While a question is pending, a number
picks the stacked option shown above the prompt; anything else is sent
as a normal message (typed answers and button clicks converge server-side).

Commands:
  /health     server health report
  /todos      list your todos
  /today      today's calendar events
  /week       this week's calendar
  /new        start a fresh conversation
  /help       show this help
  /quit       exit (Ctrl-C / Ctrl-D also work)
"""


# ---------------------------------------------------------------------------
# Console niceties
# ---------------------------------------------------------------------------

def _color_enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _c(code: str, text: str) -> str:
    """Colour *text* when the terminal supports it, else pass it through."""
    if not _color_enabled():
        return text
    return f"\033[{code}m{text}\033[0m"


def _prepare_console() -> None:
    """Best-effort UTF-8 output and ANSI colours, including on Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — a non-reconfigurable stream is fine
            pass
    if os.name == "nt" and _color_enabled():
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
                handle = kernel32.GetStdHandle(handle_id)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    # ENABLE_VIRTUAL_TERMINAL_PROCESSING
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:  # noqa: BLE001 — colours are cosmetic
            pass


class _Spinner:
    """A tiny stdout spinner so a slow LLM turn doesn't look like a hang."""

    FRAMES = "|/-\\"

    def __init__(self, label: str = "Cora"):
        self._label = label
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        index = 0
        while not self._stop.wait(0.12):
            frame = self.FRAMES[index % len(self.FRAMES)]
            try:
                sys.stdout.write(f"\r{frame} {self._label} is thinking... ")
                sys.stdout.flush()
            except Exception:  # noqa: BLE001 — never kill a turn over cosmetics
                return
            index += 1

    def __enter__(self) -> "_Spinner":
        if getattr(sys.stdout, "isatty", lambda: False)():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        try:
            # Blank the spinner line without escape codes (safe everywhere).
            sys.stdout.write("\r" + " " * 40 + "\r")
            sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

class CoraApiError(Exception):
    """A non-2xx response from the CoraCortex API."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = int(status)


def _payload(resp: httpx.Response, *, accept: frozenset = frozenset()) -> dict:
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code >= 400 and resp.status_code not in accept:
        detail = str((data or {}).get("error") or resp.reason_phrase or resp.status_code)
        raise CoraApiError(resp.status_code, detail)
    return data if isinstance(data, dict) else {}


class CoraApiClient:
    """Thin JSON client for the CoraCortex web API (see docs/WEB-API.md)."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: str = "",
        timeout: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        # A stable id keeps one durable thread across restarts (that is the
        # point of a personal assistant); /new rotates it mid-session.
        self.conversation_id = "cli"
        self._client = httpx.Client(timeout=timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get(self, path: str, *, accept: frozenset = frozenset()) -> dict:
        return _payload(
            self._client.get(self.base_url + path, headers=self._headers()),
            accept=accept,
        )

    def health(self) -> dict:
        """GET /health — a 503 here means "degraded", not "unreachable".

        The server answers 503 whenever any subsystem is degraded (a
        missing token, a flaky probe), but the report body is valid JSON
        and chat keeps working.  Only transport errors are fatal.
        """
        return self.get("/health", accept=frozenset({503}))

    def send(self, message: str) -> dict:
        """POST /chat — one chat turn through the full pipeline."""
        body = {
            "conversation_id": self.conversation_id,
            "message": message,
            # Unique per request: enables the server's duplicate suppression.
            "message_id": f"cli-{os.getpid()}-{time.time_ns()}",
        }
        return _payload(self._client.post(
            self.base_url + "/chat", json=body, headers=self._headers(),
        ))

    def choose(self, ref: str) -> dict:
        """POST /chat/choice — answer the outstanding picker by opaque id."""
        body = {"conversation_id": self.conversation_id, "ref": ref}
        return _payload(self._client.post(
            self.base_url + "/chat/choice", json=body, headers=self._headers(),
        ))

    def new_conversation(self) -> str:
        self.conversation_id = f"cli-{int(time.time())}"
        return self.conversation_id


# ---------------------------------------------------------------------------
# Stacked-buttons helpers (pure — testable without a server)
# ---------------------------------------------------------------------------

def choice_buttons(choice: Optional[dict]) -> list[str]:
    """Stacked button lines — ``[1] label`` — for a choice request."""
    return [f"[{i + 1}] {label}" for i, label in enumerate(option_labels(choice))]


def resolve_pick(choice: Optional[dict], raw: str) -> Optional[tuple[str, str]]:
    """Map typed input to an action: ``("ref", id)`` or ``("text", text)``.

    ``("text", "")`` means the *Other* button was pressed — the caller should
    prompt for free text.  ``None`` means the input wasn't a pick at all
    (empty, or an out-of-range number falls through to free text so the
    user isn't trapped re-typing).
    """
    text = (raw or "").strip()
    if not text:
        return None
    labels = option_labels(choice)
    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(labels):
            other = str((choice or {}).get("other_label") or OTHER_LABEL)
            if labels[index] == other:
                return ("text", "")
            return ("ref", option_refs(choice)[index])
    return ("text", text)


# ---------------------------------------------------------------------------
# Reply rendering
# ---------------------------------------------------------------------------

def _render_choice(choice: dict) -> None:
    question = str(choice.get("question") or "").strip()
    if question:
        click.echo(f"\n{_c('36', '?')} {question}")
    for line in choice_buttons(choice):
        click.echo(f"  {_c('33', line)}")
    hint = str(choice.get("free_text_hint") or "").strip()
    click.echo(_c("90", hint or "Pick a number, or type your own answer."))


def _echo_health(data: dict) -> None:
    status = str(data.get("status") or "unknown")
    colour = {"ok": "32", "degraded": "33"}.get(status, "31")
    uptime = data.get("uptime_seconds")
    suffix = f"   uptime {uptime:.0f}s" if isinstance(uptime, (int, float)) else ""
    click.echo(f"Status: {_c(colour, status)}{suffix}")
    for name, sub in (data.get("subsystems") or {}).items():
        state = str(sub.get("state") if isinstance(sub, dict) else sub)
        click.echo(f"  {name}: {state}")


def _echo_todos(data: dict) -> None:
    todos = data.get("todos") or []
    if not todos:
        click.echo("No open todos.")
        return
    for todo in todos:
        mark = "x" if todo.get("status") == "completed" else " "
        bits = [str(todo.get("priority") or "medium")]
        if todo.get("due_date"):
            bits.append(f"due {todo['due_date']}")
        click.echo(f"[{mark}] {todo.get('title', '')}  ({', '.join(bits)})")


def _echo_events(data: dict) -> None:
    events = data.get("events") or []
    if not events:
        click.echo("Nothing scheduled.")
        return
    for event in events:
        start = str(event.get("start_time") or "")[:16].replace("T", " ")
        click.echo(f"  {start}  {event.get('summary', '')}")


def _run_turn(action: Callable[[], dict]) -> Optional[dict]:
    """Run one API turn behind a spinner; return the payload or ``None``."""
    with _Spinner():
        try:
            return action()
        except CoraApiError as exc:
            if exc.status == 401:
                click.echo(
                    "Unauthorized — set CORA_API_KEY (or --api-key) to match "
                    "web_server.api_key.", err=True,
                )
            else:
                click.echo(f"Server error: {exc}", err=True)
        except httpx.ConnectError:
            click.echo(
                "Cannot reach the CoraCortex API — is the server running? "
                f"(run_windows.bat; default {DEFAULT_BASE_URL})", err=True,
            )
        except httpx.HTTPError as exc:
            click.echo(f"Request failed: {exc}", err=True)
    return None


def _run_get(api: CoraApiClient, path: str) -> Optional[dict]:
    with _Spinner():
        try:
            return api.get(path)
        except CoraApiError as exc:
            click.echo(f"Server error: {exc}", err=True)
        except httpx.ConnectError:
            click.echo(
                "Cannot reach the CoraCortex API — is the server running?", err=True,
            )
        except httpx.HTTPError as exc:
            click.echo(f"Request failed: {exc}", err=True)
    return None


def _run_health(api: CoraApiClient) -> Optional[dict]:
    """Like :func:`_run_get` but tolerant of the 503-degraded status."""
    with _Spinner():
        try:
            return api.health()
        except CoraApiError as exc:
            click.echo(f"Server error: {exc}", err=True)
        except httpx.ConnectError:
            click.echo(
                "Cannot reach the CoraCortex API — is the server running?", err=True,
            )
        except httpx.HTTPError as exc:
            click.echo(f"Request failed: {exc}", err=True)
    return None


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

def _handle_command(line: str, api: CoraApiClient) -> bool:
    """Handle a slash command. Returns False when the REPL should exit."""
    cmd = line.split()[0].lower()
    if cmd in ("/quit", "/exit", "/q"):
        click.echo("Bye.")
        return False
    if cmd == "/help":
        click.echo(HELP_TEXT)
    elif cmd == "/new":
        click.echo(f"Started a new conversation: {api.new_conversation()}")
    elif cmd == "/health":
        data = _run_health(api)
        if data is not None:
            _echo_health(data)
    elif cmd == "/todos":
        data = _run_get(api, "/api/todos")
        if data is not None:
            _echo_todos(data)
    elif cmd == "/today":
        data = _run_get(api, "/api/calendar/today")
        if data is not None:
            _echo_events(data)
    elif cmd == "/week":
        data = _run_get(api, "/api/calendar/week")
        if data is not None:
            _echo_events(data)
    else:
        click.echo(f"Unknown command {cmd} — /help lists commands.")
    return True


def _deliver(api: CoraApiClient, pending: Optional[dict], line: str) -> Optional[dict]:
    """Send one user line — as a choice answer when a picker is pending."""
    if pending is None:
        return _run_turn(lambda: api.send(line))

    picked = resolve_pick(pending, line)
    if picked is None:
        return None
    kind, value = picked
    if kind == "ref":
        return _run_turn(lambda: api.choose(value))
    if not value:
        # The Other button: ask for free text, which travels as a normal
        # message — the typed path and the click path converge server-side.
        try:
            value = click.prompt("Your answer")
        except (EOFError, KeyboardInterrupt):
            click.echo()
            return None
    text = value
    return _run_turn(lambda: api.send(text))


def _print_banner() -> None:
    """The same banner the server prints on boot — the CLI is Cora too.

    Interactive sessions only: ``--once`` output stays parseable.  And a
    banner failure must never block the REPL — it is decoration.
    """
    try:
        print_startup_banner()
    except Exception:  # noqa: BLE001 — cosmetics must never block startup
        pass


def repl(api: CoraApiClient) -> None:
    """The interactive loop."""
    _prepare_console()
    click.echo(_c("1", f"CoraCortex CLI  \u2014  {api.base_url}"))
    click.echo(f"Conversation: {api.conversation_id}  (/new starts a fresh one)")
    click.echo("Type /help for commands.\n")

    pending: Optional[dict] = None
    while True:
        try:
            line = input("cora> ").strip()
        except (EOFError, KeyboardInterrupt):
            click.echo("\nBye.")
            return

        if not line:
            if pending is not None:
                click.echo("(question dismissed — your next message still answers it)")
                pending = None
            continue

        if line.startswith("/"):
            if not _handle_command(line, api):
                return
            continue

        result = _deliver(api, pending, line)
        if result is None:
            continue

        answer = str(result.get("answer") or "").strip()
        if answer:
            click.echo(f"\n{answer}\n")
        pending = result.get("choice") or None


# ---------------------------------------------------------------------------
# Click entry point
# ---------------------------------------------------------------------------

@click.command("chat")
@click.option(
    "--url", envvar="CORA_API_URL", default=DEFAULT_BASE_URL, show_default=True,
    help="Base URL of the running CoraCortex API.",
)
@click.option(
    "--api-key", envvar="CORA_API_KEY", default="",
    help="Bearer key when web_server.api_key is set.",
)
@click.option(
    "--conversation", default="cli", show_default=True,
    help="Conversation id; the stable default keeps one durable thread.",
)
@click.option(
    "--timeout", type=float, default=300.0, show_default=True,
    help="Per-request timeout in seconds (LLM turns can be slow).",
)
@click.option(
    "--once", "once_message", default=None,
    help="Send one message, print the reply (and any buttons), exit.",
)
def chat(url: str, api_key: str, conversation: str, timeout: float, once_message: Optional[str]):
    """Chat with Cora from the terminal (requires the server to be running)."""
    api = CoraApiClient(url, api_key=api_key, timeout=timeout)
    api.conversation_id = conversation
    _prepare_console()

    if once_message is not None:
        result = _run_turn(lambda: api.send(once_message))
        if result is None:
            raise SystemExit(1)
        answer = str(result.get("answer") or "").strip()
        if answer:
            click.echo(answer)
        pending = result.get("choice")
        if pending:
            _render_choice(pending)
        return

    # Banner first: the CLI has started either way, and it should look
    # like it — even when the server it is about to greet is unreachable.
    _print_banner()

    # A friendly hint beats a bare connection error when the server is down.
    # A degraded server (503 /health) is still announced, but never blocks:
    # chat works fine while a subsystem is unhappy.
    health = _run_health(api)
    if health is None:
        raise SystemExit(1)
    status = str(health.get("status") or "unknown")
    if status != "ok":
        click.echo(_c("33", f"Server reachable — status: {status} (some subsystems degraded)"))
    repl(api)
