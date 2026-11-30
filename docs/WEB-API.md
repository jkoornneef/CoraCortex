# Web API

CoraCortex exposes a JSON HTTP API alongside `/health`. It is the same
server the built-in web SPA uses, so you can build your own front-end
(React, Vue, mobile, scripts) or wire CoraCortex into another app
**without going through Gradio**. Gradio is just one client of the
conversation service — the API talks to the same pipeline directly.

> **MVP security scope: local-only.** Authentication is an optional static
> bearer key, there are no user accounts or sessions yet, and HTTPS has not
> been configured or tested. The server speaks plain HTTP and must bind to
> `127.0.0.1` (the default). Do not expose this port publicly.
> Login, per-user sessions, API-key management, TLS/HTTPS, and public or
> multi-user deployment are future work.

## Configuration

`config/app.yaml` → `web_server`:

```yaml
web_server:
  host: "127.0.0.1"
  port: 8765
  api_key: ""                  # or env CORA_API_KEY; empty = no auth
  allowed_origins: ["*"]       # CORS allow-list; [] disables CORS
  max_body_bytes: 4194304      # 4 MB request body cap
  rate_limit: 30               # requests per window (per client IP)
  rate_window: 60              # window in seconds
```

| Key | Meaning |
|-----|---------|
| `api_key` | When set, every `POST`/`PUT`/`DELETE` requires `Authorization: Bearer <key>`. `GET /health` and CORS preflights are always unauthenticated. |
| `allowed_origins` | Browser origins allowed by CORS. `["*"]` (default) allows any origin — fine for POC/dev. Restrict for anything shared, e.g. `["http://localhost:5173"]`. `[]` turns CORS off (non-browser clients only). |

## Endpoints

Base URL: `http://127.0.0.1:8765` (default)

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | `/health` | never | Aggregated subsystem health report |
| POST | `/chat` | if `api_key` set | Send a chat message through the full pipeline |
| POST | `/chat/choice` | if `api_key` set | Answer the outstanding picker question by opaque option id |
| GET | `/api/dashboard` | never | Combined today/upcoming events + open/overdue todos |
| GET | `/api/todos?status=` | never | List todos |
| POST | `/api/todos` | if `api_key` set | Create todo |
| PUT | `/api/todos/{id}` | if `api_key` set | Update todo |
| DELETE | `/api/todos/{id}` | if `api_key` set | Delete todo |
| GET | `/api/calendar?start=&end=` | never | List events in range (default: next 30 days) |
| GET | `/api/calendar/today` | never | Today's events |
| GET | `/api/calendar/week` | never | This week's events |
| POST | `/api/calendar` | if `api_key` set | Create event (`end_time` auto-derived +1h if omitted) |
| PUT | `/api/calendar/{id}` | if `api_key` set | Update event |
| DELETE | `/api/calendar/{id}` | if `api_key` set | Delete event |
| GET | `/` | never | Built-in calendar/todo SPA |
| OPTIONS | any | never | CORS preflight (`204`) |

All responses are JSON except the SPA. Errors are `{"error": "..."}` with
`400` (bad request), `401` (bad/missing key), `404`, `429` (rate limit),
`500`, or `503` (subsystem unavailable).

## `POST /chat`

Request body:

```json
{
  "conversation_id": "browser",
  "message": "What's on my calendar today?",
  "message_id": "optional-unique-id"
}
```

- `conversation_id` — **required.** Your identifier for the thread; any
  stable string works (e.g. `"default"`, a React state id). CoraCortex
  maps it to its internal conversation record.
- `message` — **required.** The user's text.
- `message_id` — optional. If provided and it matches a previous
  message, the request is treated as a duplicate and the original
  answer is returned (`"duplicate": true`) — useful for client retries.

Response (`200`):

```json
{
  "conversation_id": "conv_abc123",
  "message_id": "msg_def456",
  "user_message_id": "msg_789",
  "answer": "You have two events today: ...",
  "duplicate": false
}
```

The answer is produced by the Cora pipeline (action classifier where applicable,
context/RAG, web search, capability tools, and response generation). The HTTP
API selects conversation context with its conversation ID; it does not provide
a separate Gradio Expert-workspace switcher. An API front end can add explicit
workspace routing while keeping the same server pipeline.

When a skill or orchestrator has an outstanding structured question (the
"which hotel?" picker), the response also carries a `choice` object —
the same request the Gradio host renders as stacked buttons:

```json
{
  "answer": "I found two options near where day 2 ends: ...",
  "choice": {
    "kind": "overnight",
    "question": "Which hotel works for the night of day 2?",
    "options": [
      {"id": "marriott", "label": "Marriott Downtown"},
      {"id": "holiday_inn", "label": "Holiday Inn Express"}
    ],
    "allow_free_text": true
  }
}
```

Render the options as buttons (or, in a terminal, numbered lines) and
answer with `POST /chat/choice` carrying the chosen option's `id`.

### curl

```bash
curl -X POST http://127.0.0.1:8765/chat \
  -H "Content-Type: application/json" \
  -d '{"conversation_id": "cli", "message": "hello"}'
```

### React / fetch

```js
const res = await fetch("http://127.0.0.1:8765/chat", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    // only needed if web_server.api_key is set:
    // "Authorization": `Bearer ${apiKey}`,
  },
  body: JSON.stringify({
    conversation_id: "web",
    message: userInput,
    message_id: crypto.randomUUID(),   // enables duplicate suppression
  }),
});
const { answer } = await res.json();
```

CORS is handled for you: the server answers `OPTIONS` preflights and
attaches `Access-Control-Allow-Origin` to every response according to
`web_server.allowed_origins`.

## `POST /chat/choice`

Answers the picker question carried in a previous response's `choice`
field. Send the opaque option `id` — never a label or an ordinal — so a
stale list cannot make the wrong choice stick.

```json
{
  "conversation_id": "cli",
  "ref": "marriott"
}
```

Response (`200`):

```json
{
  "answer": "Booked the Marriott Downtown for the night of day 2.",
  "choice": null
}
```

`choice` holds a follow-up question when the flow asks a second one
immediately (e.g. "add this to your calendar?"), otherwise `null`.
Errors: `400` (missing `ref`), `503` (no choice handler wired).

### Terminal client

The repository ships a full terminal client on top of these two routes —
stacked numbered buttons, spinner, slash commands:

```bat
rem no arguments = interactive chat
 cora.bat
```

`CORA_API_URL` / `CORA_API_KEY` (or `--url` / `--api-key`) point it at a
non-default server.

## `GET /health`

```json
{
  "status": "ok",
  "uptime_seconds": 123.4,
  "subsystems": { "sqlite": {"state": "ok"}, "...": {} }
}
```

Returns `200` when overall status is `ok`, otherwise `503` — usable
directly as a load-balancer or process-monitor probe.

## Todos & calendar

See `src/api/web.py` for the exact field sets; the payloads mirror the
`TodoItem` / `CalendarEvent` contracts in `src/core/contracts.py`.

```bash
# create a todo
curl -X POST http://127.0.0.1:8765/api/todos \
  -H "Content-Type: application/json" \
  -d '{"title": "Write API docs", "priority": "high", "target_list": "Work"}'

# this week's calendar
curl http://127.0.0.1:8765/api/calendar/week
```

### Sync fields

Every todo/event carries where it lives and whether it may leave SQLite:

| Field | Type | Meaning |
|-------|------|---------|
| `scope` | `"user"` \| `"system"` | **`user`** (default) belongs to the person's calendar/task lists and is pushed to a provider. **`system`** is the app's own trigger/prompt — it never syncs, and once it fires (`fired_at`) it is **omitted from the list endpoints**. |
| `target_list` | string (todos) | Provider task list name to file the todo under, e.g. `"Shopping"`. The push router finds that list on Google **or** Microsoft (first match wins; created on the first provider if nobody has it). Empty → the first provider's default list. |
| `external_source` | string | `"internal"` = local only, not pushed yet. Otherwise the owning provider id: `google`, `google_tasks`, `outlook`, `ms_todo`. |

Requests:

- `POST /api/todos` accepts `scope` and `target_list` (`400` on an unknown scope).
- `POST /api/calendar` accepts `scope` and, for `scope: "system"` only, a
  `trigger` object — the JSON action the system-event runner executes when
  the event's start time passes, e.g.
  `{"kind":"skill","skill":"todo_ops","params":{"action":"create","title":"Butter","target_list":"Shopping","scope":"user"}}`
  or `{"kind":"log","message":"..."}`. `trigger` with `scope: "user"` → `400`.
- `PUT /api/{todos,calendar}/{id}` passes fields straight to the store, so
  `scope`, `target_list` and `action` can be changed after creation.
- `DELETE /api/{todos,calendar}/{id}` removes the local row and queues a
  **tombstone**: if the item was synced, its provider copy is deleted on the
  next push cycle (`background_sync.push_interval_minutes`, default 2 min).

Cadence for the push flush and the system-event runner lives under
`background_sync:` in `config/app.yaml` (see
[ARCHITECTURE.md](ARCHITECTURE.md#5-calendar--todo-sync-local--googlemicrosoft)); provider **pull**
cadence is under `google_workspace.*` / `microsoft_graph.*`.

## Rate limiting

All `POST`/`PUT`/`DELETE` requests are limited per client IP
(`rate_limit` requests per `rate_window` seconds). Exceeding it returns
`429`. `GET` endpoints are not rate-limited.

## Future work (deliberately out of scope for POC)

- Real login / sessions and per-user scoping
- Rotatable API keys with scopes
- TLS termination (front this with a reverse proxy when exposing it)
- Streaming responses (SSE) for token-by-token output
