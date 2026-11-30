# Sync & Push (Google / Microsoft Graph / Todoist)

How CoraCortex keeps mail, calendar, and tasks in sync with Google
Workspace, Microsoft Graph, and Todoist — the API-level equivalent of the IMAP
``IDLE`` + ``last_uid`` catch-up design:

> **On restart → catch up from the persisted cursor.  While running →
> cheap delta polling every `sync_interval_minutes`; for Gmail, push
> notifications (Phase 2) instead.**

State lives in two files (both plain JSON, safe to inspect/delete — a
deleted file just forces one full resync):

| File | Cursor | Used by |
|------|--------|---------|
| `data/sync_state.json` | Graph deltaLinks, Google sync tokens, Todoist cursor, watermarks | Outlook mail/calendar/To-Do, Google Calendar/Tasks, Todoist |
| `data/google_gmail_history.json` | Gmail `historyId` (+ watch expiry) | Gmail ingestion plugin **and** the push watch (shared) |

---

## Phase 1 — state-token catch-up + cheap polling

Every provider sync now runs IMAP-style tiers:

### Gmail (`google_workspace.gmail`)

1. **Tier 1 — history walk:** stored `historyId` →
   `users.history.list` returns only what changed (works across
   restarts; `max_results` throttles each cycle; cursor advances to the
   last fully-processed history record).
2. **Tier 2 — seeded full sync:** no cursor (first run) or **404**
   (cursor expired — Gmail guarantees this means "full sync") → capture
   the mailbox cursor via `users.getProfile` *first*, list messages as
   before, then persist the pre-listing cursor so anything arriving
   during the list is caught next cycle.
3. **Tier 3 — backlog drain:** the seeded cursor only reports changes
   *after* it, so older mail below the first page would never be seen —
   a persisted `messages.list` pageToken continues one page per cycle
   until the pre-seed backlog is exhausted (then only new mail syncs).
   State: `backlog_page_token` in `data/google_gmail_history.json`.

Materialization: every fetched message is written as a real `.eml` under
`data/email_cache/gmail/<label>/` and parsed by the shared `EmailPlugin`
path — one parser, one dedupe story (by file path + content hash) for
IMAP, Gmail, and Outlook mail.

Runs at startup and then every `gmail.sync_interval_minutes`
(`google_gmail_sync` scheduler job) — even with push enabled, as a
cheap safety net.

### Microsoft Graph mail (`microsoft_graph.mail`)

1. **Tier 1 — folder delta:** stored link →
   `GET /me/mailFolders/{folder}/messages/delta`, one bounded page per
   cycle (`$orderby=receivedDateTime desc`, `Prefer: odata.maxpagesize`
   = `max_results`). Handles `@removed` (deletes/moves — the message
   simply isn't yielded).
2. **Tier 2 — folder listing:** no state or delta error → the previous
   `$top`/`$orderby` list.  State is only advanced on success, so a
   transient failure retries the same delta round next cycle.
Materialization: MIME is fetched via Graph `/$value` into
`data/email_cache/outlook/<folder>/` — parsed by the same shared
`EmailPlugin` path as IMAP and Gmail. Chat routing uses the same
whitelist/assistant-trigger rules as the other providers.
Runs at startup and every `mail.sync_interval_minutes`
(`outlook_mail_sync` job).

> **Latency — this interval is the *only* knob for Outlook.** Graph has
> no push counterpart to Gmail's Pub/Sub watch (see "Deliberately out of
> scope" below), so worst-case new-mail / chat-reply latency *equals*
> `mail.sync_interval_minutes`: a message that lands just after a cycle
> waits the whole interval. Lowering it toward 1 is cheap — a delta round
> with no changes is a single small GET, against Outlook's ~60
> requests/min/app/mailbox budget. Sub-minute values aren't supported
> (`mail_sync_interval_minutes` is minutes-granular).

> Deletions only affect *future* discovery — already-ingested RAG
> documents are not removed when the source message is deleted (same
> behavior as the IMAP `.eml` cache).

### Microsoft Graph calendar & To-Do

- **Calendar:** `GET /me/calendarView/delta?startDateTime&endDateTime`
  (same −30d…+365d window as before) → upsert changed events, delete
  `@removed`/cancelled ones. Fallback: the original window pull.
  When `microsoft_graph.calendar.calendar_id` is anything other than
  `default`, every path is calendar-scoped —
  `/me/calendars/{id}/calendarView/delta`, `/me/calendars/{id}/events`
  (pull, push and tombstone deletes). Display names are resolved once via
  `/me/calendars` and cached; a miss uses the value as a raw calendar id.
- **To-Do:** `GET /me/todo/lists/{id}/tasks/delta` → same pattern.
  Fallback: `lastModifiedDateTime` window pull. `task_list_id` may be a
  list **display name**: resolved once via `/me/todo/lists` (first match
  wins, cached), otherwise used as a raw list id — identical to the
  Google resolver.

Both run a catch-up cycle **at startup**, then on their
`sync_interval_minutes`.

### Google Calendar / Tasks (also fixed in Phase 1)

- **Calendar:** `nextSyncToken` was previously *in-memory only* — every
  restart did a full window pull, and an expired token left the sync
  permanently failing. The token is now persisted; an expired/invalid
  token (410/400) clears itself and does one full-window resync.
  Incremental rounds send `syncToken` alone (sliding `timeMin/timeMax`
  alongside a token is invalid).
- **Tasks:** persisted `updatedMin` watermark (advanced only after a
  clean pull) + `showDeleted=true` so deletions sync.

### Todoist tasks

Todoist uses the Sync API: the first pull requests task/project resources with
`sync_token="*"`, and later pulls send the persisted cursor to fetch incremental
changes, including task deletions. The cursor advances only after the returned
changes are applied successfully. Local creates, edits, completions, and
deletions are sent as idempotent Sync API commands. See
[Todoist setup](SETUP-TODOIST.md) for token configuration.

### Scheduler: catch-up on restart

All provider sync jobs are scheduled with `next_run_time=now`, so the
first delta/catch-up cycle happens immediately at startup — "fetch on
restart" — before reverting to the configured interval.

---

## Phase 2 — Gmail push (Pub/Sub watch)

IMAP-equivalent push with **no public HTTPS endpoint**: Google publishes
to a Cloud Pub/Sub topic; CoraCortex *pulls* from a subscription over
outbound HTTPS (`src/google/gmail_watch.py`).

```
Gmail ──watch()──▶ Pub/Sub topic ──pull──▶ GmailWatchService loop
                                                │  (users.watch renewed before ~7-day expiry)
                                                ▼
                              history walk from stored historyId
                                                │
                                                ▼
                          on_new_messages(ids) → ingest + chat routing
```

Design notes:

- Notifications only carry `historyId` (and may be coalesced/missed) —
  the service always syncs **from the stored cursor**, plus a catch-up
  at least every 60s as a safety net.
- On notification: ingest via the Gmail plugin pipeline, then route
  chat messages using the **same rules as IMAP** (sender in
  `whitelist`, subject contains the global `app.assistant_name`/
  `trigger_pattern`).
  With no whitelist/trigger configured, everything goes to ingestion —
  nothing auto-replies.
- The watch and the ingestion plugin share one state file, so push and
  scheduled sync advance the same cursor.

### GCP setup (one-time)

1. Use the **same GCP project as your OAuth client** (the Gmail API
   requires the topic's project to match the project executing
   `users.watch`).
2. Enable the Pub/Sub API, then:

   ```bash
   gcloud pubsub topics create cora-gmail-push
   gcloud pubsub subscriptions create cora-gmail-push-sub --topic cora-gmail-push
   # let Gmail publish to the topic:
   gcloud pubsub topics add-iam-policy-binding cora-gmail-push \
     --member=serviceAccount:gmail-api-push@system.gserviceaccount.com \
     --role=roles/pubsub.publisher
   ```

3. `config/app.yaml`:

   ```yaml
   google_workspace:
     scopes: ["gmail", "calendar", "tasks", "drive", "pubsub"]   # pubsub = cloud-platform
     gmail:
       push:
         enabled: true
         project_id: "your-gcp-project"
         topic: "cora-gmail-push"
         subscription: "cora-gmail-push-sub"   # empty → "<topic>-sub"
         auth_mode: "oauth"                    # or "service_account"
         poll_interval: 10
   ```

4. **Re-authenticate** so the token includes the new scope:
   From within the venv (virtual environment), run:
   `python -m src.google.oauth --authenticate`.
   - `auth_mode: service_account` instead? Give a service-account JSON
     key `roles/pubsub.subscriber` on the subscription and set
     `service_account_path`.

If pull returns **403**, the scope is missing (re-auth with `pubsub`)
or the service account lacks the role — the loop logs this once and
keeps running so a config fix takes effect without restart.

---

## Config reference

| Key | Default | Meaning |
|-----|---------|---------|
| `gmail.sync_interval_minutes` | 5 | historyId catch-up job (also the push safety net) |
| `gmail.push.enabled` | false | start the Pub/Sub watch loop |
| `gmail.push.project_id` / `topic` / `subscription` | — | Pub/Sub resources (subscription empty → `<topic>-sub`) |
| `gmail.push.auth_mode` | oauth | `oauth` (needs `pubsub` scope + re-auth) or `service_account` |
| `gmail.push.poll_interval` | 10 | seconds between Pub/Sub pulls |
| `mail.sync_interval_minutes` | 5 | Outlook delta catch-up job **and chat-latency knob** (no push exists for Graph mail) |
| `calendar.*` / `tasks.sync_interval_minutes` | 15 | unchanged; first cycle now runs at startup |
| `todoist.tasks.sync_interval_minutes` | 15 | Todoist incremental task sync |

---

## Deliberately out of scope (POC)

- **Microsoft Graph webhooks** — there is no Gmail-equivalent for
  Outlook mail, and the reason is structural, not an oversight. Google's
  `users.watch()` *also* demands an HTTPS endpoint, but Google will
  publish to a Cloud Pub/Sub topic that the client then *pulls* — so no
  inbound port is needed. Graph has no such relay: change notifications
  (`POST /subscriptions`, `changeType: created` on `/me/messages`)
  require a **public HTTPS `notificationUrl`** that Microsoft can
  reach, and you must echo back the `validationToken` sent moments
  after subscribing. This app is loopback-only (`127.0.0.1:8765` /
  `:7860`), so it would first need a tunnel (ngrok/Cloudflare) or a
  real host. Beyond that, `/me/messages` subscriptions **expire** (max
  ≈ 4230 min ≈ 3 days) and need a renewal job, and each notification
  carries only a resource id + `changeType` — the body must still be
  fetched, so webhooks would cut *latency* but not *request volume*.
  Bundle with the TLS/login backlog. Until then, delta polling
  (`mail.sync_interval_minutes`) covers both new mail and restart
  catch-up.
- **Google Calendar/Drive push** (`events.watch`/`changes.watch`) —
  also webhook-only; polling stays.
- Deleting already-ingested documents when their source mail/files are
  deleted.
