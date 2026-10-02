# Microsoft Graph Authentication Guide

How to register the Azure/Microsoft Entra app and authenticate CoraCortex with
Microsoft Graph (Outlook Mail, Calendar, Microsoft To-Do, OneDrive).

Microsoft Graph is simpler than Google Workspace in one way (no
client secret — CoraCortex is a *public client* using PKCE) and stricter in
another (the app registration must be configured exactly right).

---

## 0. What you need

- A Microsoft account (personal outlook.com/live.com, or a work/school
  account) with access to the [Microsoft Entra admin center](https://entra.microsoft.com).
  A free Entra ID (Azure AD) directory is created automatically with your
  developer account — you already have one if you can see a
  **Directory (tenant) ID**.
- CoraCortex virtual environment set up (`start_venv.bat`). The `msal`
  package is already in `requirements.txt`.

You do **not** need: a client secret, a paid Azure subscription, or a
business/school tenant.

---

## 1. Register the app

1. Go to <https://entra.microsoft.com> → **Identity** → **Applications** →
   **App registrations** → **New registration**.
2. **Name**: `CoraCortex` (any name; this is just a label).
3. **Supported account types** — pick the one that matches how you will sign
   in. This determines the `authority` value in `config/app.yaml`:

   | You choose | Who can sign in | `microsoft_graph.authority` |
   |---|---|---|
   | Personal Microsoft accounts only | outlook.com / hotmail / live | `consumers` (default) |
   | Accounts in any organizational directory | Any work or school account | `organizations` |
   | Accounts in this organizational directory only | Only your tenant | your **Directory (tenant) ID** |

4. **Redirect URI**: pick platform **Mobile and desktop applications**, then
   add:

   ```
   http://localhost
   http://localhost:8090
   ```

   (`8090` is the port CoraCortex's OAuth flow listens on — see
   `--port` / `authenticate(port=…)` in `src/microsoft/oauth.py`. Registering
   both forms avoids "redirect URI mismatch" regardless of how Entra
   normalizes the loopback URI.)

5. Click **Register**.

---

## 2. Enable public client flows

CoraCortex runs as a desktop/CLI app with no backend, so it cannot keep a
client secret. Enable the public client (PKCE + device code) flows:

1. Open your new app registration → **Authentication**.
2. Scroll to **Advanced settings**.
3. **Allow public client flows** = **Yes**.
4. **Save**.

> Without this you get `AADSTS7000218` ("The request body must contain
> 'client_assertion' or 'client_secret'") during authentication.

---

## 3. Add API permissions

1. Open the app → **API permissions** → **Add a permission**.
2. Choose **Microsoft Graph** → **Delegated permissions**.
3. Add:

   | Permission | Used by |
   |---|---|
   | `Mail.ReadWrite` | Outlook mail ingestion / channel |
   | `Mail.Send` | Sending replies from the Outlook channel |
   | `Calendars.ReadWrite` | Outlook calendar sync |
   | `Tasks.ReadWrite` | Microsoft To-Do sync |
   | `Files.ReadWrite` | OneDrive ingestion |
   | `Files.ReadWrite.All` | OneDrive ingestion (site/drive scoped files) |
   | `Contacts.ReadWrite` | Contacts (only if you enable the `contacts` scope) |

   `offline_access` (refresh tokens) and `openid`/`profile`/`email` are
   requested automatically by MSAL — you don't add them here.

   > **Portal grant list vs. token request scopes — two different things.**
   > The **API permissions** blade is what you've been *granted*; MSAL's
   > token request is what's *asked for* on each sign-in. The portal
   > auto-adds `openid`, `profile` and `offline_access` to the grant list
   > (and you may see extras like `User.Read`, `email`,
   > `MailboxFolder.ReadWrite`) — that's normal and correct. What must
   > never appear is a reserved value inside the *request*, i.e. in
   > `microsoft_graph.scopes` or `MicrosoftOAuthManager(scopes=…)`:
   > MSAL raises `You cannot use any scope value that is reserved` and
   > appends `openid`/`profile`/`offline_access` itself. Granted-but-not-
   > requested permissions are harmless — tokens carry only the scopes
   > actually requested.

4. Click **Grant consent** (personal apps: you'll be prompted on first sign-in
   anyway; work/school tenants need a tenant admin to grant consent).

---

## 4. Copy the IDs (and know which one matters)

The Overview blade shows four values. Only **one** of them goes into CoraCortex:

| Portal value | What it is | Where it goes |
|---|---|---|
| **Display name** | Human-readable label (`CoraCortex`) | Nowhere — informational |
| **Application (client) ID** | The public identifier of your app | ✅ `microsoft_graph.client_id` in `config/app.yaml` |
| **Object ID** | Internal Entra object GUID | Nowhere — informational |
| **Directory (tenant) ID** | The tenant the app was created in | Only used as `microsoft_graph.authority` for *single-tenant* apps |

For a **personal-accounts-only** app (the default in this repo), leave
`authority: "consumers"` — the Directory (tenant) ID is **not** used, even
though the portal always displays one. Every app registration lives in some
directory; that just isn't the login endpoint for personal accounts.

---

## 5. Configure `config/app.yaml`

```yaml
microsoft_graph:
  enabled: true
  client_id: "<Application (client) ID>"   # e.g. 73bdfcde-11a1-41e1-837a-…
  token_path: "data/microsoft_tokens.json" # auto-managed token store
  authority: "consumers"                   # consumers | organizations | <tenant GUID>
  scopes: ["mail", "calendar", "tasks", "files"]
  mail:
    enabled: false                         # flip on when ready (see below)
    ...
```

Then enable the individual services you want (`microsoft_graph.mail.enabled`,
`calendar.enabled`, `tasks.enabled`, `onedrive.enabled`) and, for Outlook as
an ingestion source or channel, the `outlook_mail` entry in
`config/ingestion_plugins.json`.

### OneDrive scope

`microsoft_graph.onedrive` in `app.yaml` is the **single source of truth**
for OneDrive ingestion — the `onedrive` entry in `config/ingestion_plugins.json` only
needs `source_type`, `tools` and `model_requirements`:

```yaml
microsoft_graph:
  onedrive:
    enabled: true
    folder_path: "/"              # folder to walk (recursive); "/" = whole drive
    max_file_size_mb: 1           # skip anything larger
    file_extensions: ["txt"]      # empty = all readable files; "txt" or ".txt"
    sync_interval_minutes: 60     # ingestion cadence (startup run = catch-up)
```

On activation the values are injected into the plugin and a `onedrive_sync`
job is scheduled: one catch-up sweep at startup, then every
`sync_interval_minutes`. Unchanged files are hash-skipped, so repeat cycles
are cheap. Watch the log for `OneDrive ingestion sync complete: …` to
confirm it is running.

**Binary payloads** go through the shared per-file dispatch
(`src/ingestion/content_extract.py` — the same code local folders and
Google Drive use): PDF → `pdf_to_md`, images → `exif_to_md`
(camera/date/GPS metadata), audio → `audio_tags_to_md`, `.eml` →
`email_to_md`. Formats with **no** registered converter — Office
documents, OneNote `.one`, video, unknown binaries — are skipped (counted
as `skipped` in the sync log) instead of being indexed as garbage text.
OCR for scanned PDFs and in-image text is still deferred.

**Describe / OCR (optional).** Images can be enriched with an LLM
description and/or OCR (transcription via the vision model). Options
resolve most-specific-wins:

`ingestion.images` (global) ← `microsoft_graph.onedrive.describe_images` /
`ocr_images` (this source) ← `photo_album` in `config/ingestion_plugins.json`
(collection).

```yaml
microsoft_graph:
  onedrive:
    describe_images: true     # omit the key to inherit ingestion.images
    ocr_images: false
```

Two gates must both be open before any vision call: the app.yaml flag
above, and `model_requirements.vision: true` for `onedrive` in
`config/ingestion_plugins.json` (capability consent). Enrichment runs under the
shared LLM resource lock, so image descriptions pause while you are
chatting and resume after idle.

The same rule applies to Google Drive: `google_workspace.drive` in
`app.yaml` owns `folder_ids`, `file_types`, `max_file_size_mb` and
`sync_interval_minutes`.

---

## 6. Authenticate

From the repository root:

```bat
microsoft_oauth_authenticate.bat
```

What happens:

1. The CLI reads `microsoft_graph` from `config/app.yaml`.
2. Your default browser opens the Microsoft sign-in + consent page.
3. Sign in and accept the requested permissions.
4. MSAL redirects to `http://localhost:8090`, captures the auth code, exchanges
   it for tokens, and writes the token cache to
   **`data/microsoft_tokens.json`**.

Alternative flows (also forwarded by the `.bat` file):

```bat
microsoft_oauth_authenticate.bat --status      # check auth state (JSON)
microsoft_oauth_authenticate.bat --device-code # no browser: enter a code at https://microsoft.com/devicelogin
microsoft_oauth_authenticate.bat --revoke      # sign out + delete the token file
```

Or directly with the venv Python:

```bat
.venv\Scripts\python.exe -m src.microsoft.oauth --authenticate
.venv\Scripts\python.exe -m src.microsoft.oauth --status
```

---

## 7. Verify

```bat
microsoft_oauth_authenticate.bat --status
```

```json
{
    "authenticated": true,
    "accounts": [
        { "username": "you@outlook.com", "name": "…" }
    ]
}
```

Startup also prints `✓ Microsoft Graph authenticated` when
`microsoft_graph.enabled: true` and the tokens are valid; otherwise you'll see
`⚠ Microsoft Graph is configured but not authenticated`.

---

## Troubleshooting

| Symptom / error | Cause | Fix |
|---|---|---|
| `AADSTS50011` — redirect URI mismatch | `http://localhost:8090` not registered | Add `http://localhost` **and** `http://localhost:8090` under **Authentication → Mobile and desktop applications** |
| `AADSTS7000218` — client secret required | Public client flows disabled | **Authentication → Allow public client flows = Yes** |
| `AADSTS700016` — app not found in tenant | `authority` doesn't match the app's supported account types | Personal app → `consumers`; org app → `organizations` or your tenant GUID |
| `AADSTS65001` / consent error | Permission not granted or user can't consent | Add the delegated permissions (step 3) and grant consent; for work/school tenants ask an admin |
| `AADSTS9002313` / invalid request | Wrong client ID | Re-copy the **Application (client) ID** (not Object ID, not Tenant ID) |
| `ValueError: You cannot use any scope value that is reserved` | `offline_access` / `openid` / `profile` requested as input | Remove them from `microsoft_graph.scopes` — MSAL rejects them as input and appends them itself (`_resolve_scopes()` strips them automatically) |
| Browser never opens / port already in use | Port 8090 busy | `microsoft_oauth_authenticate.bat --device-code`, or change the port in `src/microsoft/oauth.py` (`--port`) and register that URI |
| "not authenticated" after changing scopes | Old tokens don't carry new scopes | `microsoft_oauth_authenticate.bat --revoke`, then authenticate again |
| `Note: could not load ./config/app.yaml` | Ran from a different directory | Run the `.bat` from the repository root (it `cd`s there itself) |

---

## Security notes

- `data/microsoft_tokens.json` contains refresh tokens — treat it like a
  password. It is machine-local; never commit it or share it.
- No client secret exists anywhere in the repo (public client + PKCE), so
  `config/MicrosoftApp.txt`-style notes with the client ID are safe to keep,
  but the client ID alone grants nothing without user consent.
- To deauthorize CoraCortex fully: run `--revoke`, then remove the app's
  permissions in the Entra portal (**API permissions → Remove**), or revoke the
  grant at <https://account.activedirectory.windowsazure.com/Applications/MyApplications>.
