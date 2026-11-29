# Set up Google Workspace

This guide covers Gmail, Google Calendar, Google Tasks, and Google Drive.
Choose only the services you need.

## Manual setup

1. Create or select a Google Cloud project.
2. Enable the APIs for Gmail, Google Calendar, Google Tasks, and/or Google Drive.
3. Configure an OAuth 2.0 desktop client and download its JSON credentials.
4. Save the credentials as `config/google_credentials.json`.
5. Copy `config/app.yaml.sample` to `config/app.yaml` if it is not present.
6. Enable the integration and only the services you want:

```yaml
google_workspace:
  enabled: true
  credentials_path: "config/google_credentials.json"
  token_path: "data/google_tokens.json"
  scopes: ["gmail", "calendar", "tasks", "drive"]
  gmail:
    enabled: true
    channel_enabled: false
    ingestion_enabled: true
  calendar:
    enabled: true
  tasks:
    enabled: true
  drive:
    enabled: true
    folder_ids: []
    file_types: ["document", "spreadsheet", "presentation", "pdf"]
```

7. Enable matching entries in `config/ingestion_plugins.json` for Gmail or Drive
   if those services should ingest documents.
8. Restart CoraCortex and complete the browser OAuth flow.
9. Verify the token appears at `data/google_tokens.json` and inspect sync logs
   for Gmail, Calendar, Tasks, or Drive.

Gmail push notifications are optional. They require Google Pub/Sub, the Pub/Sub
scope, and re-authentication. See [Sync & Push](SYNC-PUSH.md).

## Agent setup

Ask the agent to:

- Verify the Google Workspace block in `config/app.yaml`.
- Create or update `config/google_credentials.json` only from a credential file
  you provide; never print or commit it.
- Enable only the requested services and matching ingestion plugin entries.
- Confirm OAuth scopes match the enabled services.
- Re-authenticate after adding scopes.
- Restart the app and report startup or OAuth errors.

Example prompt:

```text
Follow docs/SETUP-GOOGLE-WORKSPACE.md. Enable Google Drive ingestion and
Google Calendar sync. Ask me before changing OAuth scopes or account consent.
Do not print, copy, or commit credentials.
```
