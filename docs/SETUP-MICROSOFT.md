# Set up Microsoft Graph

This guide covers Outlook Mail, Outlook Calendar, Microsoft To-Do, and
OneDrive. For full app-registration details, use
[Microsoft Graph Authentication](MICROSOFT-AUTH.md).

## Manual setup

1. Register a desktop application in Microsoft Entra.
2. Copy the Application (client) ID.
3. Add `http://localhost` and `http://localhost:8090` as desktop redirect URIs.
4. Enable public client flows.
5. Add delegated Graph permissions for only the services you need:
   `Mail.ReadWrite`, `Mail.Send`, `Calendars.ReadWrite`, `Tasks.ReadWrite`,
   and `Files.ReadWrite`.
6. Configure `config/app.yaml`:

```yaml
microsoft_graph:
  enabled: true
  client_id: "<Application (client) ID>"
  token_path: "data/microsoft_tokens.json"
  authority: "consumers"
  scopes: ["mail", "calendar", "tasks", "files"]
  mail:
    enabled: true
    channel_enabled: false
    ingestion_enabled: true
  calendar:
    enabled: true
  tasks:
    enabled: true
  onedrive:
    enabled: true
    folder_path: "/"
```

7. Enable matching entries in `config/ingestion_plugins.json` for
   `outlook_mail` or `onedrive`.
8. Run `microsoft_oauth_authenticate.bat` on Windows, or run the equivalent
   authentication entry point available for the platform.
9. Sign in and grant consent, then restart CoraCortex.

## Agent setup

Ask the agent to:

- Guide you through the Entra app-registration fields.
- Update `config/app.yaml` and matching plugin entries without adding
  unrelated service permissions.
- Run the authentication command and report browser or redirect-URI errors.
- Verify the token cache and provider sync jobs.
- Do not expose or commit the client ID or token cache.

Example prompt:

```text
Follow docs/SETUP-MICROSOFT.md. Configure Outlook Mail ingestion and
Microsoft To-Do sync only. Pause and ask me for the Application (client) ID
and account-consent approval.
```
