# Set up Todoist task sync

CoraCortex syncs Todoist tasks with its local `TodoStore` using the Todoist
Sync API. The API token is read from the environment, not from `app.yaml`.

## Get a token

1. In Todoist, open [Integrations](https://app.todoist.com/app/settings/integrations).
2. Copy your personal API token. Treat it like a password; anyone with it can
   access your Todoist account.
3. Add it as a Windows user environment variable named `TODOIST_API_TOKEN`.
   In Windows, open **Edit environment variables for your account**, add the
   variable, then start a new terminal before launching CoraCortex.

To use a different environment variable name, set `api_token_env` in
`config/app.yaml`. Do not put the token itself in that file, a script, or a
command-line argument.

## Enable sync

Add this to `config/app.yaml`:

```yaml
todoist:
  enabled: true
  api_token_env: "TODOIST_API_TOKEN"
  tasks:
    enabled: true
    sync_enabled: true
    sync_interval_minutes: 15
    project_id: ""  # optional default project ID; empty uses Todoist Inbox
```

Restart CoraCortex. It will perform a sync at startup and then at the configured
interval. When Todoist is the only enabled task provider, new local todos go to
the configured project (or Inbox). With multiple task providers enabled, the
existing provider order determines the default destination: Google Tasks, then
Microsoft To-Do, then Todoist. Todos with a `target_list` use a matching project
where one exists, creating it on the first provider if there is no match.
Existing tasks and deletions are synchronized incrementally.

To disconnect, disable `todoist.enabled` or `todoist.tasks.enabled`, remove the
environment variable, and revoke/regenerate the token in Todoist Integrations.
