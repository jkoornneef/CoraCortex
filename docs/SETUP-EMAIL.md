# Set up email

This guide configures email through SMTP/IMAP or provider-specific Gmail and
Outlook integrations. Email can be an ingestion source, a chat channel, or both.

## Manual setup

1. Decide whether the mailbox should ingest mail, route chat replies, or both.
2. For IMAP/SMTP, gather the server hosts and ports, username, IMAP password,
   and SMTP password.
3. Add named account settings to `config/app.yaml`:

```yaml
smtp_imap:
  email:
    whitelist:
      - "you@example.com"
    accounts:
      primary:
        channel_enabled: true
        ingestion_enabled: true
        cache_path: "./data/email_cache"
        mailbox: "INBOX"
        imap_host: "imap.example.com"
        imap_port: 993
        imap_username: "you@example.com"
        imap_password: ""
        imap_use_ssl: true
        smtp_host: "smtp.example.com"
        smtp_port: 587
        smtp_username: "you@example.com"
        smtp_password: ""
        smtp_use_tls: true
```

4. Prefer environment variables for credentials:

```text
CORA_IMAP_PASSWORD
CORA_SMTP_PASSWORD
```

5. Set `app.assistant_name` and, for a combined account, use that name in the
   subject to trigger chat routing.
6. Enable the `email` ingestion plugin in
   `config/ingestion_plugins.json` and point its cache to the account cache.
7. Restart CoraCortex and watch startup logs for IMAP login, IDLE connection,
   and email cache ingestion.

For Gmail or Outlook provider-specific email setup, follow
[Google Workspace](SETUP-GOOGLE-WORKSPACE.md) or
[Microsoft Graph](SETUP-MICROSOFT.md).

## Agent setup

Ask the agent to:

- Inspect `smtp_imap.email.accounts` and preserve existing accounts.
- Configure only the requested role: ingest, channel, or both.
- Place passwords in environment variables and redact them from logs.
- Configure `cache_path`, mailbox, and assistant-name routing.
- Enable the matching `email` ingestion plugin.
- Test IMAP/SMTP connectivity and report server or authentication errors.

Example prompt:

```text
Follow docs/SETUP-EMAIL.md. Add a single mailbox that both ingests mail and
accepts chat from my whitelisted address. Ask me for the hostnames, username,
and credentials interactively. Do not print or commit passwords.
```
