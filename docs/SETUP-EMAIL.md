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

## MailCraft email ingestion

MailCraft can be used as the mail source instead of connecting Cora directly
to the same mailbox. Start MailCraft with a loopback control port, for example
`mailcraft.exe --control 7991`. In `config/ingestion_plugins.json`, enable
`mailcraft_email`, set `account` to the MailCraft account address, and set
`cli_path` to the installed fully-qualified path of the `mailcraft-cli` executable. 
Set `endpoint` to the matching loopback address and port.

Cora reads all folders in that account except junk and deleted folders,
including their subfolders. Messages are exported into the shared email cache
and ingested as email; existing cache entries are not removed when messages
disappear from MailCraft. A folder with more messages than
`max_messages_per_folder` fails visibly rather than silently skipping mail.
The usual email age limit still applies. MailCraft must remain running.

Set `channel_enabled` to enable subject-triggered email chat and outbound replies.
Set `whitelist` to allowed sender addresses and `trigger_pattern` to the subject
text that routes mail to Cora. If `trigger_pattern` is empty,
`assistant_name` is used. MailCraft replies require the running app to allow
send operations; unattended sending requires starting MailCraft with
`--allow send`.

Set `calendar_enabled` and `tasks_enabled` to synchronize those stores with
MailCraft bidirectionally. Existing provider rows stay tied to MailCraft;
new rows use MailCraft's current default destination. Calendar or task
deletion requires MailCraft's deletion approval when running with the app
window. Contact synchronization is not enabled.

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
