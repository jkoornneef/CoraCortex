# Email Architecture

CoraCortex supports email as both a **communication channel** (interactive
chat) and a **datasource** (document ingestion), with shared MIME parsing
utilities.

The system uses a **multi-account architecture** with two modes. The account
flags mirror the role-based configuration used by `google_workspace:gmail` and
`microsoft_graph:mail`:

- **Single-account mode:** One IMAP connection with both `channel_enabled: true`
  and `ingestion_enabled: true` handles ingestion and chat. Chat messages are
  identified by sender whitelist plus assistant name in the subject. Other
  email is ingested into the RAG corpus.
- **Dual-account mode:** Flags are split across accounts. The
  `channel_enabled` account routes whitelisted senders directly to the
  conversation without a subject trigger; `ingestion_enabled` accounts process
  incoming email for RAG. Any number of ingestion accounts can be attached,
  each with its own IDLE connection and state file.

```text
                        +----------------------------------+
                        | app.yaml config                  |
                        | smtp_imap.email:                 |
                        | global assistant_name, whitelist |
                        |   accounts:                      |
                        |     primary: (both flags)        |
                        |     archive: (ingestion only)    |
                        +-----------------+----------------+
                                          |
        +---------------------------------+-----------------------------+
        |                                 |                             |
+-------v--------+              +---------v--------+          +---------v------+
| Primary IMAP   |              | Extra ingest     |          | Chat IMAP      |
| IDLE Service   |              | IDLE Services    |          | IDLE Service   |
| (combined or   |              | (one per         |          | (dual mode:    |
|  ingest-only)  |              |  account)        |          |  channel acct) |
+-------+--------+              +---------+--------+          +---------+------+
        |                                 |                             |
        +-> Save to cache (.eml)          +-> Save to cache (.eml)      +-> Whitelist check
        |                                                               |
        +-> EmailPlugin -> RAG corpus                                   +-> EmailAdapter -> ConversationService
                                                                        |   -> LLM response -> smtplib reply
                                                  (single mode: same IMAP, subject trigger)
```

## Key Modules

| Module | Purpose |
|--------|---------|
| `src/channels/email.py` | `EmailAdapter(ChannelAdapter)` maps email to the conversation service |
| `src/channels/email_transport.py` | `IMAPClientManager` (persistent + IDLE + move/copy/delete) and SMTP sender |
| `src/channels/email_idle.py` | `EmailIdleService` push-based monitoring, routing, and startup catch-up |
| `src/mail/operations.py` | `EmailOperations` high-level IMAP read, search, send, move, copy, delete, and folder operations |
| `src/ingestion/email_utils.py` | Shared MIME parsing, header extraction, and thread mapping |
| `src/ingestion/email_to_md.py` | Email-to-Markdown converter |
| `src/ingestion/email_metadata.py` | `EmailMetadata` structured metadata (sender, recipients, date, thread ID) |
| `src/ingestion/chunking.py` | `chunk_email_thread()` thread-aware chunker preserving email boundaries |
| `src/plugins/email/plugin.py` | `EmailPlugin(DocumentPlugin)` ingests email as RAG documents |
| `src/plugins/skills/email_ops.py` | `EmailOpsSkill` LLM tool for email read, send, reply, delete, and move |

## Configuration

Configure named accounts in `config/app.yaml`. At most one account may set
`channel_enabled: true`; any number may enable ingestion. The legacy
`email.account/ingest/chat` format is still accepted.

```yaml
app:
  assistant_name: "Cora"            # global assistant identity and email trigger

smtp_imap:
  email:
    whitelist:                      # senders allowed to chat
      - "you@example.com"

    accounts:
      primary:
        channel_enabled: true       # use as communication channel
        ingestion_enabled: true     # use as RAG ingestion source
        cache_path: "./data/email_cache"
        mailbox: "INBOX"
        imap_host: ""               # e.g. imap.gmail.com
        imap_port: 993
        imap_username: ""
        imap_password: ""           # prefer env CORA_IMAP_PASSWORD
        imap_use_ssl: true
        smtp_host: ""               # e.g. smtp.gmail.com
        smtp_port: 587
        smtp_username: ""
        smtp_password: ""           # prefer env CORA_SMTP_PASSWORD
        smtp_use_tls: true

      # archive:                    # any number of extra accounts
      #   channel_enabled: false
      #   ingestion_enabled: true
      #   imap_host: "imap.oldhost.com"
      #   imap_username: "you@oldhost.com"
```

## Design Decisions

- IMAP IDLE lets the server push notifications; there is no polling scheduler.
- `smtplib` handles outbound email without an additional dependency.
- MIME parsing is shared between ingestion and communication paths.
- Threads map through `Message-ID`, `In-Reply-To`, and `References` headers.
- Separate IMAP connections are used when ingestion and chat accounts differ.
- In single-account mode, the assistant name in the subject triggers chat routing.
- `EmailOperations` exposes read, send, move, copy, delete, search, and folder operations.
- `EmailMetadata` stores structured headers, thread context, and a body preview.
- `chunk_email_thread()` preserves email boundaries and keeps headers attached to bodies during RAG ingestion.
- `EmailOpsSkill` exposes search, read, send, reply, move, copy, delete, and folder listing to the assistant.