# Security Policy

## Threat Model

CoraCortex is a **local-first** personal assistant. This document describes
the security boundaries and known risks.

### Local Data Protection

- All data (documents, conversations, wiki, databases) is stored locally
  in the `data/` directory. No data is sent to external services except
  the configured LLM provider.
- SQLite databases and Chroma vector stores are file-based — protect the
  `data/` directory with appropriate filesystem permissions.
- The `data/` directory is gitignored and should never be committed.

### Credential Handling

- API keys are configured via environment variables (preferred) or
  `config/app.yaml`. Never commit real API keys.
- The `config/app.yaml` ships with `api_key_env` references that point
  to environment variable names, not actual keys.
- The health endpoint redacts API keys and provider URLs in its output.

### LLM Provider Communication

- All LLM calls go to the configured provider (local Ollama, OpenAI,
  Google, etc.) over HTTPS or localhost HTTP.
- Document content and conversation history are sent to the LLM provider
  for inference. Choose a provider whose privacy posture you trust.
- Local Ollama instances keep all data on your machine.

### Side-Effecting Skills

Skills can perform real-world actions via LLM tool-calling:

| Skill | Risk | Mitigation |
|-------|------|------------|
| `calendar_ops` | Creates/modifies calendar events | Local SQLite only |
| `todo_ops` | Creates/modifies to-do items | Local SQLite only |
| `email_ops` | Sends, deletes, moves emails | Requires SMTP/IMAP config |
| `web_search` | Queries external search engine | Read-only, no data sent |
| `run_command` | Executes shell commands | Blocks dangerous patterns |
| `run_python` | Executes Python code | Runs in subprocess, isolated |
| `delete_file` | Deletes files | Requires explicit confirmation |
| `delete_directory` | Deletes directories | Requires explicit confirmation |

### Web Interface

- The web server binds to `127.0.0.1` by default (localhost only).
- HTTPS is not configured or tested for the MVP.
- Public internet exposure, per-user sessions, and multi-user deployment are out of scope.
- API key authentication is available but disabled by default.
- Rate limiting is configurable (default: 30 requests per 60 seconds).
- Request body size is limited (default: 4 MB).

### Email Integration

- IMAP/SMTP credentials are stored in environment variables, not in config.
- Email content is ingested locally and stored in `data/email_cache/`.
- The dual-instance architecture separates ingestion from chat accounts.

### Recommendations

1. **Run behind a firewall** — The web interface is not hardened for
   public internet exposure.
2. **Use environment variables** for all API keys and credentials.
3. **Review skill configurations** — Disable skills you don't need in
   `config/ingestion_plugins.json`.
4. **Back up your data** — The `data/` directory contains your knowledge
   base, conversations, and wiki.
5. **Use local LLMs** for maximum privacy — Ollama keeps everything
   on your machine.

## Reporting Security Issues

If you discover a security vulnerability, please report it responsibly.
Do not open a public GitHub issue. Instead, contact the maintainers
directly through GitHub's private vulnerability reporting:
<https://github.com/jkoornneef/CoraCortex/security/advisories/new>.
