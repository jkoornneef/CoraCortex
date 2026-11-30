# Public Release Readiness

This document tracks decisions, fixes, and releases for preparing CoraCortex
for a public GitHub repository.

Status values:

- **Decision made**: The owner has chosen a direction.
- **Fixed**: The repository change is complete.
- **Rejected**: The item was considered and explicitly excluded.
- **Open**: No decision or implementation has been made.

## Blocker 1: Licensing is conflicting and unfinished

**Status:** Fixed

**Decision:** Use the PolyForm Noncommercial License 1.0.0.

Repository changes:

- [LICENSE](../LICENSE) is the PolyForm Noncommercial License 1.0.0.
- [pyproject.toml](../pyproject.toml) now identifies PolyForm-Noncommercial-1.0.0.
- The placeholder required notice was replaced with a project copyright notice.
- [README.md](../README.md) links to the license.

## Blocker 2: Personal configuration must be scrubbed

**Status:** Fixed

- [x] Replace personal example addresses in tracked config files.
- [x] Ensure common OAuth credential and token-cache paths cannot be committed.
- [x] Audit live configuration and runtime files for credentials and personal paths.
- [x] Audit Git history for the known personal address pattern and credential filenames.
- [x] Rewrite local history to remove 16 commits containing the known `jim@` config pattern.
- [x] Force-push the rewritten history to GitHub.
- [x] Confirm no known credential or token files are tracked in the published main tip.
- [ ] Ask GitHub/site administrators to purge cached copies if sensitive values were ever published.

## Blocker 3: Package installation metadata is incomplete

**Status:** Fixed

- [x] Treat source checkout installation as the primary public installation path.
- [x] Support `pip install .` from the repository root as a secondary package-install path.
- [x] Compare `requirements.txt` with `pyproject.toml`.
- [x] Add source imports missing from `pyproject.toml`, including Office, Google, Microsoft, OCR, PDF, and search dependencies.
- [x] Validate package metadata with `pip install --dry-run .`.
- [x] Build a wheel successfully and verify the `cora` console entry point.
- [x] Add a clean virtual-environment installation smoke test.

## Blocker 4: No automated CI or release infrastructure

**Status:** Fixed

- [x] Add unit-test and clean-checkout workflows.
- [x] Add package/build validation to CI.
- [x] Add CodeQL security analysis.
- [x] Enable repository Dependabot configuration for Python and GitHub Actions dependencies.
- [x] Add bug, feature, setup, and pull-request templates.
- [x] Configure repository secret scanning and push protection.
- [x] Enable Dependabot security updates.
- [x] Enable private vulnerability reporting.
- [x] Add documentation-link checks.
- [x] Add a security-reporting contact.

## Blocker 5: Documentation contains stale or placeholder information

**Status:** Fixed

- [x] Remove obsolete test-skipping guidance from [CONTRIBUTING.md](../CONTRIBUTING.md).
- [x] Replace the historical roadmap test count with a repeatable test command.
- [x] Replace the placeholder security address with private vulnerability reporting.
- [x] Add a real security-reporting destination.
- [x] Review setup guides for clean-checkout configuration and launch commands.

## High-priority gaps

### Clean-checkout smoke test

**Status:** Fixed

- [x] Test package installation and configuration on Linux CI.
- [x] Test the application suite on Python 3.11 and 3.12 CI jobs.
- [x] Add a clean virtual environment and CLI import smoke test.
- [x] Document Windows and macOS/Linux setup paths.
- [ ] Add an opt-in live Ollama and provider smoke test.

### Release metadata

**Status:** Fixed

- [x] Add `CHANGELOG.md` and a GitHub Releases workflow.
- [x] Add [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md).
- [x] Add supported Python and platform statements to the release documentation.
- [x] Add macOS/Linux convenience launchers and document them.

### Dependency reproducibility

**Status:** Open

- [ ] Decide whether to provide a lock or constrained requirements file.
- [ ] Test dependency upgrades and known-platform conflicts.

### Web API security scope

**Status:** Fixed

- [x] Declare the MVP Web API local-only.
- [x] Require plain-HTTP binding to `127.0.0.1`.
- [x] Record that HTTPS has not been configured or tested.
- [ ] Add TLS/HTTPS before public or remote deployment.
- [ ] Add real sessions, scoped keys, and multi-user isolation before public deployment.

### Public roadmap

**Status:** Fixed

- [x] Keep the public roadmap concise and focused on upcoming work.
- [x] Move completed implementation history to release history and changelog.
- [x] Keep first-impression status accurate and avoid unsupported historical counts.
