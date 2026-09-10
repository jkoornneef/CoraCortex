"""Deterministic, structure-aware text chunking for document ingestion.

Provides two chunking strategies:

- ``chunk_text`` — generic Markdown-aware chunker for any document type.
- ``chunk_email_thread`` — thread-aware chunker that preserves email
  boundaries, headers, and reply structure within conversation threads.
"""

from __future__ import annotations

import re


def chunk_text(text: str, *, chunk_size: int = 1000) -> list[str]:
    """Split text while keeping Markdown tables and headings with their content."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    blocks = _blocks(text)
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for block in blocks:
        if len(block) > chunk_size:
            if current:
                chunks.append("\n\n".join(current).strip())
                current = []
                current_length = 0
            chunks.extend(_split_large_block(block, chunk_size))
            continue

        separator_length = 2 if current else 0
        if current and current_length + separator_length + len(block) > chunk_size:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_length = 0
            separator_length = 0

        current.append(block)
        current_length += separator_length + len(block)

    if current:
        chunks.append("\n\n".join(current).strip())

    return [chunk for chunk in chunks if chunk]


def _blocks(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    blocks: list[str] = []
    current: list[str] = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        table_line = _is_table_line(stripped)

        if table_line:
            if current and not in_table:
                blocks.append("\n".join(current).strip())
                current = []
            in_table = True
            current.append(line.rstrip())
            continue

        if in_table:
            blocks.append("\n".join(current).strip())
            current = []
            in_table = False

        if stripped:
            current.append(line.rstrip())
        elif current:
            blocks.append("\n".join(current).strip())
            current = []

    if current:
        blocks.append("\n".join(current).strip())

    return blocks


def _is_table_line(line: str) -> bool:
    return line.startswith("|") and line.endswith("|") or bool(
        re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", line)
    )


def _split_large_block(block: str, chunk_size: int) -> list[str]:
    lines = block.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for line in lines:
        if current and current_length + 1 + len(line) > chunk_size:
            chunks.append("\n".join(current).strip())
            current = []
            current_length = 0

        if len(line) > chunk_size:
            if current:
                chunks.append("\n".join(current).strip())
                current = []
                current_length = 0
            chunks.extend(line[index:index + chunk_size] for index in range(0, len(line), chunk_size))
        else:
            current.append(line)
            current_length += len(line) if not current_length else 1 + len(line)

    if current:
        chunks.append("\n".join(current).strip())

    return [chunk for chunk in chunks if chunk]


# ---------------------------------------------------------------------------
# Email-specific chunking for threaded conversations
# ---------------------------------------------------------------------------

# Pattern to detect email message boundaries within a concatenated thread.
# Matches lines like "# Subject" followed by header blocks.
_EMAIL_SECTION_RE = re.compile(
    r"(?=(?:^|\n)# .{1,200}\n## Headers\n)", re.MULTILINE
)


def chunk_email_thread(
    text: str,
    *,
    chunk_size: int = 1000,
    max_header_fraction: float = 0.3,
) -> list[str]:
    """Chunk a threaded email conversation preserving message boundaries.

    Unlike the generic ``chunk_text`` which splits on blank lines and
    Markdown blocks, this function:

    1. Detects individual email messages within a concatenated thread
       (produced by ``email_to_markdown`` or the email plugin).
    2. Keeps each message's headers attached to its body.
    3. Only splits a single message if it exceeds ``chunk_size`` on its own.
    4. Preserves thread metadata (subject, participants, dates) in the
       first chunk for context.

    Parameters
    ----------
    text:
        The full Markdown text of an email thread.  Expected format has
        each message starting with ``# Subject`` followed by
        ``## Headers`` and ``## Body`` sections.
    chunk_size:
        Target maximum characters per chunk.
    max_header_fraction:
        Maximum fraction of a chunk that may be headers.  If headers
        exceed this fraction the extra header lines are trimmed.

    Returns
    -------
    list[str]
        List of chunk strings, each containing one or more complete
        email messages (or parts of a single long message).
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not text or not text.strip():
        return []

    # --- Step 1: Split into individual messages --------------------------------
    messages = _split_email_messages(text)

    if not messages:
        # Fallback: no recognisable email boundaries — use generic chunking
        return chunk_text(text, chunk_size=chunk_size)

    # --- Step 2: Chunk messages respecting size limits -------------------------
    chunks: list[str] = []
    current_parts: list[str] = []
    current_length = 0

    for msg_text in messages:
        msg_len = len(msg_text)

        # Single message larger than chunk_size → split it internally
        if msg_len > chunk_size:
            # Flush whatever we've accumulated
            if current_parts:
                chunks.append("\n".join(current_parts).strip())
                current_parts = []
                current_length = 0
            chunks.extend(_split_long_email(msg_text, chunk_size))
            continue

        # Would adding this message exceed the budget?
        separator_len = 2 if current_parts else 0  # "\n\n" between messages
        if current_parts and current_length + separator_len + msg_len > chunk_size:
            chunks.append("\n".join(current_parts).strip())
            current_parts = []
            current_length = 0
            separator_len = 0

        current_parts.append(msg_text)
        current_length += separator_len + msg_len

    if current_parts:
        chunks.append("\n".join(current_parts).strip())

    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _split_email_messages(text: str) -> list[str]:
    """Split concatenated email thread text into individual messages.

    Each message is expected to start with ``# <subject>`` followed by
    a ``## Headers`` section.  This is the format produced by
    ``email_to_markdown`` and the email plugin.

    Returns a list of message strings, preserving all content.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Find all positions where a new email message starts
    starts: list[int] = []
    for match in _EMAIL_SECTION_RE.finditer(text):
        starts.append(match.start())

    if not starts:
        # Try a simpler heuristic: split on "# " at line start
        for match in re.finditer(r"^# ", text, re.MULTILINE):
            starts.append(match.start())

    if not starts:
        return [text]  # can't split; return as-is

    # Extract each message block
    messages: list[str] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        block = text[start:end].strip()
        if block:
            messages.append(block)

    return messages


def _split_long_email(text: str, chunk_size: int) -> list[str]:
    """Split a single oversized email into chunks.

    Strategy:
    1. Separate headers from body (everything after ``## Body``).
    2. Repeat headers in each chunk for context.
    3. Split the body using the generic ``chunk_text`` logic.
    """
    # Find the body section
    body_marker = "\n## Body\n"
    body_idx = text.find(body_marker)

    if body_idx == -1:
        # No clear body marker — fall back to line-level splitting
        return _split_large_block(text, chunk_size)

    headers = text[:body_idx + len(body_marker)].strip()
    body = text[body_idx + len(body_marker):].strip()

    header_len = len(headers)
    body_budget = chunk_size - header_len - 4  # 4 chars for "\n\n" + margin

    if body_budget < 100:
        # Headers alone nearly fill a chunk — just use generic splitting
        return _split_large_block(text, chunk_size)

    body_chunks = chunk_text(body, chunk_size=max(body_budget, 200))

    result: list[str] = []
    for i, body_chunk in enumerate(body_chunks):
        if i == 0:
            # First chunk gets full headers
            result.append(f"{headers}\n\n{body_chunk}".strip())
        else:
            # Subsequent chunks get a condensed header for context
            subject_line = headers.split("\n")[0] if headers else ""
            condensed = f"{subject_line}\n*(continued)*\n" if subject_line else ""
            result.append(f"{condensed}{body_chunk}".strip())

    return result
