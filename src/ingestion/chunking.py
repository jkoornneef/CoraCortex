"""Deterministic, structure-aware text chunking for document ingestion."""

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
