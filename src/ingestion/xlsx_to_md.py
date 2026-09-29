"""
XLSX → Markdown converter.

Renders each worksheet as a Markdown table under a ``## <SheetName>``
heading, so a multi-sheet workbook (a bank statement with a summary sheet
and a transaction sheet) stays navigable after ingestion.

Requires ``openpyxl``; if it is not installed the converter returns an
empty string and the caller skips the file.  Formulas are read as their
cached values (the ``data_only`` workbook) because the raw formula string
is not useful text for retrieval; a workbook with no cached values falls
back to formulas so we never silently emit an empty table.

Scope note:  only ``.xlsx`` (OOXML) is handled.  Legacy ``.xls`` is a
different binary format and is intentionally left unsupported.
"""

from __future__ import annotations

import io
import logging
from datetime import date, datetime, time

from src.ingestion.binary_io import FileInput, to_stream

logger = logging.getLogger(__name__)

#: Skip trailing all-empty rows produced by spreadsheet padding.
_MAX_SHEET_ROWS = 5000
_MAX_SHEET_COLS = 200


def xlsx_to_markdown(file_input: FileInput) -> str:
    """Convert an .xlsx workbook to Markdown, one section per worksheet.

    Parameters
    ----------
    file_input:
        A file path, raw bytes, or an open binary file-like object.

    Returns
    -------
    str
        Markdown with a ``## <sheet>`` heading and pipe table per sheet.
        Returns an empty string if the file cannot be read.
    """
    try:
        import openpyxl
    except ImportError:
        logger.debug("openpyxl not installed — skipping .xlsx extraction")
        return ""

    stream = to_stream(file_input)
    stream.seek(0)
    payload = stream.getvalue()

    # data_only=True yields cached formula results; fall back to the raw
    # (formula) workbook when values are missing, e.g. freshly written files.
    workbook = _load_workbook(openpyxl, payload, data_only=True)
    if workbook is None:
        workbook = _load_workbook(openpyxl, payload, data_only=False)
    if workbook is None:
        return ""

    sections: list[str] = []
    try:
        for sheet in workbook.worksheets:
            table = _render_sheet(sheet)
            if table:
                sections.append(f"## {_clean(sheet.title)}\n\n{table}")
    finally:
        try:
            workbook.close()
        except Exception:
            pass

    return "\n\n".join(sections).strip()


def _load_workbook(openpyxl, payload: bytes, *, data_only: bool):
    """Open *payload*, returning ``None`` on any failure."""
    try:
        return openpyxl.load_workbook(
            io.BytesIO(payload), data_only=data_only, read_only=True
        )
    except Exception as exc:
        logger.debug("Failed to open .xlsx (data_only=%s): %s", data_only, exc)
        return None


def _render_sheet(sheet) -> str:
    """Render one worksheet as a Markdown table, or ``""`` when it is empty."""
    try:
        rows = [
            [_cell(value) for value in row]
            for row in sheet.iter_rows(
                max_row=_MAX_SHEET_ROWS, max_col=_MAX_SHEET_COLS, values_only=True
            )
        ]
    except Exception as exc:
        logger.debug("Failed to read sheet %s: %s", getattr(sheet, "title", "?"), exc)
        return ""

    # Trim trailing blank rows.
    while rows and not any(cell.strip() for cell in rows[-1]):
        rows.pop()
    if not rows:
        return ""

    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""

    # Drop fully-empty leading and trailing columns.  ``iter_rows`` pads
    # every row out to ``max_col``, so without this a 3-column sheet would
    # render a 200-column table of empty pipes.
    width = max(len(r) for r in rows)

    def _col_used(index: int) -> bool:
        return any(
            r[index].strip() for r in rows if index < len(r)
        )

    first_col = next((i for i in range(width) if _col_used(i)), 0)
    last_col = next(
        (i for i in range(width - 1, -1, -1) if _col_used(i)), first_col
    )
    rows = [r[first_col:last_col + 1] for r in rows]
    width = last_col - first_col + 1

    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]

    lines = ["| " + " | ".join(_escape(c) for c in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in body:
        lines.append("| " + " | ".join(_escape(c) for c in row) + " |")
    return "\n".join(lines)


def _cell(value) -> str:
    """Stringify a spreadsheet cell value.

    Dates and times use ISO-8601 so a transaction date embeds as a
    searchable ``2026-01-15`` rather than a locale-formatted string.
    Floats that are whole numbers render without a trailing ``.0`` (so an
    account balance reads ``1200`` not ``1200.0``).
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _escape(value: str) -> str:
    """Make a cell safe inside a Markdown table (escape pipes, newlines)."""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _clean(value) -> str:
    return str(value or "").strip()
