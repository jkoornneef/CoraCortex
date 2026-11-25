"""Code-owned parsing for vacation durations and calendar spans.

No clock, network, or LLM is needed.  Callers retain the parsed basis
(calendar, workdays, or explicit) because "2 weeks" and "14 days" do not
necessarily mean the same planning assumption.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class ParsedDuration:
    text: str
    duration_days: int
    basis: str
    ambiguity: str | None = None
    workdays: int | None = None


def parse_duration(message: str) -> ParsedDuration | None:
    """Parse common vacation durations from natural language."""
    text = str(message or "").strip()
    if not text:
        return None

    match = re.search(
        r"\b(\d+)\s*(?:calendar\s+)?(?:day|days)\b",
        text,
        re.I,
    )
    if match:
        days = int(match.group(1))
        if days > 0:
            return ParsedDuration(text=text, duration_days=days, basis="calendar")

    match = re.search(r"\b(\d+)\s*(?:calendar\s+)?(?:week|weeks)\b", text, re.I)
    if match:
        weeks = int(match.group(1))
        if weeks > 0:
            return ParsedDuration(
                text=text,
                duration_days=weeks * 7,
                basis="calendar",
                ambiguity="week_count",
            )

    match = re.search(
        r"\b(\d+)\s*(?:work|working|business)\s*(?:day|days)\b",
        text,
        re.I,
    )
    if match:
        workdays = int(match.group(1))
        if workdays > 0:
            return ParsedDuration(
                text=text,
                duration_days=calendar_days_for_workdays(workdays),
                basis="workdays",
                workdays=workdays,
            )

    fortnight = re.search(r"\b(?:a\s+)?fortnight\b", text, re.I)
    if fortnight:
        return ParsedDuration(
            text=text,
            duration_days=14,
            basis="calendar",
            ambiguity="week_count",
        )
    return None


def calendar_days_for_workdays(workdays: int) -> int:
    """Estimate elapsed calendar days for a block of weekdays.

    This is an estimate, not a date proposal.  Exact departure/return dates
    must be derived from a real start date and calendar.
    """
    if workdays < 1:
        raise ValueError("workdays must be at least 1")
    import math
    return int(math.ceil(workdays * 7 / 5))


def resolve_date_span(
    *,
    start_date: str,
    duration_days: int,
) -> tuple[str, str]:
    """Return inclusive ISO start/end dates for a calendar-day duration."""
    if duration_days < 1:
        raise ValueError("duration_days must be at least 1")
    try:
        start = date.fromisoformat(str(start_date).strip()[:10])
    except (TypeError, ValueError) as exc:
        raise ValueError("start_date must be an ISO YYYY-MM-DD date") from exc
    end = start + timedelta(days=duration_days - 1)
    return start.isoformat(), end.isoformat()
