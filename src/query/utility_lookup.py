"""Code-owned answers for clock, unit and currency questions.

The classifier only *extracts* the request (tool name + arguments); this
module validates it, runs the existing agent-tool backends, and renders the
reply in code.  The reply is never handed back to an LLM, so the number the
user sees is the number the backend returned.

Every function returns ``None`` when it cannot produce a trustworthy answer,
and the caller then carries on down the normal pipeline.
"""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

UTILITY_TOOLS: frozenset[str] = frozenset(
    {"get_current_time", "convert_units", "convert_currency"}
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def sanitize(raw: Any) -> dict[str, Any] | None:
    """Validate the classifier's ``utility`` field; ``None`` if unusable."""
    if not isinstance(raw, dict):
        return None
    tool = raw.get("tool")
    args = raw.get("args")
    if tool not in UTILITY_TOOLS:
        return None
    if not isinstance(args, dict):
        args = {}

    if tool == "get_current_time":
        tz = _text(args.get("timezone"))
        return {"tool": tool, "args": {"timezone": tz} if tz else {}}

    if tool == "convert_units":
        value = _number(args.get("value"))
        src, dst = _text(args.get("from_unit")), _text(args.get("to_unit"))
        if value is None or not src or not dst:
            return None
        return {"tool": tool, "args": {"value": value, "from_unit": src, "to_unit": dst}}

    amount = _number(args.get("amount"))
    to_cur = _text(args.get("to_currency"))
    if amount is None or not to_cur:
        return None
    clean: dict[str, Any] = {"amount": amount, "to_currency": to_cur}
    from_cur = _text(args.get("from_currency"))
    if from_cur:
        clean["from_currency"] = from_cur
    return {"tool": tool, "args": clean}


def _fmt(value: float, *, places: int | None = None) -> str:
    if places is not None:
        return f"{value:,.{places}f}"
    if float(value).is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.6g}"


def _render_time(args: dict[str, Any]) -> str | None:
    from zoneinfo import ZoneInfo

    from src.clock import now

    name = args.get("timezone")
    if not name:
        from src.llm.time_awareness import get_timezone

        name = get_timezone()
    try:
        local = now().astimezone(ZoneInfo(name))
    except Exception:  # noqa: BLE001 — unknown zone: let the normal path answer
        logger.info("[utility] unknown timezone %r", name)
        return None
    clock = f"{local:%I:%M %p}".lstrip("0")
    return f"It is {clock} on {local:%A, %B} {local.day}, {local.year} in {name} ({local:%Z})."


def _render_units(args: dict[str, Any]) -> str | None:
    from src.llm.units import ConversionError, convert

    try:
        result = convert(args["value"], args["from_unit"], args["to_unit"])
    except ConversionError as exc:
        logger.info("[utility] unit conversion failed: %s", exc)
        return None
    src = result["from"]
    return f"{_fmt(src['value'])} {src['unit']} = {_fmt(result['value'])} {result['unit']}"


def _render_currency(args: dict[str, Any]) -> str | None:
    from src.llm.currency import RateError, convert_currency

    try:
        result = convert_currency(
            args["amount"], args["to_currency"], args.get("from_currency")
        )
    except RateError as exc:
        logger.info("[utility] currency conversion failed: %s", exc)
        return None
    line = (
        f"{_fmt(result['amount'], places=2)} {result['from']} = "
        f"{_fmt(result['result'], places=2)} {result['to']}"
    )
    if result["from"] == result["to"]:
        return line
    note = f"reference rate {result['rate']}"
    if result.get("as_of"):
        note += f", as of {result['as_of']}"
    if result.get("stale"):
        note += f"; stale — {result.get('age_hours')}h old"
    return f"{line} ({note})"


_RENDERERS = {
    "get_current_time": _render_time,
    "convert_units": _render_units,
    "convert_currency": _render_currency,
}


def answer(utility: Any) -> str | None:
    """Run a sanitized utility request and return the finished reply."""
    clean = sanitize(utility)
    if clean is None:
        return None
    try:
        return _RENDERERS[clean["tool"]](clean["args"])
    except Exception:  # noqa: BLE001 — a lookup must never break the turn
        logger.warning("[utility] %s failed", clean["tool"], exc_info=True)
        return None
