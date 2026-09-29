"""Unit conversion backed by pint.

Companion to :mod:`src.llm.safe_eval`: ``calculate`` does arithmetic,
this does physics.  Hand-rolled conversion tables are a maintenance trap
(temperature offsets, density factors, unit systems all interact), so the
real registry is used instead.

Why a separate tool rather than a branch inside ``calculate``
-----------------------------------------------------------------
``calculate`` is a pure-AST evaluator with **no third-party dependency** —
it keeps working if pint is absent and cannot be coerced into doing
anything but arithmetic.  Unit parsing is a genuinely different problem
with different failure modes, so it gets its own surface.

Why ``ureg.Quantity(v, u)`` and not ``(v * ureg.u).to(...)``
-----------------------------------------------------------
Offset units (degF/degC) raise ``OffsetUnitCalculusError`` under
multiplication — ``(450 * ureg.degF)`` does **not** work.  Constructing a
Quantity directly is the supported path for every unit, offset or not.

Security
--------
The unit string comes from an LLM and is therefore untrusted.  pint parses
units with its own grammar and never ``eval``s them, so code injection is
not reachable (verified: ``__import__('os').system('dir')`` raises
``AssertionError``).  The guards below are correctness guards, not
sandboxing:

* length cap, so a pathological string cannot burn CPU in the parser;
* empty/whitespace units rejected — pint would silently treat ``""`` as
  ``dimensionless`` and report a meaningless factor of 1.0;
* numeric result required, so compound nonsense like ``degF * degC``
  cannot masquerade as a sensible answer;
* magnitude sanity range, to reject overflow to inf/nan.
"""

from __future__ import annotations

import logging
import math
import re
import threading

logger = logging.getLogger(__name__)


class ConversionError(ValueError):
    """Raised when a conversion cannot be performed or is not meaningful.

    Subclasses ``ValueError`` so callers that already handle the
    ``safe_eval`` error type keep working unchanged.
    """


# Pint's registry build is ~0.2s and the object is immutable once built,
# so it is created once and shared.  The lock guards first-use only: two
# threads racing here would merely build two registries, but the import
# machinery underneath is happier with a single lock.
_REGISTRY = None
_REGISTRY_LOCK = threading.Lock()

# A unit name is a short token; anything longer is a mistake or an attack.
MAX_UNIT_LENGTH = 64

# Refuse results outside this range.  Wide enough for every real
# conversion (a light year in metres is ~1e16); narrow enough that a
# degenerate compound unit cannot return a plausible-looking number.
MAX_MAGNITUDE = 1e300

# pint accepts a great deal of syntax we do not want from an LLM: unit
# definitions, arithmetic inside the unit, parentheses.  Conversions are
# plain names, optionally with a leading prefix (e.g. "km/h").
_UNIT_RE = re.compile(
    r"""^
    [A-Za-zµ°%][A-Za-z0-9_µ%]*        # leading unit name
    (?:/[A-Za-zµ°][A-Za-z0-9_µ°]*)*   # compound denominators, e.g. km/h
    $""",
    re.VERBOSE,
)


def get_registry():
    """Return the shared ``pint.UnitRegistry``, building it on first use.

    Imported lazily so that merely importing this module (which the agent
    tool table does at import time) does not pay the pint import cost.
    """
    global _REGISTRY
    if _REGISTRY is None:
        with _REGISTRY_LOCK:
            if _REGISTRY is None:
                import pint
                _REGISTRY = pint.UnitRegistry(
                    # Suppress the noisy "cannot operate with OffsetUnit"
                    # chatter on stderr; we raise a clean error ourselves.
                    autoconvert_offset_to_baseunit=False,
                )
    return _REGISTRY


def _clean_unit(raw, field: str) -> str:
    """Validate and normalise a unit string from the model."""
    if raw is None:
        raise ConversionError(f"{field} is required")
    unit = str(raw).strip()
    if not unit:
        # pint would read "" as dimensionless and happily return 1.0.
        raise ConversionError(
            f"{field} is empty — give an explicit unit such as 'kg' or 'degF'"
        )
    if len(unit) > MAX_UNIT_LENGTH:
        raise ConversionError(
            f"{field} is too long ({len(unit)} chars, max {MAX_UNIT_LENGTH})"
        )
    if not _UNIT_RE.match(unit):
        # Not a hard security boundary (pint's parser is safe); this just
        # turns confusing pint syntax errors into a clear message.
        raise ConversionError(
            f"{field} {unit!r} is not a plain unit name "
            f"(expected something like 'kg', 'degF', or 'km/h')"
        )
    return unit


def convert(value: float, from_unit: str, to_unit: str) -> dict:
    """Convert ``value`` from one unit to another.

    Parameters
    ----------
    value:
        The magnitude to convert.  May be int or float.
    from_unit, to_unit:
        Unit names understood by pint, e.g. ``"degF"``, ``"kg"``, ``"mi"``.

    Returns
    -------
    dict
        ``{"value": float, "unit": str, "from": {"value", "unit"}, ...}``.
        The value is rounded to a readable precision *for display only*;
        ``exact`` carries the unrounded magnitude for callers that need it.

    Raises
    ------
    ConversionError
        For unknown units, incompatible dimensions, non-numeric values,
        or a result outside the sanity range.
    """
    ureg = get_registry()

    src = _clean_unit(from_unit, "from_unit")
    dst = _clean_unit(to_unit, "to_unit")

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ConversionError(f"value must be a number, got {value!r}") from None
    if numeric != numeric or numeric in (float("inf"), float("-inf")):
        raise ConversionError(f"value must be finite, got {value!r}")

    try:
        quantity = ureg.Quantity(numeric, src)
    except Exception as exc:  # pint raises many unrelated types
        raise ConversionError(f"unknown unit {src!r}: {exc}") from exc

    try:
        result = quantity.to(dst)
    except Exception as exc:
        # Covers DimensionalityError (kg -> degC) and friends.  The message
        # from pint names both units, which is what the model needs.
        raise ConversionError(f"cannot convert {src!r} to {dst!r}: {exc}") from exc

    magnitude = float(result.magnitude)
    if magnitude != magnitude or abs(magnitude) > MAX_MAGNITUDE:
        raise ConversionError(
            f"conversion produced an unusable result "
            f"(magnitude {magnitude!r}) — check the units are compatible"
        )

    return {
        "value": _tidy(magnitude),
        "unit": dst,
        "exact": magnitude,
        "from": {"value": numeric, "unit": src},
    }


def _tidy(magnitude: float) -> float | int:
    """Round for readability without lying about precision.

    Keeps the 4 most significant digits and drops trailing zeros, so
    232.2222 -> 232.2, 62.13711 -> 62.14, 0.264172 -> 0.2642.  Returns an
    ``int`` for integral results, matching the convention ``calculate``
    uses so 5 kg reads as ``5`` rather than ``5.0``.
    """
    if magnitude == int(magnitude) and abs(magnitude) < 1e15:
        return int(magnitude)

    if magnitude == 0:
        return 0.0

    # Decimal places that leave 4 significant digits: 232.222 -> 1 dp,
    # 62.1371 -> 2 dp, 0.264172 -> 4 dp.
    places = 3 - math.floor(math.log10(abs(magnitude)))
    rounded = round(magnitude, places)

    result = float(rounded)
    if result == int(result) and abs(result) < 1e15:
        return int(result)
    return result
