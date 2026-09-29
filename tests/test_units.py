"""Tests for src/llm/units.py and the convert_units agent tool.

All values are asserted against pint's own results, so these are
regression guards on the wrapper (guards, rounding, error mapping) rather
than an independent check of physics.
"""

from __future__ import annotations

import pytest

from src.llm.agent_tools import _handle_convert_units
from src.llm.units import (
    MAX_MAGNITUDE,
    ConversionError,
    convert,
    get_registry,
)


# ---------------------------------------------------------------------------
# Core conversions
# ---------------------------------------------------------------------------

class TestConversions:
    def test_temperature_offset(self):
        """Offset units are the reason pint exists here — 450F is 232.22C."""
        result = convert(450, "degF", "degC")
        assert result["exact"] == pytest.approx(232.2222, abs=1e-3)
        assert result["value"] == 232.2  # rounded to 4 significant digits
        assert result["unit"] == "degC"

    def test_temperature_offset_negative(self):
        result = convert(-40, "degF", "degC")
        assert result["value"] == pytest.approx(-40.0)

    def test_mass(self):
        assert convert(2.5, "kg", "lb")["exact"] == pytest.approx(5.5116, abs=1e-3)

    def test_length(self):
        assert convert(10, "cm", "inch")["exact"] == pytest.approx(3.93701, abs=1e-4)

    def test_volume(self):
        assert convert(1, "liter", "gallon")["exact"] == pytest.approx(0.264172, abs=1e-5)

    def test_speed_compound_unit(self):
        """km/h is a compound unit, not a single token."""
        result = convert(100, "km/h", "mph")
        assert result["exact"] == pytest.approx(62.1371, abs=1e-3)
        assert result["value"] == 62.14

    def test_distance(self):
        assert convert(100, "km", "mile")["exact"] == pytest.approx(62.1371, abs=1e-3)

    def test_round_trip_is_stable(self):
        there = convert(36.6, "degC", "degF")["exact"]
        back = convert(there, "degF", "degC")["exact"]
        assert back == pytest.approx(36.6, abs=1e-6)

    def test_same_unit_is_identity(self):
        assert convert(7, "kg", "kg")["value"] == 7

    def test_accepts_int_and_float_and_str(self):
        assert convert(1, "m", "cm")["value"] == pytest.approx(100)
        assert convert(1.0, "m", "cm")["value"] == pytest.approx(100)
        assert convert("1", "m", "cm")["value"] == pytest.approx(100)

    def test_negative_value(self):
        assert convert(-5, "km", "mile")["exact"] < 0

    def test_returns_from_block_for_auditability(self):
        result = convert(450, "degF", "degC")
        assert result["from"] == {"value": 450.0, "unit": "degF"}

    def test_integral_result_is_int(self):
        """Matches `calculate`'s convention: 5 kg reads as 5, not 5.0."""
        assert convert(2, "kg", "kg")["value"] == 2
        assert isinstance(convert(2, "kg", "kg")["value"], int)


# ---------------------------------------------------------------------------
# Errors — every one must be a clean ConversionError, never a crash
# ---------------------------------------------------------------------------

class TestErrors:
    def test_unknown_unit(self):
        with pytest.raises(ConversionError, match="unknown unit"):
            convert(1, "flurb", "kg")

    def test_incompatible_dimensions(self):
        with pytest.raises(ConversionError, match="cannot convert"):
            convert(1, "kg", "degC")

    def test_empty_unit_rejected(self):
        """pint would read '' as dimensionless and return 1.0 — we refuse."""
        with pytest.raises(ConversionError, match="empty"):
            convert(1, "", "kg")
        with pytest.raises(ConversionError, match="empty"):
            convert(1, "kg", "   ")

    def test_none_unit_rejected(self):
        with pytest.raises(ConversionError, match="required"):
            convert(1, None, "kg")

    def test_overlong_unit_rejected(self):
        with pytest.raises(ConversionError, match="too long"):
            convert(1, "a" * 200, "kg")

    def test_syntax_rejected_before_pint(self):
        with pytest.raises(ConversionError, match="not a plain unit name"):
            convert(1, "kg + 3", "lb")

    def test_non_numeric_value(self):
        with pytest.raises(ConversionError, match="must be a number"):
            convert("banana", "kg", "lb")

    def test_none_value(self):
        with pytest.raises(ConversionError, match="must be a number"):
            convert(None, "kg", "lb")

    def test_nan_and_inf_rejected(self):
        with pytest.raises(ConversionError, match="finite"):
            convert(float("nan"), "kg", "lb")
        with pytest.raises(ConversionError, match="finite"):
            convert(float("inf"), "kg", "lb")

    def test_compound_nonsense_rejected(self):
        """degF * degC is technically a unit but a meaningless conversion."""
        with pytest.raises(ConversionError):
            convert(1, "degF*degC", "kg")

    def test_error_is_valueerror_subclass(self):
        """Callers already handling safe_eval's ValueError keep working."""
        assert issubclass(ConversionError, ValueError)


class TestCodeInjection:
    """The unit string is model-supplied, so it is untrusted input.

    pint parses with a grammar and never evals, so these should all fail
    as ordinary errors.  This test exists to prove that stays true.
    """

    @pytest.mark.parametrize("hostile", [
        "__import__('os').system('dir')",
        "().__class__.__bases__",
        "kg; import os",
        "$(rm -rf /)",
        "`whoami`",
        "kg' or '1'=='1",
    ])
    def test_hostile_unit_strings_do_not_execute(self, hostile):
        with pytest.raises(ConversionError):
            convert(1, hostile, "kg")

    def test_hostile_in_target_unit(self):
        with pytest.raises(ConversionError):
            convert(1, "kg", "__import__('os').system('dir')")

    def test_no_marker_of_execution(self):
        """If any of these ever *succeed*, something is very wrong."""
        result = convert(1, "kg", "lb")
        assert set(result) == {"value", "unit", "exact", "from"}


# ---------------------------------------------------------------------------
# Registry construction
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_registry_is_cached(self):
        """Building costs ~0.2s; the tool table imports this module."""
        assert get_registry() is get_registry()

    def test_offset_conversion_not_autoconverted(self):
        """autoconvert_offset_to_baseunit=False keeps degF honest."""
        import pint
        with pytest.raises(pint.errors.OffsetUnitCalculusError):
            (450 * get_registry().degF)


# ---------------------------------------------------------------------------
# Tool handler
# ---------------------------------------------------------------------------

class TestHandler:
    def test_documented_form(self):
        result = _handle_convert_units({
            "value": 450, "from_unit": "degF", "to_unit": "degC",
        })
        assert result["exact"] == pytest.approx(232.2222, abs=1e-3)
        assert result["unit"] == "degC"

    def test_phrase_form(self):
        """Models habitually emit '450 degF to degC' in one string."""
        result = _handle_convert_units({"conversion": "450 degF to degC"})
        assert result["exact"] == pytest.approx(232.2222, abs=1e-3)

    @pytest.mark.parametrize("phrase", [
        "100 km/h to mph",
        "10cm to inch",
        "2.5 kg in lb",
        "100 km -> mile",
    ])
    def test_phrase_variants(self, phrase):
        result = _handle_convert_units({"conversion": phrase})
        assert "error" not in result, result

    def test_phrase_rejects_compound_with_space(self):
        """A loose split would mangle this; the regex returns a clear error."""
        result = _handle_convert_units({"conversion": "100 km per h to mph"})
        assert "error" in result

    def test_unparseable_phrase(self):
        result = _handle_convert_units({"conversion": "convert some flour"})
        assert "error" in result
        assert "value" in result["error"]  # names the expected shape

    def test_missing_everything(self):
        result = _handle_convert_units({})
        assert "error" in result

    def test_error_is_returned_not_raised(self):
        """The tool contract is dict-in/dict-out; never raise at the LLM."""
        result = _handle_convert_units({
            "value": 1, "from_unit": "kg", "to_unit": "degC",
        })
        assert "error" in result
        assert "cannot convert" in result["error"]

    def test_phrase_with_zero(self):
        result = _handle_convert_units({"conversion": "0 degC to degF"})
        assert result["value"] == pytest.approx(32.0)


class TestMagnitudeGuard:
    def test_magnitude_cap_is_sane(self):
        assert MAX_MAGNITUDE > 1e16  # a light year in metres must convert
