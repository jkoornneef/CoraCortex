"""Tests for the safe evaluation module and the calculate / run_python tools.

The security assertions here matter more than the arithmetic ones: the LLM
may be acting on instructions found in ingested content, so its tool output
is untrusted input.
"""

from __future__ import annotations

import pytest

from src.llm.agent_tools import _handle_calculate, _handle_run_python
from src.llm.safe_eval import (
    ExpressionError,
    evaluate_expression,
    validate_snippet,
)


# ---------------------------------------------------------------------------
# evaluate_expression — arithmetic correctness
# ---------------------------------------------------------------------------

class TestArithmetic:
    @pytest.mark.parametrize(
        "expr,expected",
        [
            ("12 + 6 * 7", 54),                 # BEDMAS
            ("(12 + 6) * 7", 126),              # explicit grouping
            ("2 + 3 * 4 - 6 / 3", 12.0),
            ("2 ** 10", 1024),
            ("2 ** 0.5", 2 ** 0.5),
            ("10 // 3", 3),
            ("10 % 3", 1),
            ("-5 + 3", -2),
            ("+7", 7),
            ("1.5 * 4", 6.0),
            ("sqrt(16)", 4.0),
            ("math.sqrt(16)", 4.0),
            ("pi", 3.141592653589793),
            ("log(1)", 0.0),
            ("floor(2.7)", 2.0),
            ("factorial(5)", 120.0),
        ],
    )
    def test_evaluates(self, expr, expected):
        assert evaluate_expression(expr) == pytest.approx(expected)

    def test_real_world_trip_cost(self):
        """The motivating example from the design discussion."""
        got = evaluate_expression(
            "(1500/100*7)*3.78541*3.50 + 4*120 + 4*(7+12+21)"
        )
        assert got == pytest.approx(2031.138, abs=0.01)

    def test_cylinder_volume(self):
        got = evaluate_expression("(3.14159 * 12) ** 2 * 10")
        assert got == pytest.approx(14212.2, abs=0.1)


# ---------------------------------------------------------------------------
# evaluate_expression — must reject
# ---------------------------------------------------------------------------

class TestExpressionRejects:
    @pytest.mark.parametrize(
        "expr",
        [
            # Sandbox escapes
            "__import__('os').system('dir')",
            "().__class__.__bases__",
            "math.__loader__",
            "math.__dict__",
            "[].__class__",
            "open('/etc/passwd').read()",
            "eval('1')",
            "exec('x=1')",
            "globals()",
            "getattr(1, 'real')",
            # Non-numeric / unsupported
            "'abc'",
            "[1,2]",
            "(1,2)",
            "None",
            "True",
            "x + 1",
            "[i for i in range(3)]",
            "(lambda: 1)()",
            # Malformed / hostile
            "",
            "   ",
            "1 +",
            "1/0",
            "1 // 0",
            "1 % 0",
            "10 ** 400",
            "1e308 * 10",
            "a" * 3000,
        ],
    )
    def test_rejected(self, expr):
        with pytest.raises(ExpressionError):
            evaluate_expression(expr)

    def test_non_string_input(self):
        with pytest.raises(ExpressionError):
            evaluate_expression(None)

    def test_error_messages_are_informative(self):
        with pytest.raises(ExpressionError, match="division by zero"):
            evaluate_expression("1/0")
        with pytest.raises(ExpressionError, match="numeric literals"):
            evaluate_expression("'x'")


# ---------------------------------------------------------------------------
# validate_snippet — run_python gate
# ---------------------------------------------------------------------------

class TestSnippetAllowed:
    @pytest.mark.parametrize(
        "code",
        [
            "print(2 + 3 * 4)",
            "import math\nprint(math.sqrt(16))",
            "from math import pi\nprint(pi * 2)",
            "import statistics\nprint(statistics.mean([1, 2, 3, 4]))",
            "total = 0\nfor i in [1, 2, 3]:\n    total += i\nprint(total)",
            "x = 3\ny = 4\nprint(x ** 2 + y ** 2)",
            "print(round(2 / 3, 4))",
            "print(abs(-5), max(1, 9), min(1, 9), sum([1, 2]))",
        ],
    )
    def test_allowed(self, code):
        validate_snippet(code)  # must not raise


class TestSnippetRejected:
    @pytest.mark.parametrize(
        "code",
        [
            # Filesystem / process
            "import os\nos.system('dir')",
            "import subprocess",
            "import socket",
            "import shutil",
            "open('secret.txt').read()",
            "print(open('/etc/passwd').read())",
            # Dynamic execution
            "eval('1+1')",
            "exec('x=1')",
            "__import__('os').system('calc')",
            "compile('1', '<s>', 'eval')",
            # Dunder / reflection
            "print(getattr(__builtins__, 'open'))",
            "print(globals())",
            "import math\nprint(math.__dict__)",
            # Definitions execute at definition time
            "class A:\n    pass\nprint(A)",
            "def f():\n    import os\nprint(f)",
            # Comprehensions / lambdas
            "print([x for x in range(5)])",
            "f = (lambda: 1)\nprint(f())",
            "print({k: 1 for k in range(3)})",
            # Misc
            "",
            "   ",
            "x = = 3",
        ],
    )
    def test_rejected(self, code):
        with pytest.raises(ExpressionError):
            validate_snippet(code)

    def test_oversized_snippet(self):
        with pytest.raises(ExpressionError, match="too long"):
            validate_snippet("x = 1\n" * 5000)


# ---------------------------------------------------------------------------
# The calculate agent tool
# ---------------------------------------------------------------------------

class TestCalculateTool:
    def test_expression_form(self):
        out = _handle_calculate({"expression": "12 + 6 * 7"})
        assert out["result"] == 54
        assert out["expression"] == "12 + 6 * 7"

    def test_integral_float_is_returned_as_int(self):
        """17 * 6 should read as 102, not 102.0."""
        out = _handle_calculate({"expression": "sqrt(10404)"})
        assert out["result"] == 102
        assert isinstance(out["result"], int)

    def test_genuine_float_preserved(self):
        out = _handle_calculate({"expression": "10 / 4"})
        assert out["result"] == 2.5

    def test_legacy_operation_form_is_rejected(self):
        """The operation/left/right shape was removed.

        Nothing produced it once the skill document moved to the
        expression-only wording, so accepting it only masked a malformed
        call.  Pin the strict contract so it cannot creep back in.
        """
        out = _handle_calculate(
            {"operation": "multiply", "left": 17, "right": 6}
        )
        assert out["error"] == "expression is required"
        assert "result" not in out

    def test_missing_expression_errors(self):
        out = _handle_calculate({})
        assert out["error"] == "expression is required"

    def test_errors_are_returned_not_raised(self):
        out = _handle_calculate({"expression": "1/0"})
        assert "error" in out
        out = _handle_calculate({"expression": "__import__('os')"})
        assert "error" in out
        out = _handle_calculate({})
        assert "error" in out

    def test_hostile_expression_returns_error(self):
        out = _handle_calculate({"expression": "open('/etc/passwd').read()"})
        assert "error" in out
        assert "result" not in out


# ---------------------------------------------------------------------------
# The run_python tool end-to-end
# ---------------------------------------------------------------------------

class TestRunPythonTool:
    def test_runs_valid_arithmetic(self):
        out = _handle_run_python({"code": "print(6 * 7)"})
        assert out["success"] is True
        assert out["stdout"].strip() == "42"

    def test_runs_math_snippet(self):
        out = _handle_run_python(
            {"code": "import math\nprint(math.sqrt(16))"}
        )
        assert out["success"] is True
        assert out["stdout"].strip() == "4.0"

    @pytest.mark.parametrize(
        "code",
        [
            "import os\nos.system('dir')",
            "open('C:/Windows/win.ini').read()",
            "__import__('os').system('calc')",
            "eval('1+1')",
            "class A:\n    pass\nprint(A)",
        ],
    )
    def test_rejects_dangerous_snippets_before_executing(self, code):
        out = _handle_run_python({"code": code})
        assert out.get("rejected") is True
        assert "error" in out
        # Nothing ran: there is no exit code.
        assert "exit_code" not in out

    def test_missing_code(self):
        assert "error" in _handle_run_python({})
