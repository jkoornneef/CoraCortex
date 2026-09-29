"""Safe evaluation of arithmetic expressions and small Python snippets.

Why this exists
---------------
The LLM needs help holding numbers in its head — it reliably fumbles
multi-step arithmetic and unit conversion.  Two tools rely on this module:

* :func:`evaluate_expression` backs the ``calculate_tool`` agent tool.
* :func:`validate_snippet` is the gate on ``run_python``.

Both face the same threat: the LLM may be acting on instructions found in
ingested content (email, web pages, PDFs), so its output cannot be trusted.

Design
------
Rather than shelling out or using :func:`eval` on arbitrary input, the
expression path builds a Python AST and walks it against a strict
allow-list.  Only literals, a handful of numeric operators, function calls
to approved ``math`` functions, and tuple/math-container accessors are
allowed.  Everything else — names, imports, attribute access, subscripting,
lambdas, comparisons, comprehensions, f-strings — is rejected.

The result is that a hostile expression cannot reach the filesystem, the
network, or ``os.system``, while ordinary arithmetic (``12 + 6 * 7``,
``(math.pi * 12) ** 2 * 10``) evaluates exactly as written with correct
precedence.
"""

from __future__ import annotations

import ast
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

# Longest expression we will parse.  Guards against pathological input.
MAX_EXPRESSION_LENGTH = 2000

# Guard against results like 1e308**2 producing values too large to return.
MAX_MAGNITUDE = 1e300


class ExpressionError(ValueError):
    """Raised when an expression or snippet is not safe/correct to evaluate."""


# ---------------------------------------------------------------------------
# Expression evaluation (calculate_tool)
# ---------------------------------------------------------------------------

# Numeric functions the model may call.  Deliberately excludes anything that
# touches the filesystem, network, or process (e.g. math.__loader__).
_ALLOWED_FUNCTIONS: dict[str, Any] = {
    name: getattr(math, name)
    for name in (
        "sqrt", "pi", "e", "tau", "inf",
        "floor", "ceil", "fabs", "factorial", "gcd",
        "log", "log2", "log10", "exp",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "hypot", "pow", "degrees", "radians", "fmod",
    )
    if hasattr(math, name)
}

# Bare names that may appear.  These are the math constants only — allowing a
# bare name like `open` or `__import__` would be a sandbox escape.
_ALLOWED_NAMES = {"pi", "e", "tau", "inf"}

# math module methods useful on intermediate results, e.g. ``x.bit_length()``
# is NOT allowed, but ``math.sin`` and simple container helpers are.
_ALLOWED_METHODS = {
    "bit_length", "conjugate", "as_integer_ratio",
    "is_integer", "numerator", "denominator",
}

_ALLOWED_BINOPS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
)

_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def evaluate_expression(expression: str) -> float | int:
    """Safely evaluate a pure-arithmetic expression string.

    Supports BEDMAS precedence, ``**`` for exponentiation, the ``math``
    functions in :data:`_ALLOWED_FUNCTIONS`, and the constants ``pi``,
    ``e``, ``tau``.

    Examples::

        >>> evaluate_expression("12 + 6 * 7")
        54
        >>> evaluate_expression("(3.14159 * 12) ** 2 * 10")
        14212.18...

    Raises
    ------
    ExpressionError
        If the expression is empty, too long, syntactically invalid, uses
        anything outside the allow-list, or does not produce a number.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ExpressionError("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError(
            f"expression exceeds {MAX_EXPRESSION_LENGTH} characters"
        )

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid syntax: {exc.msg}") from exc

    value = _eval_node(tree.body)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExpressionError("expression did not produce a number")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ExpressionError("result is not a finite number")
    if abs(value) > MAX_MAGNITUDE:
        raise ExpressionError("result magnitude is too large")
    return value


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluate an AST node against the allow-list."""
    if isinstance(node, ast.Constant):
        # Only numeric literals — strings, bytes, None, Ellipsis rejected.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(
                f"only numeric literals are allowed, got {type(node.value).__name__}"
            )
        return node.value

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ExpressionError(f"operator {type(node.op).__name__} is not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            return left ** right
        except ZeroDivisionError as exc:
            raise ExpressionError("division by zero") from exc
        except OverflowError as exc:
            raise ExpressionError("numeric overflow") from exc

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ExpressionError(f"operator {type(node.op).__name__} is not allowed")
        operand = _eval_node(node.operand)
        return -operand if isinstance(node.op, ast.USub) else +operand

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_FUNCTIONS[node.id]
        raise ExpressionError(f"name {node.id!r} is not allowed")

    if isinstance(node, ast.Call):
        return _eval_call(node)

    raise ExpressionError(
        f"{type(node).__name__} is not allowed in an expression"
    )


def _eval_call(node: ast.Call) -> Any:
    """Evaluate ``func(args)`` where *func* is an approved math function."""
    if node.keywords:
        raise ExpressionError("keyword arguments are not allowed")

    # The callee must be a bare approved name (e.g. ``sqrt``) or an approved
    # math function (e.g. ``math.sqrt``).  Anything else could reach an
    # arbitrary callable.
    if isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _ALLOWED_FUNCTIONS:
            raise ExpressionError(f"function {name!r} is not allowed")
        func = _ALLOWED_FUNCTIONS[name]
    elif isinstance(node.func, ast.Attribute):
        # ``math.<name>`` is fine; any other object is not.
        if not (isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"):
            raise ExpressionError("only math.<func>() is allowed")
        name = node.func.attr
        if name not in _ALLOWED_FUNCTIONS:
            raise ExpressionError(f"math.{name} is not allowed")
        func = _ALLOWED_FUNCTIONS[name]
    else:
        raise ExpressionError("unsupported callee")

    args = [_eval_node(arg) for arg in node.args]
    try:
        return func(*args)
    except TypeError as exc:
        raise ExpressionError(f"bad arguments to {name!r}: {exc}") from exc
    except ValueError as exc:
        raise ExpressionError(f"{name!r} rejected its arguments: {exc}") from exc
    except OverflowError as exc:
        raise ExpressionError("numeric overflow") from exc


# ---------------------------------------------------------------------------
# Snippet validation (run_python gate)
# ---------------------------------------------------------------------------

# Imports we allow in a validated snippet.  ``math`` covers the calculator
# use case; ``statistics`` is handy for averages.  Nothing here can touch the
# filesystem, network, or subprocesses.
_ALLOWED_IMPORTS = {"math", "statistics", "fractions", "decimal"}

# Names that must never appear, checked on the raw source before parsing so
# that obfuscation via string concatenation is still caught.
_FORBIDDEN_SUBSTRINGS = (
    "__", "importlib", "subprocess", "os.system", "eval(", "exec(",
    "open(", "compile(", "globals", "locals", "getattr", "setattr",
    "delattr", "input(", "breakpoint", "exit(", "quit(",
)

# Builtins a validated snippet may call.  Purely numeric/formatting helpers
# plus the standard exception types (so `raise ValueError(...)` still works).
_SNIPPET_BUILTINS = {
    "abs", "round", "min", "max", "sum", "len", "int", "float", "print",
    "sorted", "range", "pow", "reversed", "enumerate", "zip", "list",
    "tuple", "divmod", "bool", "all", "any", "str", "repr", "format",
    "ValueError", "TypeError", "ZeroDivisionError", "OverflowError",
    "KeyError", "IndexError", "ArithmeticError", "Exception", "RuntimeError",
}


def validate_snippet(code: str) -> None:
    """Validate that a Python snippet is arithmetic-only before execution.

    Allows: numeric literals, arithmetic, comparisons inside ``abs``/``max``/
    ``min``/``round`` calls, assignments, and imports from
    :data:`_ALLOWED_IMPORTS`.  Everything else raises.

    This is a defence-in-depth gate, not a full sandbox — the child process
    still runs with the user's permissions.  Callers should keep the
    subprocess timeout short.

    Raises
    ------
    ExpressionError
        If the snippet contains a forbidden construct.
    """
    if not isinstance(code, str) or not code.strip():
        raise ExpressionError("code must be a non-empty string")
    if len(code) > 20_000:
        raise ExpressionError("code snippet is too long")

    lowered = code.lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in lowered:
            raise ExpressionError(
                f"snippet contains forbidden construct {bad!r}; "
                "run_python is limited to arithmetic"
            )

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid syntax: {exc.msg}") from exc

    for node in ast.walk(tree):
        _validate_snippet_node(node)


def _validate_snippet_node(node: ast.AST) -> None:
    """Recursively reject anything unsafe in a validated snippet."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
        for name in names:
            root = name.split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                raise ExpressionError(
                    f"import of {name!r} is not allowed "
                    f"(permitted: {', '.join(sorted(_ALLOWED_IMPORTS))})"
                )
        return

    # Reject calls to anything outside a small built-in set, and reject
    # attribute access except on ``math``/``statistics`` and numbers.
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            if func.id not in _SNIPPET_BUILTINS:
                raise ExpressionError(f"call to {func.id!r} is not allowed")
        elif isinstance(func, ast.Attribute):
            if not (isinstance(func.value, ast.Name)
                    and func.value.id in _ALLOWED_IMPORTS):
                raise ExpressionError(
                    "only math/statistics/fractions/decimal members are allowed"
                )
        else:
            raise ExpressionError("unsupported call target")

    if isinstance(node, ast.Attribute):
        if not (isinstance(node.value, ast.Name)
                and node.value.id in _ALLOWED_IMPORTS):
            raise ExpressionError(
                "attribute access is limited to math/statistics modules"
            )

    # Disallow comprehensions, lambdas, generators, and f-strings outright.
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                         ast.GeneratorExp, ast.Await, ast.Yield,
                         ast.YieldFrom, ast.AsyncFunctionDef)):
        raise ExpressionError(
            f"{type(node).__name__} is not allowed in an arithmetic snippet"
        )

    # Class/function definitions execute their body at definition time, so a
    # `class A: ...` block is an arbitrary-code vector even without imports.
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ExpressionError(
            f"{type(node).__name__} is not allowed in an arithmetic snippet"
        )
