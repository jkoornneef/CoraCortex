---
name: calculator
description: Calculate an exact arithmetic result. Use whenever a calculation must be correct, including multi-step sums, unit maths, and formulas.
---

# Calculator

For every arithmetic result, call `calculate` before answering. Do not
calculate the answer yourself and do not do the arithmetic in your head.

Pass a single expression string with no variables. Normal operator
precedence applies, so `12 + 6 * 7` is 54. Use parentheses to group.

```
calculate(expression="(3.14159 * 12) ** 2 * 10")
```

Available:

- Operators `+ - * / // % **` and parentheses
- Functions: `sqrt`, `log`, `log2`, `log10`, `exp`, `fabs`, `sin`, `cos`,
  `tan`, `atan2`, `floor`, `ceil`, `factorial`, `gcd`, `hypot`, `degrees`,
  `radians`
- Constants: `pi`, `e`, `tau`
- The `math.` prefix is optional: `sqrt(16)` and `math.sqrt(16)` are equal.

Break a long calculation into steps when that is easier to reason about, and
show the intermediate results in your answer.

For a calculation needing several statements, averages, or iteration, call
`calculate` more than once — once per expression — and report the steps.
`run_python` exists but is not available on this route; do not attempt it.