---
name: currency
description: Convert an amount between currencies using published reference rates instead of estimating a rate from memory.
---

# Currency

For any conversion between two currencies, call `convert_currency` before
answering. Do not estimate a rate from memory and do not do the arithmetic
yourself.

```
convert_currency(amount=250, to_currency="GBP")
```

- `amount` and `to_currency` are required.
- Omit `from_currency` unless the user named a source currency — it
  defaults to the user's home currency.
- ISO 4217 codes: `USD`, `GBP`, `EUR`, `CAD`, `JPY`, `AED`, `THB`, and so on.

These are **published reference rates, not real-time**. The result includes
`as_of` and `age_hours`; when the user needs the exact figure their bank or
card issuer will apply, say that the real rate will differ.

When a result arrives with `stale: true`, the refresh failed and the cached
rate is being used — mention that it may have moved.

For a total that is already in one currency, use `calculate` to sum it and
`convert_currency` once at the end, rather than converting each line.
