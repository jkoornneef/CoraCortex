r"""Ad-hoc live smoke test for the currency + weather skills.

Not part of the suite — this one talks to the real APIs. Run with:

    .venv\Scripts\python.exe scripts\smoke_currency_weather.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())

from src.llm.agent_tools import _handle_convert_currency as fx
from src.llm.agent_tools import _handle_get_weather as wx


def show(label, value):
    print(f"  {label:<34} {value}")


print("=== Q: what is $100 CAD in USD? (home currency from memory.json) ===")
r = fx({"amount": 100, "to_currency": "USD"})
if "error" in r:
    show("ERROR", r["error"])
else:
    show("result", f"{r['result']} {r['to']}  (from {r['from']})")
    show("rate", r["rate"])
    show("provider / as_of", f"{r['provider']} / {r['as_of']}")
    show("age_hours / cached / stale",
         f"{r['age_hours']}h / {r['cached']} / {r['stale']}")

print()
print("=== Q: 500 EUR in JPY? (currency Frankfurter lacks -> failover) ===")
r2 = fx({"amount": 500, "to_currency": "JPY", "from_currency": "EUR"})
if "error" in r2:
    show("ERROR", r2["error"])
else:
    show("result", f"{r2['result']} {r2['to']}")
    show("provider", r2["provider"])

print()
print("=== Q: 100 CAD in AED? (Frankfurter has no AED -> er_api) ===")
r3 = fx({"amount": 100, "to_currency": "AED"})
if "error" in r3:
    show("ERROR", r3["error"])
else:
    show("result", f"{r3['result']} {r3['to']}")
    show("provider", r3["provider"])

print()
print("=== Q: weather in Reykjavik (hourly scope) ===")
w = wx({"location": "Reykjavik, IS", "scope": "hourly"})
if "error" in w:
    show("ERROR", w["error"])
else:
    show("location", w["location"])
    show("timezone", w["timezone"])
    show("hourly points", w["count"])
    first = w["hourly"][0]
    show("next hour", f"{first['time']}  {first['temperature']}C  {first['conditions']}")

print()
print("=== Q: 7-day outlook for Toronto (daily scope) ===")
d = wx({"location": "Toronto, ON, Canada", "scope": "daily"})
if "error" in d:
    show("ERROR", d["error"])
else:
    show("location", d["location"])
    for day in d["daily"][:4]:
        span = f"{day['temp_min']}/{day['temp_max']}C"
        times = f"sunrise {day['sunrise'][-5:]}  sunset {day['sunset'][-5:]}"
        show(day["date"], f"{span}  {day['conditions']}  | {times}")
    show("scope ages", d["scope_age_hours"])

print()
print("=== cache files on disk ===")
for name in ("data/fx_rates.json", "data/weather_cache.json"):
    if os.path.exists(name):
        show(name, f"{os.path.getsize(name)} bytes")
    else:
        show(name, "(not written)")
