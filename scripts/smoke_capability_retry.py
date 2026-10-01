r"""Verify the startup capability-probe behaviour end to end.

Two things matter at startup:

1. **The metadata read is bounded.**  A dead provider must not stall the
   boot — the retry loop is capped by a wall-clock budget.
2. **The expensive probe is skipped when nothing changed.**  Once
   ``data/model_profiles.json`` has been written, a warm boot costs one
   ``/api/tags`` call and no inference probes at all.

Run manually with:
    .venv\Scripts\python.exe scripts\smoke_capability_retry.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

sys.path.insert(0, os.getcwd())
logging.basicConfig(level=logging.CRITICAL)

from src.config import AppConfig
from src.llm import capability_resolver as cr
from src.llm.capability_resolver import CapabilityResolver
from src.llm.model_profiles import ModelProfileStore

PROFILE_PATH = "data/model_profiles.json"

print("retry budget : %d max attempts, %.1fs wall clock, backoff %s, "
      "per-attempt %.1fs"
      % (cr._SHOW_MAX_ATTEMPTS, cr._SHOW_TOTAL_BUDGET,
         cr._SHOW_BACKOFF_SECONDS, cr._SHOW_CONNECT_TIMEOUT))
print("probe gate   : digest change OR probe older than %d days"
      % cr._PROBE_MAX_AGE_DAYS)

# ---------------------------------------------------------------------------
print()
print("--- 1. unreachable port: bounded by the wall-clock budget ---")
start = time.time()
result = cr._query_ollama_tags("http://localhost:59999")
elapsed = time.time() - start
print("  result   : %r" % (result,))
print("  elapsed  : %.2fs  (budget %.1fs)" % (elapsed, cr._SHOW_TOTAL_BUDGET))
assert result is None, "expected None"
assert elapsed > 1.0, "expected retries, got %.2fs" % elapsed
# The deadline is the guarantee: a slow platform-level connect must not
# blow the budget, so allow generous slack but require a real bound.
assert elapsed < cr._SHOW_TOTAL_BUDGET + 6.0, \
    "exceeded the budget by too much: %.2fs" % elapsed
print("  OK: retried within the budget, returned None without raising")

# ---------------------------------------------------------------------------
print()
print("--- 2. live catalogue: one call, not one per model ---")
start = time.time()
catalogue = cr._query_ollama_tags("http://localhost:11434") or {}
elapsed = time.time() - start
routes = {r.model for r in AppConfig.from_file().model_routes.values()
          if r.provider == "ollama"}
print("  models listed : %d in %.2fs" % (len(catalogue), elapsed))
print("  ollama routes : %d" % len(routes))
assert routes, "expected at least one ollama route"
missing = sorted(m for m in routes if m not in catalogue)
assert not missing, "routes absent from /api/tags: %s" % missing
digested = [m for m in routes if catalogue[m].get("digest")]
print("  digests seen  : %d/%d" % (len(digested), len(routes)))
print("  OK: every route resolved from a single call")

# ---------------------------------------------------------------------------
print()
print("--- 3. warm boot: routing probe must be skipped ---")


def _boot() -> float:
    cfg = AppConfig.from_file()
    resolver = CapabilityResolver(
        cfg.providers, profile_store=ModelProfileStore(PROFILE_PATH))
    resolver._profiles.load()
    started = time.time()
    resolver.resolve_all(cfg.model_routes)
    return time.time() - started


first = _boot()
print("  boot 1: %.2fs  (populates the cache)" % first)
second = _boot()
print("  boot 2: %.2fs  (should be warm)" % second)

try:
    with open(PROFILE_PATH, encoding="utf-8") as fh:
        stored = json.load(fh)["models"]
except OSError:
    stored = {}

undated = [k for k, v in stored.items() if not v.get("probed_at")]
undigested = [k for k, v in stored.items()
              if not v.get("digest") and k.startswith("ollama/")]
print()
print("  profiles           : %d" % len(stored))
print("  missing probed_at  : %d" % len(undated))
print("  ollama w/o digest  : %d" % len(undigested))
for key in sorted(stored):
    print("    %-26s probed_at=%s digest=%s"
          % (key, stored[key].get("probed_at"),
             (stored[key].get("digest") or "(none)")[:12]))

assert undated == [], "undated profiles will be re-probed: %s" % undated
assert undigested == [], "undigested models cannot detect a change: %s" % undigested
print()
print("  OK: every route is stamped and digested, so no probe is needed")
print("  Force a full re-probe with: del %s" % PROFILE_PATH)

print()
print("ALL PASS")