"""Measurements → plan: accept-lists, cost test, plan compiler.

Plan Phase 5, TASK-043 (spec §8 stages 4–6, §9, §10).  Pure functions:
no host access, no I/O except the two JSON helpers at the bottom.  The
optimizer CLI drives these; tests drive them with canned benches.

The tier ladder is PROFILE knowledge, not model knowledge (spec §3): the
rank comes from the profile name, and a model's effective tier is the
highest rank among the profiles it is home for.  Nothing here knows a
model name, a GPU or a vendor (REQ-008).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.llm.model_routing.ollama_state import normalize_model

logger = logging.getLogger(__name__)

#: The text ladder (spec §3).  Rank IS the tier.
TEXT_RANK: dict[str, int] = {
    "analysis": 1,
    "sensitive": 2,
    "synthesis": 2,
    "reasoning": 3,
    "reasoning_strong": 4,
}
#: Vision branches: separate firewalled worlds (spec §6).
VISION_BRANCHES: dict[str, str] = {"vision": "vision", "vision_ingest": "vision_ingest"}

#: Typical prefill tokens per profile for the cost test (spec §8).
DEFAULT_PREFILL_TOKENS: dict[str, int] = {
    "analysis": 1500,
    "sensitive": 2000,
    "synthesis": 3000,
    "reasoning": 3000,
    "reasoning_strong": 3000,
}
#: Cost-test margins (spec §8).
MIN_MARGIN_SECONDS = 2.0
MIN_MARGIN_FRACTION = 0.10


@dataclass(frozen=True)
class ProfileBinding:
    """What the compile stage needs to know about one locally-bound profile."""

    name: str
    model: str                       # normalized
    think: bool | None = None
    expected_out: Mapping[str, int] = field(default_factory=dict)
    lend: str = "any"
    release: str | None = None
    uses_tools: bool = False
    needs_vision: bool = False
    max_seconds_per_item: float | None = None

    @property
    def branch(self) -> str:
        return VISION_BRANCHES.get(self.name, "text")

    @property
    def rank(self) -> int:
        return TEXT_RANK.get(self.name, 0)


# ---------------------------------------------------------------------------
# Cost test (spec §8)
# ---------------------------------------------------------------------------

def _cost_seconds(bench: Any, prefill_tokens: int, out_tokens: int) -> float | None:
    """Prefill+decode seconds; None when speed was never measured."""
    if bench is None or bench.prefill_tps <= 0 or bench.decode_tps <= 0:
        return None
    return prefill_tokens / bench.prefill_tps + out_tokens / bench.decode_tps


def cost_margin(
    candidate: Any,
    home: Any,
    *,
    prefill_tokens: int,
    out_tokens: int,
) -> tuple[bool, float] | None:
    """``(accept?, margin_s)`` for a resident candidate vs a cold home.

    ``None`` = cannot be computed (unmeasured speeds) — the caller
    treats that as "not accepted": improvement must be PROVEN, never
    assumed (spec §8).
    """
    resident_s = _cost_seconds(candidate, prefill_tokens, out_tokens)
    home_s = _cost_seconds(home, prefill_tokens, out_tokens)
    if resident_s is None or home_s is None:
        return None
    swap_s = home_s + (home.load_s if home.load_s > 0 else 0.0)
    margin = swap_s - resident_s
    return margin >= max(MIN_MARGIN_SECONDS, MIN_MARGIN_FRACTION * swap_s), margin


# ---------------------------------------------------------------------------
# Eligibility + accept-list construction (spec §8.4)
# ---------------------------------------------------------------------------

def _lend_allows(binding: ProfileBinding, kind: str) -> str | None:
    """Scope the lend permits for *kind*, or None when it doesn't."""
    if binding.lend == "never":
        return None
    if binding.lend == "any":
        return "any"
    if binding.lend == "same_turn_decision" and kind == "decision":
        return "same_turn"
    return None


def _candidate_tier(model: str, homes: Mapping[str, str]) -> int:
    """Highest ladder rank among the profiles *model* is home for."""
    return max(
        (TEXT_RANK[name] for name, home in homes.items() if home == model),
        default=0,
    )


def build_accept_lists(
    *,
    bindings: Mapping[str, ProfileBinding],
    homes: Mapping[str, str],              # profile → model (LOCAL profiles only)
    resident_ctx: Mapping[str, int],
    benches: Mapping[str, Any],             # model → ModelBench
    floors: Mapping[str, int],              # model → floor tokens
    gates: Mapping[tuple[str, str], Any],   # (profile, candidate) → GateResult
    caps: Mapping[str, Mapping[str, bool]], # model → reported capabilities
    prefill_tokens: Mapping[str, int] | None = None,
    steps: tuple[str, ...] = ("decision", "final"),
    alone_fits: Mapping[str, int] | None = None,
    images: bool = False,
    with_rejections: bool = False,
) -> Any:
    """Accept-lists for every local profile, sorted best (margin) first.

    §17.4: a model becomes hot simply by being home to the previous
    step, so candidates range over EVERY locally bound model that can be
    hot (``alone_fits`` — it fits alone within the budget at the given
    ctx), not only the resident set.  With ``with_rejections=True`` the
    return is ``(lists, rejections)`` where each rejection names the
    profile, candidate and the first rule that excluded it.
    """
    prefill_tokens = dict(DEFAULT_PREFILL_TOKENS) | dict(prefill_tokens or {})
    alone_fits = dict(alone_fits or {})
    lists: dict[str, dict[str, list[dict]]] = {}
    rejections: list[str] = []
    seen_reject: set[tuple[str, str, str]] = set()

    def _reject(name: str, candidate_model: str, reason: str) -> None:
        key = (name, kind, candidate_model)
        if key not in seen_reject:
            seen_reject.add(key)
            rejections.append(f"{name} [{kind}] ← {candidate_model}: {reason}")

    all_local_models = tuple(dict.fromkeys(homes.values()))
    for name, binding in bindings.items():
        home_model = homes.get(name, binding.model)
        per_kind: dict[str, list[dict]] = {kind: [] for kind in steps}

        for kind in steps:
            out_tokens = int(binding.expected_out.get(kind) or 0)
            if kind == "final" and not out_tokens:
                continue
            prefill = prefill_tokens.get(name, 3000)

            for candidate_model in all_local_models:
                if candidate_model == home_model:
                    continue
                # 1. Branch firewall: text with text, vision with its OWN
                #    branch — never across, never between vision branches.
                candidate_profiles = [n for n, h in homes.items() if h == candidate_model]
                if not candidate_profiles:
                    _reject(name, candidate_model, "no profile homes this model")
                    continue
                candidate_branches = {bindings[n].branch for n in candidate_profiles}
                own_branch = binding.branch
                if own_branch == "text":
                    if candidate_branches != {"text"}:
                        _reject(name, candidate_model, "branch firewall (vision branches never cross)")
                        continue
                else:
                    if own_branch not in candidate_branches or len(candidate_branches) > 1:
                        _reject(name, candidate_model, "branch firewall (vision branches never cross)")
                        continue
                # 2. Capabilities.
                candidate_caps = caps.get(candidate_model) or {}
                if binding.uses_tools and not candidate_caps.get("tools"):
                    _reject(name, candidate_model, "capability: no tools")
                    continue
                vision_required = binding.needs_vision and (name != "analysis" or images)
                vision_required = vision_required or (name == "analysis" and images)
                if vision_required and not candidate_caps.get("vision"):
                    _reject(name, candidate_model, "capability: no vision")
                    continue
                if binding.think is False and not candidate_caps.get("thinking"):
                    _reject(name, candidate_model, "capability: think toggle unverified")
                    continue
                # 3. Tier + lend, from EVERY profile the candidate serves.
                tier_ok = True
                scope = "any"
                for profile_name in candidate_profiles:
                    lender = bindings.get(profile_name)
                    if lender is None:
                        tier_ok = False
                        break
                    if own_branch == "text" and _candidate_tier(candidate_model, homes) < binding.rank:
                        tier_ok = False
                        break
                    allowed = _lend_allows(lender, kind)
                    if allowed is None:
                        tier_ok = False
                        break
                    if allowed == "same_turn":
                        scope = "same_turn"
                if not tier_ok:
                    _reject(name, candidate_model, "tier or lend policy")
                    continue
                # 4. Fit: a PLANNED ctx — resident ctx when resident,
                #    else the ctx at which it fits alone (17.4).
                planned_ctx = resident_ctx.get(candidate_model)
                if planned_ctx is None:
                    planned_ctx = alone_fits.get(candidate_model)
                    if planned_ctx is None:
                        _reject(name, candidate_model, "does not fit alone in budget")
                        continue
                floor = floors.get(home_model, 0)
                if planned_ctx < floor:
                    _reject(name, candidate_model,
                            f"planned ctx {planned_ctx} below profile floor {floor}")
                    continue
                # 5. Cost test.
                candidate_bench = benches.get(candidate_model)
                home_bench = benches.get(home_model)
                verdict = cost_margin(
                    candidate_bench, home_bench,
                    prefill_tokens=prefill, out_tokens=out_tokens,
                )
                if verdict is None:
                    _reject(name, candidate_model, "cost: speeds unmeasured (prove-nothing)")
                    break
                if not verdict[0]:
                    _reject(name, candidate_model,
                            f"cost margin {verdict[1]:.1f}s below threshold")
                    continue
                margin = round(verdict[1], 2)
                # 6. Quality gate.
                gate = gates.get((name, candidate_model))
                gate_verdict = getattr(gate, "verdict", "none")
                if gate_verdict == "fail":
                    _reject(name, candidate_model, "gate: fail")
                    continue
                if gate_verdict == "none" and kind != "decision":
                    # Ungated candidates serve DECISION steps only (spec §8.5).
                    continue
                per_kind[kind].append({
                    "model": candidate_model,
                    "scope": scope,
                    "margin_s": margin,
                    "gate": gate_verdict,
                })

        for kind in steps:
            per_kind[kind].sort(key=lambda entry: entry["margin_s"], reverse=True)
        lists[name] = per_kind
    if with_rejections:
        return lists, rejections
    return lists


# ---------------------------------------------------------------------------
# Plan compilation (spec §9)
# ---------------------------------------------------------------------------

def derive_prewarm(
    homes: Mapping[str, str],
    *,
    accept_lists: Mapping[str, Mapping[str, list[dict]]] | None = None,
    resident_models: Iterable[str] = (),
) -> dict[str, str]:
    """Prewarm hooks from the ladder order (spec §9 example).

    ``after:<profile>`` loads the NEXT ladder profile's home;
    ``after:turn`` loads the first (cheapest starting point);
    ``after:reasoning_strong`` loads the one below it.  Only locally
    bound, text-ladder profiles participate.
    """
    ladder = sorted(
        (name for name in homes if name in TEXT_RANK),
        key=lambda name: TEXT_RANK[name],
    )
    hooks: dict[str, str] = {}
    if not ladder:
        return hooks

    resident = {normalize_model(model) for model in resident_models}

    def _schedule(hook: str, target: str) -> None:
        kind = "final" if target == "synthesis" else "decision"
        next_accepts = (accept_lists or {}).get(target, {}).get(kind, [])
        accepted = {
            normalize_model(str(item.get("model") or ""))
            for item in next_accepts
        }
        if not resident.intersection(accepted):
            hooks[hook] = homes[target]

    _schedule("after:turn", ladder[0])
    for current, following in zip(ladder, ladder[1:]):
        _schedule(f"after:{current}", following)
    if len(ladder) >= 2:
        _schedule(f"after:{ladder[-1]}", ladder[-2])
    return hooks


def compile_plan(
    *,
    host: Mapping[str, Any],
    bindings: Mapping[str, ProfileBinding],
    homes: Mapping[str, str],
    resident_ctx: Mapping[str, int],
    benches: Mapping[str, Any],
    floors: Mapping[str, int],
    accept_lists: Mapping[str, Mapping[str, list[dict]]],
    digests: Mapping[str, str],
    profiles_hash: str,
    warnings: list[str] | None = None,
    image_accept_lists: Mapping[str, Mapping[str, list[dict]]] | None = None,
    workhorse: str | None = None,
    cold_start: Mapping[str, Any] | None = None,
    verified_resident_set: Iterable[str] | None = None,
    footprints: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the spec §9 plan dict (not yet written to disk).

    Every model id is NORMALIZED (canonical ``name:tag``) — the runtime
    loader normalizes on read, so compiling canonically keeps the file
    and the in-memory plan byte-comparable.
    """
    warnings = list(warnings or [])
    canonical_homes = {n: normalize_model(m) for n, m in homes.items()}
    profiles: dict[str, Any] = {}
    for name, binding in bindings.items():
        entry: dict[str, Any] = {"home": canonical_homes.get(name, normalize_model(binding.model))}
        if binding.think is not None:
            entry["think"] = binding.think
        if binding.release:
            entry["release"] = binding.release
        entry["accept_resident"] = {
            kind: [dict(item, model=normalize_model(item["model"])) for item in items]
            for kind, items in (accept_lists.get(name) or {}).items()
        }
        if image_accept_lists is not None:
            entry["accept_resident_images"] = {
                kind: [dict(item, model=normalize_model(item["model"])) for item in items]
                for kind, items in (image_accept_lists.get(name) or {}).items()
            }
        profiles[name] = entry

    stats: dict[str, dict[str, Any]] = {}
    for model, bench in benches.items():
        canonical = normalize_model(model)
        footprint_points = (footprints or {}).get(model) or (footprints or {}).get(canonical)
        size_by_ctx = {
            str(point.ctx): int(point.size_vram_mb or point.size_mb or 0)
            for point in footprint_points or ()
            if point is not None and (point.size_vram_mb or point.size_mb)
        }
        stats[canonical] = {
            "ctx": bench.ctx,
            "load_s": bench.load_s,
            "prefill_tps": bench.prefill_tps,
            "decode_tps": bench.decode_tps,
            "size_mb": bench.size_mb,
            "size_vram_mb": bench.size_vram_mb,
            "size_by_ctx": size_by_ctx,
            "sec_per_image": getattr(bench, "sec_per_image", None),
        }

    resident = tuple(normalize_model(m) for m in resident_ctx)
    verified_resident = (
        [normalize_model(m) for m in verified_resident_set]
        if verified_resident_set is not None else None
    )
    # vision_ingest budget warning (spec §8: warn, never rebind).
    for name, binding in bindings.items():
        if binding.max_seconds_per_item is None:
            continue
        bench = benches.get(binding.model)
        per_image = getattr(bench, "sec_per_image", None)
        if per_image is not None and per_image > binding.max_seconds_per_item:
            warnings.append(
                f"{name} model {binding.model} takes {per_image:.1f}s/image, "
                f"over the {binding.max_seconds_per_item:.0f}s budget — not rebound; "
                "consider a smaller model for this profile"
            )

    prewarm_residents = set(resident) | ({normalize_model(workhorse)} if workhorse else set())
    return {
        "_generated": "Generated by the optimizer. Do not edit. "
                      "Use config/routing_overrides.json.",
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": dict(host),
        "fingerprint": {
            "profiles_hash": profiles_hash,
            "digests": {normalize_model(m): str(d) for m, d in digests.items()},
        },
        "ctx": {normalize_model(m): int(c) for m, c in resident_ctx.items()},
        "resident_set": list(resident),
          **({"verified_resident_set": verified_resident}
              if verified_resident is not None else {}),
        "workhorse": normalize_model(workhorse) if workhorse else None,
        "cold_start": dict(cold_start or {}),
        "profiles": profiles,
        "prewarm": {
            k: normalize_model(v)
            for k, v in derive_prewarm(
                canonical_homes,
                accept_lists=accept_lists,
                resident_models=prewarm_residents,
            ).items()
        },
        "stats": stats,
        "warnings": warnings,
    }


def apply_compile_overrides(
    plan: Mapping[str, Any],
    raw: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Treat override keys as HARD compile constraints (spec §10).

    ``ctx``, ``resident_set`` and per-profile ``home`` win over what the
    fit search decided — the user's explicit word, applied before the
    plan is written so the generated plan already reflects it.  Applied
    at the plan-dict level (post-validation by the caller).
    """
    if not raw:
        return dict(plan)
    merged = json.loads(json.dumps(plan))  # deep copy of plain data

    ctx = dict(merged.get("ctx") or {})
    for model, value in (raw.get("ctx") or {}).items():
        canonical = normalize_model(str(model))
        if value is None:
            ctx.pop(canonical, None)
        else:
            ctx[canonical] = int(value)
    merged["ctx"] = ctx

    if "resident_set" in raw and isinstance(raw["resident_set"], (list, tuple)):
        merged["resident_set"] = [
            normalize_model(str(m)) for m in raw["resident_set"] if m
        ]

    profiles = dict(merged.get("profiles") or {})
    for name, entry in (raw.get("profiles") or {}).items():
        if not isinstance(entry, dict) or name not in profiles:
            continue
        if "home" in entry and entry["home"]:
            profiles[name] = dict(profiles[name], home=normalize_model(str(entry["home"])))
    merged["profiles"] = profiles
    merged["warnings"] = list(merged.get("warnings") or []) + [
        "compiled with override constraints applied (spec §10)"
    ]
    return merged


# ---------------------------------------------------------------------------
# Measurements persistence (spec §8 stage 6: recompile without re-benching)
# ---------------------------------------------------------------------------

def measurements_dict(
    *,
    host: Mapping[str, Any],
    budget: Any,
    floors: Mapping[str, Any],
    benches: Mapping[str, Any],
    gates: Mapping[Any, Any],
    bindings: Mapping[str, Any],
    fit: Any,
) -> dict[str, Any]:
    from dataclasses import asdict, is_dataclass

    def _plain(value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        return value

    return {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": dict(host),
        "budget": _plain(budget),
        "floors": {m: _plain(f) for m, f in floors.items()},
        "benches": {m: _plain(b) for m, b in benches.items()},
        "gates": {f"{p}|{c}": _plain(g) for (p, c), g in gates.items()},
        "bindings": {n: _plain(b) for n, b in bindings.items()},
        "fit": _plain(fit),
    }


def write_measurements(path: Path | str, data: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_measurements(path: Path | str) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("[compile] Could not read %s (%s)", path, exc)
        return None
    return data if isinstance(data, dict) and data.get("schema") == 1 else None
