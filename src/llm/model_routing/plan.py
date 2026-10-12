"""Routing plan: schema, load, validate.  Generated, never hand-edited.

Plan Phase 3, TASK-021 (spec §9).  ``plan.json`` is produced by the
optimizer (Phase 5); this module only reads it.  Users edit
``config/routing_overrides.json`` instead — see ``overrides.py``.

Validation philosophy — **drop entries, never the plan** (spec §9): a
model whose digest changed or that is no longer installed invalidates
*the entries that involve it*; everything else keeps working.  Discarding
the whole plan for one stale model would turn a routine ``ollama pull``
into a routing outage.

``profiles_hash`` mismatch (the user edited profile bindings) logs a
"plan stale, re-run optimize" warning; the RUNTIME then treats affected
profiles as unbound (see router.py) rather than trusting a plan compiled
against different bindings.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from src.llm.model_routing.ollama_state import host_id, normalize_model

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_DEFAULT_PLAN_PATH_ROOT = Path("./data/routing")


@dataclass(frozen=True)
class AcceptEntry:
    """One eligible resident substitute for a ``(profile, step_kind)``."""

    model: str                 # normalized
    scope: str = "any"         # any | same_turn
    margin_s: float = 0.0      # measured saving vs swapping home in
    gate: str = "none"         # pass | none (never "fail" — those are dropped)


@dataclass(frozen=True)
class ProfilePlan:
    home: str                                   # normalized model id
    think: bool | None = None
    accept_resident: dict[str, tuple[AcceptEntry, ...]] = field(default_factory=dict)
    accept_resident_images: dict[str, tuple[AcceptEntry, ...]] = field(default_factory=dict)
    release: str | None = None                  # after_turn | None


@dataclass(frozen=True)
class RoutingPlan:
    """A validated plan.  All model ids are normalized."""

    host_id: str
    host_url: str = ""
    host: dict[str, Any] = field(default_factory=dict)
    ctx: dict[str, int] = field(default_factory=dict)          # model → num_ctx
    resident_set: tuple[str, ...] = ()
    verified_resident_set: tuple[str, ...] | None = None
    workhorse: str | None = None                 # optimizer/verification metadata
    cold_start: dict[str, Any] = field(default_factory=dict)  # advisory only; never a runtime override
    profiles: dict[str, ProfilePlan] = field(default_factory=dict)
    prewarm: dict[str, str] = field(default_factory=dict)      # hook → target
    stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    profiles_hash: str = ""
    digests: dict[str, str] = field(default_factory=dict)      # model → digest at compile
    # Keys changed by overrides after load (see overrides.py); consumed by
    # `show` badges and by the router's "override" reason.
    overridden_keys: frozenset = frozenset()

    def model_ctx(self, model: str) -> int | None:
        return self.ctx.get(normalize_model(model))


def default_plan_path(base_url: str) -> Path:
    """``data/routing/<host_id>/plan.json`` for *base_url*."""
    return _DEFAULT_PLAN_PATH_ROOT / host_id(base_url) / "plan.json"


def load_plan(
    path: Path | str,
    *,
    installed: dict[str, dict[str, Any]] | None = None,
) -> RoutingPlan | None:
    """Load and validate a plan file.  ``None`` = unusable (legacy path).

    *installed* is the host catalogue (``OllamaState.installed()``);
    ``None`` skips the installed/digest checks (a compile or dry context).

    Every degradation is a logged warning, never an exception — routing
    must never raise into a user request (REQ-001).
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("[routing.plan] Could not read %s (%s) — legacy routing.", path, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("[routing.plan] %s is not an object — legacy routing.", path)
        return None

    version = raw.get("schema")
    if version != SCHEMA_VERSION:
        logger.warning(
            "[routing.plan] %s has schema %r (want %d) — legacy routing.",
            path, version, SCHEMA_VERSION,
        )
        return None

    warnings: list[str] = []
    host = raw.get("host") or {}

    # Fingerprint digests keyed by NORMALIZED model id, so a plan that
    # spells "ollama/mistral" still matches the "mistral:latest" home
    # derived below.
    fingerprint_digests = {
        normalize_model(m): str(d)
        for m, d in ((raw.get("fingerprint") or {}).get("digests") or {}).items()
    }

    # -- ctx ---------------------------------------------------------------
    ctx: dict[str, int] = {}
    for model, value in (raw.get("ctx") or {}).items():
        if isinstance(value, (int, float)) and value > 0:
            ctx[normalize_model(model)] = int(value)
        else:
            warnings.append(f"ctx[{model}] is not a positive number — dropped")

    resident_set = tuple(
        normalize_model(m) for m in (raw.get("resident_set") or []) if m
    )
    for model in resident_set:
        if installed is not None and model not in installed:
            warnings.append(f"resident_set model {model} is not installed — dropped")
            resident_set = tuple(m for m in resident_set if m != model)
            ctx.pop(model, None)

    # -- profiles ----------------------------------------------------------
    profiles: dict[str, ProfilePlan] = {}
    for name, entry in (raw.get("profiles") or {}).items():
        if not isinstance(entry, dict):
            warnings.append(f"profiles[{name}] is not an object — dropped")
            continue
        home = normalize_model(str(entry.get("home") or ""))
        if not home:
            warnings.append(f"profiles[{name}] has no home — dropped")
            continue
        if installed is not None and home not in installed:
            # Per-entry drop: the profile falls back to legacy resolution,
            # the rest of the plan survives.
            warnings.append(f"profiles[{name}] home {home} is not installed — dropped")
            continue

        digest_expected = fingerprint_digests.get(home, "")
        if (installed is not None and digest_expected
                and installed[home]["digest"] != digest_expected):
            warnings.append(
                f"profiles[{name}] home {home} digest changed — dropped "
                "(re-run optimize)"
            )
            continue

        def _parse_accept_lists(raw_accept: Any, key: str) -> dict[str, tuple[AcceptEntry, ...]]:
            parsed: dict[str, tuple[AcceptEntry, ...]] = {}
            for kind, entries in (raw_accept or {}).items():
                kept: list[AcceptEntry] = []
                for item in entries or []:
                    if not isinstance(item, dict):
                        continue
                    model = normalize_model(str(item.get("model") or ""))
                    if not model:
                        continue
                    if installed is not None and model not in installed:
                        warnings.append(
                            f"{key}[{name}.{kind}] model {model} not installed — entry dropped"
                        )
                        continue
                    if str(item.get("gate") or "none") == "fail":
                        continue
                    kept.append(AcceptEntry(
                        model=model,
                        scope=str(item.get("scope") or "any"),
                        margin_s=float(item.get("margin_s") or 0.0),
                        gate=str(item.get("gate") or "none"),
                    ))
                parsed[kind] = tuple(kept)
            return parsed

        accept = _parse_accept_lists(entry.get("accept_resident"), "accept_resident")
        accept_images = _parse_accept_lists(
            entry.get("accept_resident_images"), "accept_resident_images"
        )

        profiles[name] = ProfilePlan(
            home=home,
            think=entry.get("think"),
            accept_resident=accept,
            accept_resident_images=accept_images,
            release=entry.get("release"),
        )

    # -- stats (kept as-is; the staleness watcher reads them) --------------
    stats = {
        normalize_model(model): dict(values)
        for model, values in (raw.get("stats") or {}).items()
        if isinstance(values, dict)
    }

    plan = RoutingPlan(
        host_id=str(host.get("id") or ""),
        host_url=str(host.get("url") or ""),
        host=dict(host) if isinstance(host, dict) else {},
        ctx=ctx,
        resident_set=resident_set,
        verified_resident_set=(
            tuple(normalize_model(str(m)) for m in raw.get("verified_resident_set", []))
            if isinstance(raw.get("verified_resident_set"), list) else None
        ),
        workhorse=normalize_model(str(raw.get("workhorse"))) if raw.get("workhorse") else None,
        cold_start=(dict(raw.get("cold_start"))
                    if isinstance(raw.get("cold_start"), dict) else {}),
        profiles=profiles,
        prewarm={str(k): str(v) for k, v in (raw.get("prewarm") or {}).items()},
        stats=stats,
        warnings=tuple(warnings),
        profiles_hash=str((raw.get("fingerprint") or {}).get("profiles_hash") or ""),
        digests={
            normalize_model(m): str(d)
            for m, d in ((raw.get("fingerprint") or {}).get("digests") or {}).items()
        },
    )

    for warning in plan.warnings:
        logger.warning("[routing.plan] %s: %s", path.name, warning)
    if not profiles and not ctx and not resident_set:
        logger.warning(
            "[routing.plan] %s validated to an empty plan — legacy routing.", path
        )
        return None
    logger.info(
        "[routing.plan] Loaded plan for host %s: %d profile(s), %d ctx entr(ies), "
        "resident=%s",
        plan.host_id or "?", len(profiles), len(ctx), list(resident_set),
    )
    return plan


def binding_hash(bindings: dict[str, tuple[str, str]]) -> str:
    """Stable hash of profile→(provider, model) bindings.

    Compared against the plan's ``fingerprint.profiles_hash`` so a plan
    compiled against different bindings is flagged stale (spec §9).
    """
    import hashlib

    payload = json.dumps(sorted(bindings.items()), separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
