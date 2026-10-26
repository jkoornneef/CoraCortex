"""User overrides: the ONLY place routing is edited by hand.

Plan Phase 3, TASK-022 (spec §10).  ``config/routing_overrides.json`` is
read as constraints by the optimizer and applied on top of the plan at
runtime, so an edit takes effect on the next start (or on mtime change)
without re-running the optimizer.

Merge semantics (spec §10):
  * a **present** key replaces the plan's value for that key;
  * ``null`` **removes** it (e.g. ``"release": null`` clears after_turn);
  * **absent** keys fall through to the plan.

Every entry is validated: an unknown profile, a model the host does not
have, or a ``host`` id that does not match → warning + that entry is
ignored.  Never a crash — a bad override degrades to the plan (REQ-001).
Code never writes this file (SEC-001).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.llm.model_routing.ollama_state import normalize_model
from src.llm.model_routing.plan import AcceptEntry, ProfilePlan, RoutingPlan

logger = logging.getLogger(__name__)

_DEFAULT_OVERRIDE_PATH = Path("./config/routing_overrides.json")

_LEND_LIKE_SCOPES = frozenset({"any", "same_turn_decision", "never"})


@dataclass(frozen=True)
class EffectivePlan:
    """A plan after overrides, plus which keys were overridden.

    ``overridden_keys`` feeds the ``show`` badges ("planned" vs
    "overridden") and the router's ``override`` reason.
    """

    plan: RoutingPlan
    overridden_keys: frozenset = frozenset()


def _warn(entry: str, message: str) -> None:
    logger.warning("[routing.overrides] %s: %s — entry ignored", entry, message)


def apply_overrides(
    plan: RoutingPlan,
    raw: dict[str, Any] | None,
    *,
    installed: dict[str, dict[str, Any]] | None = None,
) -> EffectivePlan:
    """Merge *raw* override content onto *plan*.  Pure function.

    *installed* (``OllamaState.installed()``) validates model names;
    ``None`` skips that check.
    """
    if not raw or not isinstance(raw, dict):
        return EffectivePlan(plan=plan)
    if not isinstance(raw, dict):
        return EffectivePlan(plan=plan)

    overridden: set[str] = set()

    # -- host gate ---------------------------------------------------------
    override_host = raw.get("host")
    if override_host is not None and plan.host_id and str(override_host) != plan.host_id:
        _warn("host", f"overrides target host {override_host!r}, plan is for {plan.host_id!r}")
        return EffectivePlan(plan=plan)

    def _model_known(model: str) -> bool:
        return installed is None or model in installed

    # -- vram budget is optimizer-only -------------------------------------
    # (Recorded for the optimizer as a compile constraint; the runtime
    # never reads it, so it is not merged here.)

    # -- ctx ----------------------------------------------------------------
    ctx = dict(plan.ctx)
    for model, value in (raw.get("ctx") or {}).items():
        canonical = normalize_model(model)
        key = f"ctx.{canonical}"
        if value is None:
            ctx.pop(canonical, None)
            overridden.add(key)
            continue
        if not isinstance(value, (int, float)) or value <= 0:
            _warn(f"ctx[{model}]", "not a positive number")
            continue
        if not _model_known(canonical):
            _warn(f"ctx[{model}]", "model not installed")
            continue
        ctx[canonical] = int(value)
        overridden.add(key)

    # -- resident set --------------------------------------------------------
    resident: tuple[str, ...] | None = None
    if "resident_set" in raw:
        value = raw["resident_set"]
        if value is None:
            resident = ()
            overridden.add("resident_set")
        elif isinstance(value, (list, tuple)):
            kept = []
            for model in value:
                canonical = normalize_model(str(model))
                if not canonical:
                    continue
                if not _model_known(canonical):
                    _warn(f"resident_set[{model}]", "model not installed")
                    continue
                kept.append(canonical)
            resident = tuple(kept)
            overridden.add("resident_set")
        else:
            _warn("resident_set", "not a list")

    # -- per-profile ----------------------------------------------------------
    profiles = dict(plan.profiles)
    for name, entry in (raw.get("profiles") or {}).items():
        if name not in plan.profiles and name not in _KNOWN_PROFILE_NAMES:
            _warn(f"profiles.{name}", "unknown profile")
            continue
        if not isinstance(entry, dict):
            _warn(f"profiles.{name}", "not an object")
            continue
        current = profiles.get(name) or ProfilePlan(home="")

        home = current.home
        if "home" in entry:
            value = entry["home"]
            if value is None:
                _warn(f"profiles.{name}.home", "cannot be removed — ignored")
            else:
                canonical = normalize_model(str(value))
                if not _model_known(canonical):
                    _warn(f"profiles.{name}.home", f"model {canonical} not installed")
                else:
                    home = canonical
                    overridden.add(f"profiles.{name}.home")

        think = current.think
        if "think" in entry:
            value = entry["think"]
            if value is None or isinstance(value, bool):
                think = value
                overridden.add(f"profiles.{name}.think")
            else:
                _warn(f"profiles.{name}.think", "not a boolean")

        release = current.release
        if "release" in entry:
            value = entry["release"]
            if value is None or (isinstance(value, str) and value in ("after_turn",)):
                release = value
                overridden.add(f"profiles.{name}.release")
            else:
                _warn(f"profiles.{name}.release", "unknown value")

        accept = dict(current.accept_resident)
        if "accept_resident" in entry:
            value = entry["accept_resident"]
            if value is None:
                accept = {}
                overridden.add(f"profiles.{name}.accept_resident")
            elif isinstance(value, dict):
                rebuilt: dict[str, tuple[AcceptEntry, ...]] = {}
                for kind, items in value.items():
                    if items is None:
                        rebuilt[str(kind)] = ()
                        overridden.add(f"profiles.{name}.accept_resident.{kind}")
                        continue
                    if not isinstance(items, (list, tuple)):
                        _warn(f"profiles.{name}.accept_resident.{kind}", "not a list")
                        continue
                    kept_entries = []
                    for item in items:
                        if not isinstance(item, dict):
                            _warn(f"profiles.{name}.accept_resident.{kind}", "entry not an object")
                            continue
                        model = normalize_model(str(item.get("model") or ""))
                        if not model or not _model_known(model):
                            _warn(f"profiles.{name}.accept_resident.{kind}", f"model {item.get('model')!r} not installed")
                            continue
                        kept_entries.append(AcceptEntry(
                            model=model,
                            scope=str(item.get("scope") or "any"),
                            margin_s=float(item.get("margin_s") or 0.0),
                            gate=str(item.get("gate") or "none"),
                        ))
                    rebuilt[str(kind)] = tuple(kept_entries)
                    overridden.add(f"profiles.{name}.accept_resident.{kind}")
                accept = rebuilt
            else:
                _warn(f"profiles.{name}.accept_resident", "not an object")

        profiles[name] = ProfilePlan(
            home=home, think=think, accept_resident=accept,
            accept_resident_images=current.accept_resident_images,
            release=release,
        )

    merged = replace(
        plan,
        ctx=ctx,
        resident_set=resident if resident is not None else plan.resident_set,
        profiles=profiles,
        overridden_keys=frozenset(overridden),
    )
    if overridden:
        logger.info(
            "[routing.overrides] Applied %d overridden key(s): %s",
            len(overridden), ", ".join(sorted(overridden)),
        )
    return EffectivePlan(plan=merged, overridden_keys=frozenset(overridden))


#: Profile names the runtime knows about — an override may target a plan
#: profile the optimizer has not populated (e.g. a hand-written home), so
#: "unknown" means genuinely not in the app's vocabulary.
_KNOWN_PROFILE_NAMES = frozenset({
    "analysis", "sensitive", "synthesis", "reasoning", "reasoning_strong",
    "vision", "vision_ingest", "speech", "video",
})


class OverrideFile:
    """``config/routing_overrides.json`` with mtime-based re-read.

    ``current()`` is called on the hot path (every resolve), so it must be
    cheap: the file is only re-read when its mtime changes.
    """

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else _DEFAULT_OVERRIDE_PATH
        self._mtime: float | None = None
        self._raw: dict[str, Any] | None = None

    def current(self) -> dict[str, Any] | None:
        try:
            mtime = self.path.stat().st_mtime if self.path.exists() else None
        except OSError:
            mtime = None
        if mtime == self._mtime:
            return self._raw
        self._mtime = mtime
        if mtime is None:
            self._raw = None
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._raw = raw if isinstance(raw, dict) else None
            if not isinstance(raw, dict):
                logger.warning(
                    "[routing.overrides] %s is not an object — ignored", self.path
                )
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "[routing.overrides] Could not read %s (%s) — ignoring",
                self.path, exc,
            )
            self._raw = None
        return self._raw
