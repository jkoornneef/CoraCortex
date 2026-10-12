"""Runtime model resolution: plan-aware, deterministic, never raises.

Plan Phase 3, TASK-023/024 (spec §11).  :class:`OptimalModelRouter`
answers ONE question — *which model (and options) should serve this
request?* — from the loaded plan + overrides + live host state.  It is
small on purpose: lookups, not calculation.  The offline optimizer that
COMPILES the plan lives in ``profiler/``; this module never benchmarks.

With no plan on disk it says ``legacy_no_plan`` and hands back the
configured binding untouched — behavior identical to today (REQ-001).
Every failure (host unreachable, bad plan, missing override file)
degrades the same way, with a logged warning.  Routing never raises into
a user request.

Decision order (spec §11):
  1. profile bound to a non-Ollama provider      → ``cloud``
  2. no plan / plan unusable                     → configured binding, ``legacy_no_plan``
  3. ``force``                                   → home (``'home'``) or that model id
  4. ``snapshot()`` fails                        → home
  5. home resident                               → home
  6. walk ``accept_resident[step_kind]``         → first resident, scope-satisfied
  7. otherwise                                   → home (+ prewarm hook, Phase 6)
  8. options ALWAYS come from the plan, so a model is never reloaded by
     option drift (REQ-004).
"""

from __future__ import annotations

import logging
import os
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from src.llm.modality import ModelRoute
from src.llm.model_routing.ollama_state import OllamaState, normalize_model
from src.llm.model_routing.overrides import EffectivePlan, OverrideFile, apply_overrides
from src.llm.model_routing.plan import RoutingPlan, load_plan

logger = logging.getLogger(__name__)

#: Default step kind per profile (spec §11): short structured outputs are
#: ``decision`` steps, prose answers are ``final``.  Callers (llm_call's
#: two-phase loop) may pass an explicit ``step_kind``.
DEFAULT_STEP_KIND: dict[str, str] = {
    "analysis": "decision",
    "synthesis": "final",
    "reasoning": "decision",
    "reasoning_strong": "decision",
    "vision": "final",
    "vision_ingest": "final",
    "speech": "final",
    "video": "final",
}

#: Resident models get a long keep-alive; excursion models a short safety
#: net (spec §12).  Env-overridable, read at call time.
_RESIDENT_KEEP_ALIVE_DEFAULT = "30m"
_EXCURSION_KEEP_ALIVE_DEFAULT = "60s"


def _resident_keep_alive() -> str:
    return os.getenv("CORA_RESIDENT_KEEP_ALIVE", _RESIDENT_KEEP_ALIVE_DEFAULT)


def _excursion_keep_alive() -> str:
    return os.getenv("CORA_EXCURSION_KEEP_ALIVE", _EXCURSION_KEEP_ALIVE_DEFAULT)


@dataclass(frozen=True)
class Resolution:
    """One routing answer.  ``options`` keys: num_ctx, think, keep_alive."""

    provider: str
    model: str
    options: Mapping[str, Any] = field(default_factory=dict)
    #: cloud | home | resident_accept | forced | override | legacy_no_plan
    reason: str = "legacy_no_plan"


# ---------------------------------------------------------------------------
# TurnContext — same-turn scope and the release hook
# ---------------------------------------------------------------------------

@dataclass
class TurnContext:
    """Per-turn routing memory, created when a user message arrives.

    Exists for the ``same_turn`` accept-list scope (a hot heavy model may
    serve a *decision* step only within the turn that loaded it) and — in
    Phase 6 — for the release hook.  A contextvar keeps the web server's
    thread-per-request model safe without passing state through every
    call signature.
    """

    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    #: Normalized model ids touched this turn.
    loaded: set[str] = field(default_factory=set)
    #: True while an excursion model (release: after_turn) is in play.
    excursion: bool = False
    #: Router-owned cleanup actions run when the user turn closes.
    _end_callbacks: dict[int, Callable[["TurnContext"], None]] = field(
        default_factory=dict, repr=False
    )


_current_turn: ContextVar[TurnContext | None] = ContextVar(
    "cora_routing_turn", default=None
)


def current_turn() -> TurnContext | None:
    return _current_turn.get()


def begin_turn(turn_id: str | None = None) -> TurnContext:
    """Start (or restart) the routing turn for this thread/context."""
    context = TurnContext(turn_id=turn_id) if turn_id else TurnContext()
    _current_turn.set(context)
    return context


def end_turn(token: Token | None = None) -> None:
    """Clear the turn.  Passing the token from ``begin_turn``'s caller is
    optional; the contextvar is per-context so a simple reset suffices."""
    context = _current_turn.get()
    if context is not None:
        for callback in tuple(context._end_callbacks.values()):
            try:
                callback(context)
            except Exception:  # noqa: BLE001 — cleanup must never fail a turn
                logger.debug("[routing] Turn-end callback failed", exc_info=True)
    _current_turn.set(None)


# ---------------------------------------------------------------------------
# OptimalModelRouter
# ---------------------------------------------------------------------------

class OptimalModelRouter:
    """Apply a routing plan at call time (spec §11).

    Constructed with the profile BINDINGS (name → ModelRoute) and a
    state provider; wired under the existing
    ``src.llm.model_router.ModelRouter`` facade, which stays the public
    API (plan D-001).
    """

    def __init__(
        self,
        bindings: Mapping[str, ModelRoute],
        *,
        state: OllamaState | None = None,
        plan_path: Any = None,
        overrides: OverrideFile | None = None,
        on_prewarm: Callable[[str], None] | None = None,
        on_turn_end: Callable[[TurnContext], None] | None = None,
    ):
        self._bindings = dict(bindings)
        self._state = state
        # Lazy import target kept simple: plan_path None means "derive from
        # the state's base_url on first load".
        self._plan_path = plan_path
        self._overrides = overrides or OverrideFile()
        self._on_prewarm = on_prewarm
        self._on_turn_end = on_turn_end
        self._plan: RoutingPlan | None = None
        self._effective: EffectivePlan | None = None
        self._loaded = False
        # Observed stats for the staleness watcher (spec §11 tail): model →
        # {"load_s": [...], "decode_tps": [...]} ring buffers.
        self._observed: dict[str, dict[str, list[float]]] = {}

    # -- loading -----------------------------------------------------------

    @property
    def plan(self) -> RoutingPlan | None:
        if not self._loaded:
            self.reload()
        return self._plan

    def reload(self) -> None:
        """(Re)load plan + overrides.  Never raises; failures → legacy."""
        self._loaded = True
        self._plan = None
        self._effective = None
        try:
            from src.llm.model_routing.plan import default_plan_path

            path = self._plan_path or (
                default_plan_path(self._state.base_url) if self._state else None
            )
            if path is None:
                return
            installed = self._state.installed() if self._state else None
            plan = load_plan(path, installed=installed)
            if plan is None:
                return
            effective = apply_overrides(
                plan, self._overrides.current(), installed=installed
            )
            self._plan = plan
            self._effective = effective
        except Exception as exc:  # noqa: BLE001 — REQ-001: never raise into a request
            logger.warning("[routing] Plan load failed (%s) — legacy routing.", exc)
            self._plan = None
            self._effective = None

    @property
    def effective_plan(self) -> RoutingPlan | None:
        """The plan with overrides applied (what resolve() actually uses)."""
        if not self._loaded:
            self.reload()
        return self._effective.plan if self._effective else None

    def after_call(self, profile: str, *, priority: str = "interactive") -> None:
        """Offer the completed profile call to the nonblocking prewarm hook."""
        if priority == "background" or self._on_prewarm is None:
            return
        try:
            self._on_prewarm(profile)
        except Exception:  # noqa: BLE001 — prewarm is advisory
            logger.debug("[routing] prewarm hook failed for %r", profile, exc_info=True)

    # -- resolution ---------------------------------------------------------

    def resolve(
        self,
        profile: str,
        *,
        step_kind: str | None = None,
        force: str | None = None,
        priority: str = "interactive",
        has_images: bool = False,
        turn: TurnContext | None = None,
    ) -> Resolution | None:
        """Resolve *profile* to a model + options.

        ``None`` means "this router has nothing to say" — the caller
        (ModelRouter facade) falls back to legacy resolution.  Returned
        today for cloud-bound profiles and unknown profiles, so those
        paths are provably untouched.
        """
        route = self._bindings.get(profile)
        if route is None:
            return None

        # 1. Cloud wins: no Ollama calls, no plan lookup (REQ-003).
        if route.provider != "ollama":
            return Resolution(route.provider, route.model, {}, "cloud")

        plan = self.effective_plan
        kind = step_kind or DEFAULT_STEP_KIND.get(profile, "decision")

        # 2. No plan → configured binding, untouched.
        if plan is None:
            return Resolution(route.provider, route.model, {}, "legacy_no_plan")

        # A plan compiled against different bindings must not silently
        # rebind this profile (spec §9): treat the profile as unbound.
        configured_model = normalize_model(route.model)
        profile_plan = plan.profiles.get(profile)
        if profile_plan is not None and normalize_model(profile_plan.home) != configured_model:
            logger.warning(
                "[routing] Plan home for %r is %s but config binds %s — "
                "plan stale for this profile; re-run optimize. Using config.",
                profile, profile_plan.home, configured_model,
            )
            profile_plan = None
        if profile_plan is None:
            return Resolution(route.provider, route.model, {}, "legacy_no_plan")

        resident_set = set(plan.resident_set)
        turn = turn if turn is not None else (current_turn() if priority != "background" else None)
        if turn is not None and self._on_turn_end is not None:
            turn._end_callbacks.setdefault(id(self), self._on_turn_end)
        # TASK-045 (spec §11): a home that came from the OVERRIDE file
        # reports reason="override", not "home" — the ``show`` badges and
        # debug logs then agree about where the choice came from.
        home_reason = (
            "override"
            if self._effective is not None
            and f"profiles.{profile}.home" in self._effective.overridden_keys
            else "home"
        )

        def _options(model: str, *, is_excursion: bool = False) -> dict[str, Any]:
            """Plan-sourced options — the single place they are built
            (REQ-004: never option drift)."""
            options: dict[str, Any] = {}
            ctx = plan.model_ctx(model)
            if (model == plan.workhorse
                    and normalize_model(str(plan.cold_start.get("model") or "")) == model
                    and plan.cold_start.get("ctx") is not None):
                ctx = plan.cold_start["ctx"]
            if ctx is not None:
                options["num_ctx"] = ctx
            think = profile_plan.think
            if think is not None:
                options["think"] = think
            if model in resident_set or model == plan.workhorse:
                options["keep_alive"] = _resident_keep_alive()
            elif is_excursion:
                options["keep_alive"] = _excursion_keep_alive()
            return options

        def _finish(model: str, reason: str, *, is_excursion: bool = False) -> Resolution:
            if turn is not None:
                turn.loaded.add(normalize_model(model))
                if is_excursion:
                    turn.excursion = True
            return Resolution(route.provider, model, _options(model, is_excursion=is_excursion), reason)

        # 3. force: 'home' skips accept-lists; a model id pins the model
        #    (still installed-checked).  Plan options still apply.
        if force:
            if force == "home":
                return _finish(profile_plan.home, "forced")
            forced = normalize_model(force)
            installed = self._state.installed() if self._state else None
            if installed is not None and forced not in installed:
                logger.warning(
                    "[routing] force=%s is not installed — using home %s",
                    forced, profile_plan.home,
                )
                return _finish(profile_plan.home, "forced")
            is_excursion = forced != profile_plan.home
            return _finish(forced, "forced", is_excursion=is_excursion)

        # 4. Host state.  Unknown state → home (conservative).
        snapshot = self._state.snapshot() if self._state else None
        if snapshot is None:
            return _finish(profile_plan.home, home_reason)

        # 5. Home resident → home.
        if profile_plan.home in snapshot:
            return _finish(profile_plan.home, home_reason)

        # 6. Walk the accept list, best first (plan sorts them).
        accept_lists = (
            profile_plan.accept_resident_images if has_images
            else profile_plan.accept_resident
        )
        for entry in accept_lists.get(kind, ()):
            if entry.model not in snapshot:
                continue
            if entry.scope == "same_turn":
                if turn is None or entry.model not in turn.loaded:
                    continue
            # NOTE: capability and cost gates were checked at COMPILE time
            # (profiler stages 4-5); at runtime the list is trusted, and a
            # failed gate could never have produced an entry (plan.py
            # drops gate=="fail" on load as a second line of defence).
            return _finish(entry.model, "resident_accept")

        cold_start = plan.cold_start
        if (priority != "background"
            and (turn is None or not turn.loaded)
                and cold_start.get("profile") == profile
                and cold_start.get("step_kind") == kind):
            candidate = normalize_model(str(cold_start.get("model") or ""))
            eligible = {
                entry.model for entry in accept_lists.get(kind, ())
            }
            if candidate and candidate in eligible:
                return _finish(candidate, "cold_start")

        # 7. Nothing resident serves us: go home.  Successful completion
        # offers the configured prewarm hook after the Ollama lock is released.
        return _finish(profile_plan.home, home_reason)

    # -- staleness watcher (spec §11 tail) -----------------------------------

    def observe(self, model: str, *, load_s: float | None = None,
                decode_tps: float | None = None) -> None:
        """Record one observed measurement; warn once when drift >2x plan."""
        canonical = normalize_model(model)
        bucket = self._observed.setdefault(
            canonical, {"load_s": [], "decode_tps": []}
        )
        if load_s is not None:
            bucket["load_s"].append(float(load_s))
        if decode_tps is not None:
            bucket["decode_tps"].append(float(decode_tps))
        plan = self.effective_plan
        if plan is None:
            return
        stats = plan.stats.get(canonical) or {}
        try:
            planned_load = float(stats.get("load_s") or 0)
            planned_tps = float(stats.get("decode_tps") or 0)
        except (TypeError, ValueError):
            return
        window_load = bucket["load_s"][-10:]
        window_tps = bucket["decode_tps"][-10:]
        if (planned_load and len(window_load) >= 10
                and sum(window_load) / len(window_load) > 2 * planned_load):
            logger.warning(
                "[routing] Plan stale: %s load time %.1fs is >2x the planned "
                "%.1fs over 10 calls — re-run optimize.", canonical,
                sum(window_load) / len(window_load), planned_load,
            )
            bucket["load_s"].clear()
        if (planned_tps and len(window_tps) >= 10
                and sum(window_tps) / len(window_tps) * 2 < planned_tps):
            logger.warning(
                "[routing] Plan stale: %s decode speed %.1f tok/s is <half "
                "the planned %.1f over 10 calls — re-run optimize.", canonical,
                sum(window_tps) / len(window_tps), planned_tps,
            )
            bucket["decode_tps"].clear()
