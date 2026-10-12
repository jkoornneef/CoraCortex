"""Best-effort model prewarm and excursion release hooks."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from src.llm.model_routing.ollama_state import normalize_model
from src.llm.model_routing.router import (
    _excursion_keep_alive,
    _resident_keep_alive,
)

logger = logging.getLogger(__name__)


class PrewarmManager:
    """Run plan lifecycle actions asynchronously between Ollama calls."""

    def __init__(
        self,
        state: Any,
        resource_lock: Any,
        *,
        plan_provider: Callable[[], Any] | None = None,
        executor: Any = None,
    ) -> None:
        self._state = state
        self._resource_lock = resource_lock
        self._plan_provider = plan_provider or (lambda: None)
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ollama-prewarm"
        )

    def after_call(self, profile: str, *, priority: str = "interactive") -> None:
        if priority == "background":
            return
        plan = self._plan_provider()
        target = (plan.prewarm or {}).get(f"after:{profile}") if plan else None
        if target:
            self._submit(
                self._run_actions, plan, (), target,
                getattr(self._resource_lock, "current_user_token", None),
            )

    def end_turn(self, turn: Any) -> None:
        plan = self._plan_provider()
        if plan is None:
            return
        target = (plan.prewarm or {}).get("after:turn")
        self._submit(
            self._run_actions, plan, tuple(turn.loaded), target,
            getattr(self._resource_lock, "current_user_token", None),
        )

    def shutdown(self, *, wait: bool = True) -> None:
        shutdown = getattr(self._executor, "shutdown", None)
        if shutdown is not None:
            shutdown(wait=wait)

    def _submit(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            self._executor.submit(callback, *args)
        except Exception:  # noqa: BLE001 — maintenance must never fail a turn
            logger.debug("[routing] Could not schedule model lifecycle work", exc_info=True)

    def _run_actions(
        self, plan: Any, touched: tuple[str, ...], target: str | None,
        user_token: str | None,
    ) -> None:
        lock = self._resource_lock
        acquire = getattr(lock, "try_acquire", None) if lock is not None else None
        if acquire is None or not acquire(
            "ollama:lifecycle", allow_user_token=user_token
        ):
            return
        try:
            self._release_excursions(plan, touched)
            if target:
                self._prewarm(plan, target)
        except Exception:  # noqa: BLE001 — lifecycle work is advisory
            logger.debug("[routing] Model lifecycle work failed", exc_info=True)
        finally:
            lock.release("ollama:lifecycle")

    def _release_excursions(self, plan: Any, touched: tuple[str, ...]) -> None:
        resident = set(plan.resident_set)
        candidates = {
            profile.home
            for profile in plan.profiles.values()
            if profile.release == "after_turn" and profile.home in touched
        }
        for model in sorted(candidates - resident):
            self._state.unload(model)

    def _prewarm(self, plan: Any, model: str) -> None:
        target = normalize_model(model)
        snapshot = self._state.snapshot()
        if snapshot is None or target in snapshot:
            return

        resident = set(plan.resident_set)
        if (plan.verified_resident_set is not None
                and resident != set(plan.verified_resident_set)):
            logger.warning("[routing] Skipping prewarm: effective resident set "
                           "differs from the verified set")
            return

        if set(snapshot) - resident:
            logger.debug("[routing] Skipping prewarm of %s while non-plan models are loaded",
                         target)
            return
        if target not in resident and snapshot:
            logger.debug("[routing] Skipping prewarm of %s to protect resident models", target)
            return

        ctx = plan.model_ctx(target)
        if (target == plan.workhorse
                and normalize_model(str(plan.cold_start.get("model") or "")) == target
                and plan.cold_start.get("ctx") is not None):
            ctx = int(plan.cold_start["ctx"])
        if ctx is None:
            logger.debug("[routing] Skipping prewarm of %s without a planned context", target)
            return
        target_profile = next(
            (profile for profile in plan.profiles.values() if profile.home == target),
            None,
        )
        keep_alive = (
            _resident_keep_alive()
            if target in resident or target == plan.workhorse
            else _excursion_keep_alive()
        )
        before = set(snapshot)
        if not self._state.load(
            target, ctx=ctx, keep_alive=keep_alive,
            think=target_profile.think if target_profile else None,
        ):
            return
        after = self._state.snapshot() or {}
        expected = resident.intersection(before) | {target}
        missing = expected - set(after)
        if missing:
            logger.warning(
                "[routing] Prewarm of %s did not retain planned resident model(s): %s",
                target, ", ".join(sorted(missing)),
            )
            return
        logger.info("[routing] Prewarmed %s; resident=%s", target, sorted(after))