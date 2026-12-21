"""Built-in SkillPlugin and OrchestratorPlugin factories.

Each factory receives (:class:`PluginDeps`, :class:`PluginConfig`) and
returns a ready instance, or ``None`` when the plugin declines to register
(e.g. typed config still says disabled).  ``main.py`` iterates the lists
below — adding a plugin means writing a factory (or module entry point)
and appending one line here (or to a user include list later).

Config resolution lives in :mod:`src.plugins.host`: dedicated
``config/<name>.yaml|.json`` first, then legacy multi-plugin files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from src.config import FlightPlannerConfig, RoadTripPlannerConfig, WebSearchConfig
from src.plugins.host import PluginConfig, PluginDeps

logger = logging.getLogger(__name__)

CapabilityFactory = Callable[[PluginDeps, PluginConfig], Any]
OrchestratorFactory = Callable[[PluginDeps, PluginConfig], Any]


# ---------------------------------------------------------------------------
# Capability plugins (SkillPlugin family — LLM-invoked tools)
# ---------------------------------------------------------------------------


def create_web_search(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.web_search import WebSearchSkill

    # Preferred: dedicated file or legacy capabilities block.
    if cfg.source != "default":
        typed = WebSearchConfig.from_mapping(cfg.as_dict())
    else:
        # No plugin file / block — fall back to AppConfig (already parsed).
        typed = getattr(deps.app, "web_search", None) or WebSearchConfig()
    settings = {
        "enabled": typed.enabled,
        "engine": typed.engine,
        "engines": typed.engines,
        "providers": typed.providers,
        "failover_order": typed.failover_order,
        "locale_aware": typed.locale_aware,
        "max_results": typed.max_results,
        "timeout": typed.timeout,
        "data_dir": str(deps.app.data_root),
    }
    locale = {
        "city": "",
        "province": getattr(deps.app.locale, "province", ""),
        "country": getattr(deps.app.locale, "country", ""),
    }
    return WebSearchSkill(config=settings, locale=locale)


def create_email_ops(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.email_ops import EmailOpsSkill

    # Credentials and hosts come from app.yaml email / dual_email — not a
    # separate skill file.  The dedicated file is only an enable gate.
    return EmailOpsSkill(config=deps.app.chat_email)


def create_calendar_ops(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.calendar_ops import CalendarOpsSkill

    store = deps.calendar_store
    if store is None:
        from src.stores.calendar_store import CalendarStore

        store = CalendarStore(Path(deps.app.data_root) / "calendar.db")
    return CalendarOpsSkill(store=store)


def create_todo_ops(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.todo_ops import TodoOpsSkill

    store = deps.todo_store
    if store is None:
        from src.stores.todo_store import TodoStore

        store = TodoStore(Path(deps.app.data_root) / "todos.db")
    return TodoOpsSkill(store=store)


def create_road_trip_planner(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    if cfg.source != "default":
        typed = RoadTripPlannerConfig.from_mapping(cfg.as_dict())
    else:
        typed = getattr(deps.app, "road_trip_planner", None) or (
            RoadTripPlannerConfig()
        )
    if not typed.enabled:
        return None
    # First-run bootstrap for the OpenInterstate corpus (plan §8.1 / D6):
    # runs only when the road trip planner is enabled; observes/extracts/
    # kicks a background import; never blocks boot. Test suites skip via
    # CORA_SKIP_OPENINTERSTATE_BOOTSTRAP.
    try:
        from src.llm.openinterstate_bootstrap import boot_check

        boot_check()
    except Exception:  # noqa: BLE001 — boot hook must not break plugin load
        logger.exception("OpenInterstate bootstrap boot_check failed")
    store = deps.calendar_store
    if store is None:
        from src.stores.calendar_store import CalendarStore

        store = CalendarStore(Path(deps.app.data_root) / "calendar.db")
    return RoadTripPlannerSkill(
        llm_call=deps.llm_call,
        config=typed,
        calendar_store=store,
    )


def create_flight_planner(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.flight_planner import FlightPlannerSkill

    if cfg.source != "default":
        typed = FlightPlannerConfig.from_mapping(cfg.as_dict())
    else:
        typed = getattr(deps.app, "flight_planner", None) or (
            FlightPlannerConfig()
        )
    if not typed.enabled:
        return None
    return FlightPlannerSkill(llm_call=deps.llm_call, config=typed)


def create_thundercraft_search(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.skills.thundercraft import ThunderCraftSearchSkill
    from src.thundercraft.client import ThunderCraftClient

    settings = cfg.as_dict()
    timeout = max(1.0, float(settings.get("timeout_seconds", 30)))
    default_limit = max(1, int(settings.get("default_limit", 50)))
    max_limit = max(default_limit, int(settings.get("max_limit", 200)))
    client = ThunderCraftClient(
        executable=str(settings.get("executable", "thundercraft")),
        db=str(settings.get("db", "")),
        timeout_seconds=timeout,
        default_limit=default_limit,
        max_limit=max_limit,
    )
    return ThunderCraftSearchSkill(client=client, max_limit=max_limit)


# ---------------------------------------------------------------------------
# Orchestrator plugins (phase machines — plugin directs after recognition)
# ---------------------------------------------------------------------------


def create_vacation_planner(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.orchestrators.config import VacationConfig
    from src.plugins.orchestrators.vacation.planner import (
        VacationPlannerOrchestrator,
    )
    from src.plugins.orchestrators.vacation.store import TripStore

    typed = VacationConfig.from_dict(cfg.as_dict())
    if not typed.enabled:
        return None
    trip_store = deps.extras.get("trip_store")
    if trip_store is None:
        trip_store = TripStore(Path(deps.app.data_root) / "trips.db")
        deps.extras["trip_store"] = trip_store
    return VacationPlannerOrchestrator(
        trip_store=trip_store,
        config=typed,
        memory_store=deps.extras.get("memory_store"),
    )


def create_shopping_coordinator(deps: PluginDeps, cfg: PluginConfig) -> Any:
    from src.plugins.orchestrators.config import ShoppingConfig
    from src.plugins.orchestrators.shopping.coordinator import (
        ShoppingCoordinator,
    )
    from src.plugins.orchestrators.shopping.store import ShoppingStore

    typed = ShoppingConfig.from_dict(cfg.as_dict())
    if not typed.enabled:
        return None
    store = deps.extras.get("shopping_store")
    if store is None:
        store = ShoppingStore(Path(deps.app.data_root) / "shopping.db")
        deps.extras["shopping_store"] = store
    return ShoppingCoordinator(
        store=store,
        browser_enabled=typed.resolve_browser(),
        fetch_timeout=typed.fetch_timeout,
        browser_idle_timeout=typed.browser_idle_timeout,
        country=getattr(deps.app.locale, "country", ""),
    )


# ---------------------------------------------------------------------------
# Launch lists — append a (name, factory) pair to add a built-in
# ---------------------------------------------------------------------------

CAPABILITY_FACTORIES: list[tuple[str, CapabilityFactory]] = [
    ("web_search", create_web_search),
    ("email_ops", create_email_ops),
    ("calendar_ops", create_calendar_ops),
    ("todo_ops", create_todo_ops),
    ("road_trip_planner", create_road_trip_planner),
    ("flight_planner", create_flight_planner),
    ("thundercraft_search", create_thundercraft_search),
]

ORCHESTRATOR_FACTORIES: list[tuple[str, OrchestratorFactory]] = [
    ("vacation_planner", create_vacation_planner),
    ("shopping_coordinator", create_shopping_coordinator),
]
