"""
Per-orchestrator configuration, loaded from ``config/orchestrator_plugins.json``.

Orchestrator-style plugins are configured separately from ingestion
connectors (``config/ingestion_plugins.json``) and from ``app.yaml``:
``app.yaml`` was growing unwieldy, and orchestrator config has a different
shape — each orchestrator owns a long-running workflow with its own store and
its own network/permission requirements.

The file is a flat mapping of orchestrator name to settings::

    {
      "shopping_coordinator": {
        "enabled": true,
        "browser_enabled": false,
        "browser_idle_timeout": 120,
        "fetch_timeout": 20
      }
    }

Resolution order for the browser flag is
``config file -> CORA_SHOPPING_ENABLE_BROWSER env var -> default``, so the env
var stays available as a one-off override for live testing without being the
only way to set it.

Every setting is optional.  A missing or malformed file degrades to defaults
rather than raising, because a bad config must never stop the app booting.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("./config/orchestrator_plugins.json")

BROWSER_ENV_VAR = "CORA_SHOPPING_ENABLE_BROWSER"
"""Env-var override for the shopping browser's browser escalation."""


def _env_bool(name: str) -> bool | None:
    """Read *name* as a boolean.  ``None`` when unset or unrecognised."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    raw = raw.strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def _as_bool(value: Any, default: bool) -> bool:
    """Coerce a JSON value to bool, tolerating strings and junk."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if isinstance(value, int):
        return bool(value)
    return default


def _as_float(value: Any, default: float) -> float:
    """Coerce a JSON value to float, tolerating strings and junk."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


@dataclass
class ShoppingConfig:
    """Settings for :class:`ShoppingCoordinator`.

    ``browser_enabled`` defaults to **False** on purpose.  Escalating to
    Playwright opens a Chromium process on the operator's desktop, which
    triggers a visible permission prompt on Windows.  A fresh checkout must
    therefore never do that implicitly.
    """

    enabled: bool = True
    """Register the orchestrator at all.  ``False`` means it is never
    registered, so ``ActionClassifier`` cannot activate it."""

    browser_enabled: bool = False
    """Escalate thin responses to a real browser.  Off by default — see above."""

    browser_idle_timeout: float = 120.0
    """Seconds of browser inactivity before auto-close."""

    fetch_timeout: float = 20.0
    """Per-request HTTP timeout, in seconds."""

    browser_env_override: bool | None = None
    """Resolved from :data:`BROWSER_ENV_VAR`; not a file setting."""

    def resolve_browser(self) -> bool:
        """Should we actually escalate to a browser?

        File setting wins; the env var is a convenience override applied on
        top of whatever the file said.
        """
        if self.browser_env_override is not None:
            return self.browser_enabled or self.browser_env_override
        return self.browser_enabled

    @classmethod
    def from_dict(cls, data: Any) -> "ShoppingConfig":
        """Build from a config-file fragment, tolerating a missing entry."""
        if not isinstance(data, dict):
            data = {}
        return cls(
            enabled=_as_bool(data.get("enabled"), True),
            # Note the default: False, not True.
            browser_enabled=_as_bool(data.get("browser_enabled"), False),
            browser_idle_timeout=_as_float(
                data.get("browser_idle_timeout"), 120.0
            ),
            fetch_timeout=_as_float(data.get("fetch_timeout"), 20.0),
            browser_env_override=_env_bool(BROWSER_ENV_VAR),
        )


@dataclass
class VacationConfig:
    """Settings for :class:`VacationPlannerOrchestrator`.

    Distinct from the road trip / flight planner **skills**, which are
    configured under ``skills:`` in app.yaml.  Those skills are called by this
    orchestrator but are not part of it.
    """

    enabled: bool = True
    """Register the orchestrator at all.  ``False`` means it is never
    registered, so ``ActionClassifier`` cannot activate it."""

    checkin_offsets_days: tuple[int, ...] = (60, 30, 14, 7)
    """Days before departure at which a check-in is scheduled.

    The purpose label for each offset is derived in
    :meth:`VacationPlannerOrchestrator.schedule_checkins`; this list only
    controls WHEN, not what each one is called.
    """

    auto_create_artifacts: bool = True
    """Create a calendar event and starter todos once trip basics are known.

    These are real writes to the user's calendar and todo store, performed
    without asking.  Set false to require an explicit instruction.
    """

    document_check_threshold_days: int = 60
    """Run the document (passport/visa/vaccine) check once the trip is within
    this many days."""

    driving_share: float = 0.75
    """Fraction of open-ended road-trip duration allocated to driving."""

    average_speed_mph: float = 55.0
    """Planning estimate used only for distance ceilings, never for route facts."""

    attraction_visit_hours: float = 1.5
    """Default dwell time used when code fits ranked attractions into trip time."""

    early_flight_hour: float = 8.0
    """Departures before this hour require pre-flight lodging or explicit not-needed."""

    airport_drive_threshold_hours: float = 2.0
    """Reserved for airport/port transfer and pre-travel lodging thresholds."""

    long_trip_days: int = 7
    """Trips longer than this require a long-term parking decision."""

    cancellation_todo_days: int = 7
    """Cancellation deadlines within this window are blocking todo items."""

    flight_transfer_min_hours: float = 0.5
    """Minimum grounded buffer after flight arrival before the next leg."""

    flight_transfer_max_hours: float = 1.0
    """Maximum default transfer buffer after flight arrival."""

    @classmethod
    def from_dict(cls, data: Any) -> "VacationConfig":
        """Build from a config-file fragment, tolerating a missing entry."""
        if not isinstance(data, dict):
            data = {}

        offsets_raw = data.get("checkin_offsets_days")
        offsets: tuple[int, ...] = (60, 30, 14, 7)
        if isinstance(offsets_raw, (list, tuple)):
            cleaned = tuple(
                int(d) for d in offsets_raw
                if isinstance(d, (int, float)) and not isinstance(d, bool)
            )
            if not cleaned and len(offsets_raw) > 0:
                # Junk (strings, nulls, objects) — keep the default rather
                # than silently disabling check-ins, which is a surprising
                # outcome for a typo.
                logger.warning(
                    "vacation_planner.checkin_offsets_days contained no "
                    "usable day counts — using default %s",
                    offsets,
                )
            elif not cleaned:
                # An explicit empty list is a valid choice: no check-ins.
                offsets = ()
            else:
                offsets = tuple(sorted(set(cleaned), reverse=True))

        return cls(
            enabled=_as_bool(data.get("enabled"), True),
            checkin_offsets_days=offsets,
            auto_create_artifacts=_as_bool(
                data.get("auto_create_artifacts"), True
            ),
            document_check_threshold_days=int(
                _as_float(data.get("document_check_threshold_days"), 60.0)
            ),
            driving_share=_as_float(data.get("driving_share"), 0.75),
            average_speed_mph=_as_float(data.get("average_speed_mph"), 55.0),
            attraction_visit_hours=_as_float(
                data.get("attraction_visit_hours"), 1.5
            ),
            early_flight_hour=_as_float(
                data.get("early_flight_hour"), 8.0
            ),
            airport_drive_threshold_hours=_as_float(
                data.get("airport_drive_threshold_hours"), 2.0
            ),
            long_trip_days=int(
                _as_float(data.get("long_trip_days"), 7.0)
            ),
            cancellation_todo_days=int(
                _as_float(data.get("cancellation_todo_days"), 7.0)
            ),
            flight_transfer_min_hours=_as_float(
                data.get("flight_transfer_min_hours"), 0.5
            ),
            flight_transfer_max_hours=_as_float(
                data.get("flight_transfer_max_hours"), 1.0
            ),
        )


@dataclass
class OrchestratorConfigs:
    """All orchestrator settings, keyed by orchestrator name."""

    shopping: ShoppingConfig = field(default_factory=ShoppingConfig)
    vacation: VacationConfig = field(default_factory=VacationConfig)

    def is_enabled(self, name: str) -> bool:
        """Is the named orchestrator switched on?"""
        if name == "shopping_coordinator":
            return self.shopping.enabled
        if name == "vacation_planner":
            return self.vacation.enabled
        # Unknown orchestrators default to enabled, matching the historical
        # behaviour where orchestrators registered unconditionally.
        return True


def load_configs(path: str | Path | None = None) -> OrchestratorConfigs:
    """Load orchestrator configs, degrading to defaults on any problem.

    Never raises: a malformed or missing file must not stop the app booting.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}

    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
            else:
                logger.warning(
                    "%s is not a JSON object — using defaults", config_path
                )
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Could not read orchestrator config %s (%s) — using defaults",
                config_path,
                exc,
            )
    else:
        logger.info("No orchestrator config at %s — using defaults", config_path)

    shopping_raw = raw.get("shopping_coordinator", {})
    vacation_raw = raw.get("vacation_planner", {})
    return OrchestratorConfigs(
        shopping=ShoppingConfig.from_dict(shopping_raw),
        vacation=VacationConfig.from_dict(vacation_raw),
    )