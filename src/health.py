"""
Health / status reporting for CoraCortex subsystems.

Each subsystem exposes a ``check()`` function returning a ``SubsystemStatus``.
The top-level ``check_all()`` aggregates them into a single report.

Usage::

    from src.health import check_all
    report = check_all(config, chroma_client, scheduler)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class HealthState(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    DOWN = "down"


@dataclass
class SubsystemStatus:
    name: str
    state: HealthState
    message: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"state": self.state.value}
        if self.message:
            d["message"] = self.message
        if self.details:
            d["details"] = self.details
        return d


# ---------------------------------------------------------------------------
# Individual subsystem checks
# ---------------------------------------------------------------------------

def check_sqlite(db_path: str | Path) -> SubsystemStatus:
    """Verify SQLite database files exist and are readable."""
    import sqlite3

    path = Path(db_path)
    if not path.exists():
        return SubsystemStatus(
            name="sqlite",
            state=HealthState.DOWN,
            message=f"Database file not found: {path}",
        )

    try:
        conn = sqlite3.connect(str(path), timeout=3)
        cursor = conn.execute("PRAGMA integrity_check")
        result = cursor.fetchone()
        conn.close()

        if result and result[0] == "ok":
            size_mb = path.stat().st_size / (1024 * 1024)
            return SubsystemStatus(
                name="sqlite",
                state=HealthState.OK,
                details={"path": str(path), "size_mb": round(size_mb, 2)},
            )
        else:
            return SubsystemStatus(
                name="sqlite",
                state=HealthState.DEGRADED,
                message=f"Integrity check returned: {result}",
            )
    except Exception as exc:
        return SubsystemStatus(
            name="sqlite",
            state=HealthState.DOWN,
            message=str(exc),
        )


def check_chroma(chroma_client: Any) -> SubsystemStatus:
    """Check ChromaDB is reachable and the collection exists."""
    if chroma_client is None:
        return SubsystemStatus(
            name="chroma",
            state=HealthState.DOWN,
            message="ChromaDB client not initialised",
        )

    try:
        collections = chroma_client.list_collections()
        count = len(collections) if isinstance(collections, list) else len(list(collections))
        return SubsystemStatus(
            name="chroma",
            state=HealthState.OK,
            details={"collections": count},
        )
    except Exception as exc:
        return SubsystemStatus(
            name="chroma",
            state=HealthState.DOWN,
            message=str(exc),
        )


def check_scheduler(scheduler: Any) -> SubsystemStatus:
    """Check task scheduler is running and report job count."""
    if scheduler is None:
        return SubsystemStatus(
            name="scheduler",
            state=HealthState.DOWN,
            message="Scheduler not initialised",
        )

    try:
        running = getattr(scheduler, "_running", False)
        aps = getattr(scheduler, "_scheduler", None)
        job_count = 0
        if aps is not None:
            jobs = aps.get_jobs()
            job_count = len(jobs) if isinstance(jobs, list) else len(list(jobs))

        state = HealthState.OK if running else HealthState.DEGRADED
        return SubsystemStatus(
            name="scheduler",
            state=state,
            message="Running" if running else "Not started",
            details={"running": running, "jobs": job_count},
        )
    except Exception as exc:
        return SubsystemStatus(
            name="scheduler",
            state=HealthState.DOWN,
            message=str(exc),
        )


def check_llm_providers(config: Any) -> SubsystemStatus:
    """Report configured LLM providers and routes."""
    routes = getattr(config, "model_routes", {})
    if not routes:
        return SubsystemStatus(
            name="llm",
            state=HealthState.DEGRADED,
            message="No model routes configured",
        )

    providers_summary = {}
    for route_name, route in routes.items():
        provider = getattr(route, "provider", "unknown")
        model = getattr(route, "model", "unknown")
        providers_summary[route_name] = f"{provider}/{model}"

    # Report available provider configs (redacted — no API keys)
    provider_configs = getattr(config, "providers", {}) or {}
    available_providers = {}
    for name, cfg in provider_configs.items():
        info = cfg.to_dict() if hasattr(cfg, "to_dict") else {"default_model": getattr(cfg, "default_model", "")}
        available_providers[name] = info

    return SubsystemStatus(
        name="llm",
        state=HealthState.OK,
        details={
            "routes": providers_summary,
            "available_providers": available_providers,
        },
    )


def check_data_directory(config: Any) -> SubsystemStatus:
    """Check that key data directories exist."""
    data_root = Path(getattr(config, "data_root", "./data"))
    kb_root = Path(getattr(config, "kb_root", "./kb"))
    wiki_root = Path(getattr(config, "wiki_root", "./wiki"))

    missing = [str(p) for p in (data_root, kb_root, wiki_root) if not p.exists()]
    if missing:
        return SubsystemStatus(
            name="directories",
            state=HealthState.DEGRADED,
            message=f"Missing directories: {', '.join(missing)}",
        )

    return SubsystemStatus(
        name="directories",
        state=HealthState.OK,
        details={
            "data": str(data_root),
            "kb": str(kb_root),
            "wiki": str(wiki_root),
        },
    )


# ---------------------------------------------------------------------------
# Aggregated health check
# ---------------------------------------------------------------------------

@dataclass
class HealthReport:
    overall: HealthState
    uptime_seconds: float
    subsystems: dict[str, SubsystemStatus] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.overall.value,
            "uptime_seconds": round(self.uptime_seconds, 1),
            "subsystems": {
                name: sub.to_dict() for name, sub in self.subsystems.items()
            },
        }


_START_TIME = time.monotonic()


def check_all(
    config: Any = None,
    chroma_client: Any = None,
    scheduler: Any = None,
) -> HealthReport:
    """Run all subsystem checks and return an aggregated report."""
    subsystems: dict[str, SubsystemStatus] = {}

    if config is not None:
        subsystems["sqlite"] = check_sqlite(getattr(config, "metadata_db_path", "./data/metadata.db"))
        subsystems["llm"] = check_llm_providers(config)
        subsystems["directories"] = check_data_directory(config)

    if chroma_client is not None:
        subsystems["chroma"] = check_chroma(chroma_client)

    if scheduler is not None:
        subsystems["scheduler"] = check_scheduler(scheduler)

    # Overall: worst state wins
    if any(s.state == HealthState.DOWN for s in subsystems.values()):
        overall = HealthState.DOWN
    elif any(s.state == HealthState.DEGRADED for s in subsystems.values()):
        overall = HealthState.DEGRADED
    else:
        overall = HealthState.OK

    uptime = time.monotonic() - _START_TIME

    return HealthReport(
        overall=overall,
        uptime_seconds=uptime,
        subsystems=subsystems,
    )
