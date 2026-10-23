"""First-run bootstrap and freshness advisory for the OpenInterstate corpus.

Implements plan §8.1 (decision D6) in
``notes/openinterstate_migration_plan.md``. Four states, all non-blocking —
the planner degrades exactly as today whenever the corpus is absent:

``ready``
    Corpus imported (and, when the release directory is present, fresh).
    Silent.
``importing``
    Release files found but not imported (or a background re-import for a
    newer release is running).  The ``plan`` action says so instead of
    producing a plan without exits.
``stale``
    Corpus usable, but the release on disk is older than
    ``exits.stale_after_days``.  A one-line advisory is attached to the
    next road-trip interaction, then not again for this process.
``missing``
    Nothing imported and nothing to import from.  The ``plan`` action
    returns setup instructions verbatim instead of a fake-empty plan.

Triggers, per D6:

* **Boot** — called from ``create_road_trip_planner`` (so only when the road
  trip planner is enabled): observe, log, extract a waiting tarball, kick a
  background import.  Never blocks startup.
* **Road-trip action** — ``execute_gate`` runs on every skill action: it
  re-observes (cheap: one directory listing + one read-only SQLite query),
  so a tarball dropped mid-session is picked up on the next ``plan``.

No network: the user downloads; we extract, verify (checksums inside
``import_release``), and import.  Freshness is judged offline from
``manifest.json``.

``CORA_SKIP_OPENINTERSTATE_BOOTSTRAP=1`` disables everything — tests set it
in ``tests/conftest.py`` so the suite never blocks a ``plan`` action on a
machine without the corpus.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import tarfile
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

#: Env kill-switch (tests, and any embedder that wants no side effects).
SKIP_ENV = "CORA_SKIP_OPENINTERSTATE_BOOTSTRAP"

#: Status values.
READY = "ready"
STALE = "stale"
IMPORTING = "importing"
MISSING = "missing"

#: Current validated release artifacts (plan §8.1 setup message). Point at
#: openinterstate.org/releases/ for the canonical, evergreen list — these
#: pins are the pair this plan was built and field-verified against.
CORE_URL = (
    "https://github.com/tldev/openinterstate/releases/download/"
    "release-2026-07-13-gha-33/openinterstate-release-2026-07-13-gha-33.tar.gz"
)
SCORE_URL = (
    "https://github.com/tldev/openinterstate-reachability/releases/download/"
    "score-20260715-1351876/reachability.csv"
)

#: geoBoundaries ADM1 files (plan D2) — needed ONCE, at import time, for
#: state assignment. Commit-pinned URLs; licence CC-BY-4.0 (data/geo/ATTRIBUTION.md).
GEO_USA_URL = (
    "https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/"
    "9469f09592ced973a3448cf66b6100b741b64c0d/releaseData/gbOpen/USA/ADM1/"
    "geoBoundaries-USA-ADM1_simplified.geojson"
)
GEO_CAN_URL = (
    "https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/"
    "41af8f1e141eb6826ab9877e306df6f848b9ff0b/releaseData/gbOpen/CAN/ADM1/"
    "geoBoundaries-CAN-ADM1_simplified.geojson"
)

_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BootstrapStatus:
    state: str
    home: Path
    release_dir: Path | None = None
    release_date: str = ""
    age_days: int | None = None
    #: Human text for ``missing`` (setup) and ``stale`` (advisory).
    message: str = ""
    detail: str = ""


def skipped() -> bool:
    return os.environ.get(SKIP_ENV, "").strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

def discover_release(home: Path) -> Path | None:
    """Extracted release directory (``manifest.json`` present), if any."""
    from scripts.import_openinterstate import discover_release as _discover

    return _discover(Path(home))


def ensure_extracted(home: Path) -> Path | None:
    """Return an extracted release, unpacking a waiting ``.tar.gz`` first.

    Accepts either layout from D6: an already-extracted ``release-*/`` tree
    or a dropped tarball.  The GPX bundle (the one nested archive inside the
    tarball — plan §8.1) is skipped: not needed at runtime.  Python 3.12's
    ``filter="data"`` rejects path-traversal members; a corrupt or hostile
    archive is logged and skipped rather than crashing a boot path.
    """
    home = Path(home)
    found = discover_release(home)
    if found is not None:
        return found
    if not home.is_dir():
        return None
    for archive in sorted(home.glob("*.tar.gz")):
        try:
            with tarfile.open(archive, "r:gz") as tf:
                members = tf.getmembers()
                if not any(
                    m.name.rstrip("/").endswith("manifest.json") for m in members
                ):
                    continue  # not an OpenInterstate release archive
                keep = [
                    m for m in members
                    if "gpx" not in Path(m.name).parts
                    and not m.name.endswith(".gpx.zip")
                ]
                tf.extractall(home, members=keep, filter="data")
            logger.info("extracted %s", archive.name)
        except (tarfile.TarError, OSError) as exc:
            logger.warning("could not extract %s: %s", archive.name, exc)
            continue
        found = discover_release(home)
        if found is not None:
            return found
    return None


def _manifest_release_date(release_dir: Path) -> tuple[str, str]:
    """(release_id, ISO release_date) from manifest.json, '' when unknown."""
    import json

    try:
        data = json.loads((release_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", ""
    return str(data.get("release_id") or ""), str(data.get("release_date") or "")


def _db_state(db_path: Path) -> tuple[bool, str]:
    """(has_complete_corpus, stored_release_id) — read-only, never raises."""
    if not db_path.is_file():
        return False, ""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT release_id FROM corpus WHERE status='complete' LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False, ""
    return row is not None, (row[0] if row else "")


def geo_missing_message() -> str:
    """Download instructions for the state-boundary files (plan D2).

    They are needed once — at import, for state assignment — and live in
    ``data/geo/`` (gitignored with the rest of ``data/``), so a fresh
    machine must be told where to get them. Without this message the
    importer's "no usable features" error was the only signal.
    """
    usa = _geo_path()
    can = usa.parent / "geoBoundaries-CAN-ADM1_simplified.geojson"
    return (
        "State/province boundary files aren't set up yet (needed once, when "
        "importing the interstate data):\n"
        f"  curl -LO {GEO_USA_URL}\n"
        f"  curl -LO {GEO_CAN_URL}\n"
        "Save them as:\n"
        f"  {usa}\n"
        f"  {can}\n"
        "Licence: CC-BY-4.0 — keep data/geo/ATTRIBUTION.md with them."
    )


def states_ready() -> bool:
    return _geo_path().is_file()


def setup_message(home: Path) -> str:
    """The verbatim setup instructions a blocked ``plan`` action returns."""
    parts = [
        "I can't build a road trip plan yet: the interstate exit dataset "
        "isn't set up on this machine.\n\n"
        "Download these two files (any release from "
        "https://openinterstate.org/releases/ works):\n"
        f"  curl -LO {CORE_URL}\n"
        f"  curl -LO {SCORE_URL}\n\n"
        f"Drop them into: {Path(home).resolve()}\n\n"
        "I'll extract, verify and import them automatically on the next "
        "launch or the next road-trip request — first import takes a "
        "couple of minutes. Once done, ask me to plan again."
    ]
    if not states_ready():
        parts.append(geo_missing_message())
    return "\n\n".join(parts)


def stale_advisory(release_date: str, age_days: int, limit: int) -> str:
    return (
        f"Note: the interstate exit data is from {release_date} "
        f"({age_days} days old, limit {limit}); a newer OpenInterstate "
        "release may be available at https://openinterstate.org/releases/."
    )


def importing_message() -> str:
    return (
        "The interstate exit data is still importing (first-time setup or a "
        "new release). This takes a couple of minutes — ask me to plan "
        "again shortly. Check the log if it does not finish."
    )


# ---------------------------------------------------------------------------
# Import thread
# ---------------------------------------------------------------------------

_IMPORT_LOCK = threading.Lock()
_IMPORT_THREAD: threading.Thread | None = None
_IMPORT_ERROR: str = ""


def import_in_progress() -> bool:
    with _IMPORT_LOCK:
        return _IMPORT_THREAD is not None and _IMPORT_THREAD.is_alive()


def import_error() -> str:
    return _IMPORT_ERROR


def start_import(core_dir: Path, db_path: Path, reachability_dir: Path | None,
                 geo_path: Path) -> bool:
    """Kick the import in a daemon thread. False when one is already running."""
    global _IMPORT_THREAD, _IMPORT_ERROR
    with _IMPORT_LOCK:
        if _IMPORT_THREAD is not None and _IMPORT_THREAD.is_alive():
            return False

        def worker() -> None:
            global _IMPORT_ERROR
            try:
                from scripts.import_openinterstate import import_release

                import_release(
                    core_dir=Path(core_dir),
                    db_path=Path(db_path),
                    geo_path=Path(geo_path),
                    reachability_dir=Path(reachability_dir) if reachability_dir else None,
                    highways=None,
                )
                _IMPORT_ERROR = ""
                logger.info("background OpenInterstate import finished")
            except (Exception, SystemExit) as exc:  # noqa: BLE001 — logged, never fatal
                _IMPORT_ERROR = str(exc)
                logger.exception("background OpenInterstate import failed")

        _IMPORT_THREAD = threading.Thread(
            target=worker, name="openinterstate-import", daemon=True
        )
        _IMPORT_THREAD.start()
        return True


def wait_for_import(timeout: float | None = None) -> bool:
    """Test/CLI helper: block until the background import finishes."""
    with _IMPORT_LOCK:
        thread = _IMPORT_THREAD
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


def _today() -> date:
    """Today via ``src.clock`` (frozen in tests — clock discipline rule)."""
    try:
        from src.clock import now as clock_now

        return clock_now().date()
    except Exception:  # noqa: BLE001 — clock must never break the bootstrap
        return datetime.now(timezone.utc).date()


def _geo_path() -> Path:
    return _ROOT / "data" / "geo" / "geoBoundaries-USA-ADM1_simplified.geojson"


def _discover_reachability(home: Path) -> Path | None:
    from scripts.import_openinterstate import _discover_reachability as _find

    try:
        return _find(Path(home))
    except OSError:
        return None


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def check_status(
    *,
    home: Path,
    db_path: Path,
    stale_after_days: int = 365,
    kick_import: bool = True,
    now: date | None = None,
) -> BootstrapStatus:
    """Observe (and, unless ``kick_import=False``, advance) the bootstrap.

    Ordering matters: a waiting tarball is extracted *before* discovery, so
    "dropped the download" is one step, not two.
    """
    home = Path(home)
    db_path = Path(db_path)
    release_dir = ensure_extracted(home)

    complete, stored_id = _db_state(db_path)

    release_id = release_date = ""
    age: int | None = None
    if release_dir is not None:
        release_id, release_date = _manifest_release_date(release_dir)
        if release_date:
            try:
                stamp = date.fromisoformat(release_date[:10])
                today = now if now is not None else _today()
                age = (today - stamp).days
            except ValueError:
                age = None

    # Import needed? (no corpus yet, or the release on disk differs from
    # the one the corpus was built from — a freshly dropped newer tarball.)
    needs_import = release_dir is not None and (
        not complete or (release_id and stored_id and release_id != stored_id)
    )

    if needs_import:
        if kick_import and not states_ready():
            # Pre-empt the guaranteed import failure: the state files are
            # part of setup, and the importer's raw error is no substitute
            # for the download link (user-found gap, step 8 follow-up).
            return BootstrapStatus(
                state=IMPORTING,
                home=home,
                release_dir=release_dir,
                release_date=release_date,
                age_days=age,
                message=geo_missing_message(),
                detail="state boundary files missing",
            )
        if kick_import:
            start_import(
                release_dir, db_path, _discover_reachability(home), _geo_path()
            )
        return BootstrapStatus(
            state=IMPORTING,
            home=home,
            release_dir=release_dir,
            release_date=release_date,
            age_days=age,
            detail=(import_error() and f"import error: {import_error()}") or "",
        )

    if not complete:
        if import_in_progress():
            return BootstrapStatus(state=IMPORTING, home=home, release_dir=release_dir)
        if import_error():
            return BootstrapStatus(
                state=MISSING,
                home=home,
                message=(
                    f"{setup_message(home)}\n\n(The last automatic import "
                    f"failed: {import_error()})"
                ),
                detail="import failed",
            )
        return BootstrapStatus(state=MISSING, home=home, message=setup_message(home))

    # Corpus is usable.
    if age is not None and age > stale_after_days and release_date:
        return BootstrapStatus(
            state=STALE,
            home=home,
            release_dir=release_dir,
            release_date=release_date,
            age_days=age,
            message=stale_advisory(release_date, age, stale_after_days),
        )
    return BootstrapStatus(
        state=READY,
        home=home,
        release_dir=release_dir,
        release_date=release_date,
        age_days=age,
    )


# ---------------------------------------------------------------------------
# Config-driven entry points
# ---------------------------------------------------------------------------

_config_cache: tuple[Path, Path, int, bool] | None = None  # home, db, days, enabled


def _config() -> tuple[Path, Path, int, bool]:
    global _config_cache
    if _config_cache is None:
        from src.config import AppConfig

        exits = AppConfig.from_file().exits
        _config_cache = (
            Path(exits.openinterstate_home),
            Path(exits.data_file),
            int(exits.stale_after_days),
            bool(exits.enabled),
        )
    return _config_cache


def _reset_for_tests() -> None:
    """Clear cached config, advisory flag and import error (tests)."""
    global _config_cache, _advisory_shown, _IMPORT_ERROR
    _config_cache = None
    _advisory_shown = False
    _IMPORT_ERROR = ""


def boot_check() -> BootstrapStatus | None:
    """Startup hook — called from ``create_road_trip_planner`` (D6: only
    when the road trip planner is enabled). Observes, logs, extracts,
    kicks the import; never raises, never blocks."""
    if skipped():
        return None
    home, db_path, days, enabled = _config()
    if not enabled:
        return None
    try:
        status = check_status(home=home, db_path=db_path, stale_after_days=days)
    except Exception:  # noqa: BLE001 — a boot hook must not break boot
        logger.exception("OpenInterstate bootstrap check failed")
        return None
    if status.state == MISSING:
        logger.warning(
            "OpenInterstate corpus not set up (looked in %s) — road-trip "
            "plans will prompt for setup", home,
        )
    elif status.state == IMPORTING:
        logger.info("OpenInterstate corpus importing (%s)", status.release_dir)
        if not states_ready():
            logger.warning(geo_missing_message())
    elif status.state == STALE:
        logger.warning(status.message)
    # ready: silent (plan §8.1 state 4)
    return status


_advisory_shown = False


def execute_gate(action: str) -> tuple[str | None, str | None]:
    """Per-skill-action gate. Returns ``(blocker, stale_advisory)``.

    ``blocker`` — non-``None`` means: return this verbatim as the action's
    output, do not run the handler.  Only ``plan`` is gated: it is the path
    that would otherwise produce a fake-empty plan (§8.1).  ``estimate_eta``
    and the persisted-plan actions keep working without the corpus exactly
    as before.

    ``stale_advisory`` — a one-line note to attach to the *next successful*
    output, once per process.
    """
    global _advisory_shown
    if skipped():
        return None, None
    home, db_path, days, enabled = _config()
    if not enabled:
        return None, None
    try:
        status = check_status(home=home, db_path=db_path, stale_after_days=days)
    except Exception:  # noqa: BLE001 — advice is never load-bearing
        logger.exception("OpenInterstate bootstrap gate failed")
        return None, None

    blocker: str | None = None
    if action == "plan":
        if status.state == MISSING:
            blocker = status.message or setup_message(home)
        elif status.state == IMPORTING:
            # Specific instructions (e.g. missing state files) beat the
            # generic "still importing" line.
            blocker = status.message or importing_message()

    advisory: str | None = None
    if status.state == STALE and not _advisory_shown:
        _advisory_shown = True
        advisory = status.message
    return blocker, advisory
