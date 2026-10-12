"""Ollama host state: read residency, load and unload models. No policy.

Plan Phase 3, TASK-020 (spec §7).  Everything here answers *questions
about the host* or *changes what is loaded*; nothing here decides which
model should serve a request — that is the router's job.  Keeping the
split strict is what makes the state object trivially fakeable in tests
(``FakeOllama`` in Phase 7 shares this surface).

Name handling
-------------
Providers say ``ollama/mistral``, ``/api/ps`` says ``mistral:latest``.
:func:`normalize_model` maps every spelling to the canonical
``name:tag`` form so comparisons never miss; raw names are kept alongside
in the returned dicts for logging and for calls back to the host.

Transport notes (verified live 2026-10-09, Ollama 0.40.0 — RECON §4):
the NATIVE endpoints honor ``options.num_ctx`` and ``keep_alive``; the
OpenAI-compat endpoint ignores ``num_ctx``.  That is why ``load`` here
always speaks the native ``/api/generate``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Read budgets.  /api/ps is tiny; /api/tags lists every model and gets a
# more generous one.  A cold /api/show can take a moment on big models.
_PS_TIMEOUT = 5.0
_TAGS_TIMEOUT = 15.0
_SHOW_TIMEOUT = 10.0
_GENERATE_TIMEOUT = 120.0  # a cold load can be slow; load() callers know


def normalize_model(name: str) -> str:
    """Canonical ``name:tag`` form for comparisons.

    Strips a provider prefix (``ollama/``) and treats ``mistral`` and
    ``mistral:latest`` as equal — Ollama itself does.  Lowercases nothing:
    model names are case-sensitive on some hosts.
    """
    canonical = str(name or "").strip()
    if canonical.startswith("ollama/"):
        canonical = canonical[len("ollama/"):]
    if canonical and ":" not in canonical.rsplit("/", 1)[-1]:
        canonical += ":latest"
    return canonical


def host_id(base_url: str) -> str:
    """Short stable id for one Ollama endpoint (plan §5).

    A hash of the NORMALIZED base URL, so ``http://host:11434/v1`` and
    ``http://host:11434`` map to the same per-host plan directory.
    """
    import hashlib

    normalized = str(base_url or "").strip().rstrip("/")
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:6]


class OllamaState:
    """Thin client for the host questions the router asks.

    ``snapshot()`` is cached for ``cache_seconds`` (spec §7: at most 2 s)
    because a turn consults it several times in quick succession; the
    cache is deliberately short because a LAN host's residency can change
    under us between turns.
    """

    def __init__(self, base_url: str, *, cache_seconds: float = 2.0):
        self.base_url = str(base_url or "").rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self._cache_seconds = cache_seconds
        self._snapshot: dict[str, dict[str, Any]] | None = None
        self._snapshot_at = 0.0

    # -- reads -------------------------------------------------------------

    def snapshot(self) -> dict[str, dict[str, Any]] | None:
        """Models currently loaded on the host, keyed by normalized name.

        ``None`` means the read FAILED (host unreachable, bad payload) —
        distinct from ``{}`` ("nothing is loaded"), because the router
        treats an unknown host state as "fall back home" rather than
        "nothing is resident, cold-load everything".
        """
        now = time.monotonic()
        if self._snapshot is not None and now - self._snapshot_at <= self._cache_seconds:
            return self._snapshot
        try:
            with httpx.Client(timeout=httpx.Timeout(_PS_TIMEOUT)) as client:
                resp = client.get(f"{self.base_url}/api/ps")
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001 — state reads never raise into callers
            logger.debug("[ollama_state] /api/ps failed at %s: %s", self.base_url, exc)
            return None

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None

        snapshot: dict[str, dict[str, Any]] = {}
        for entry in models:
            if not isinstance(entry, dict):
                continue
            raw_name = str(entry.get("name") or entry.get("model") or "")
            if not raw_name:
                continue
            snapshot[normalize_model(raw_name)] = {
                "name": raw_name,
                "size": entry.get("size"),
                "size_vram": entry.get("size_vram"),
                "digest": str(entry.get("digest") or ""),
                "expires_at": entry.get("expires_at"),
                "context_length": entry.get("context_length"),
            }
        self._snapshot = snapshot
        self._snapshot_at = now
        return snapshot

    def invalidate(self) -> None:
        """Drop the short-lived snapshot cache (after load/unload)."""
        self._snapshot = None

    def installed(self) -> dict[str, dict[str, Any]] | None:
        """Every installed model from ``/api/tags``, keyed by normalized
        name; raw name kept inside each entry.  ``None`` on failure."""
        try:
            with httpx.Client(timeout=httpx.Timeout(_TAGS_TIMEOUT)) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("[ollama_state] /api/tags failed at %s: %s", self.base_url, exc)
            return None

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None

        catalogue: dict[str, dict[str, Any]] = {}
        for entry in models:
            if not isinstance(entry, dict):
                continue
            raw_name = str(entry.get("name") or entry.get("model") or "")
            if not raw_name:
                continue
            catalogue[normalize_model(raw_name)] = {
                "name": raw_name,
                "digest": str(entry.get("digest") or ""),
                "capabilities": entry.get("capabilities") or [],
                "size": entry.get("size"),
            }
        return catalogue

    def version(self) -> str:
        """Server version from ``/api/version``, or ``\"unknown\"``."""
        try:
            with httpx.Client(timeout=httpx.Timeout(_PS_TIMEOUT)) as client:
                resp = client.get(f"{self.base_url}/api/version")
                resp.raise_for_status()
                payload = resp.json()
        except Exception:  # noqa: BLE001 — informational only
            return "unknown"
        return str(payload.get("version") or "unknown") if isinstance(payload, dict) else "unknown"

    def show(self, model: str) -> dict[str, Any] | None:
        """``/api/show`` for one model, or ``None`` on failure."""
        try:
            with httpx.Client(timeout=httpx.Timeout(_SHOW_TIMEOUT)) as client:
                resp = client.post(
                    f"{self.base_url}/api/show", json={"model": model}
                )
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("[ollama_state] /api/show failed for %s: %s", model, exc)
            return None
        return payload if isinstance(payload, dict) else None

    # -- writes ------------------------------------------------------------

    def load(
        self,
        model: str,
        *,
        ctx: int | None = None,
        keep_alive: Any = None,
        think: bool | None = None,
    ) -> bool:
        """Load *model* (native ``/api/generate``; ``num_ctx`` is honored
        there — RECON §4).  Returns False on failure, never raises.

        Sends a one-token prompt so the runner actually initialises compute
        buffers (an empty load under-reports size in ``/api/ps``).
        """
        body: dict[str, Any] = {
            "model": normalize_model(model),
            "prompt": "",
            "stream": False,
        }
        options: dict[str, Any] = {}
        if ctx is not None:
            options["num_ctx"] = int(ctx)
        if options:
            body["options"] = options
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if think is not None:
            body["think"] = think
        ok = self._post_generate(body)
        self.invalidate()
        return ok

    def unload(self, model: str) -> bool:
        """Release *model* (``keep_alive: 0``)."""
        ok = self._post_generate({
            "model": normalize_model(model),
            "keep_alive": 0,
            "stream": False,
            "prompt": "",
        })
        self.invalidate()
        return ok

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        ctx: int | None = None,
        num_predict: int | None = None,
        keep_alive: Any = None,
        images: list[bytes] | None = None,
    ) -> dict[str, Any] | None:
        """One native ``/api/generate`` with a REAL prompt.

        Returns the raw payload (``load_duration``, ``prompt_eval_count/
        duration``, ``eval_count/duration``, ``total_duration`` — all in
        nanoseconds) or ``None`` on failure.  Unlike ``load`` this
        produces tokens, so a subsequent ``/api/ps`` reports the TRUE
        footprint — compute buffers allocate on first use (spec §8,
        stage 2).  This is the benchmark/verification primitive.

        ``images`` (raw bytes) are sent base64-encoded for vision models.
        """
        body: dict[str, Any] = {
            "model": normalize_model(model),
            "prompt": prompt,
            "stream": False,
        }
        options: dict[str, int] = {}
        if ctx is not None:
            options["num_ctx"] = int(ctx)
        if num_predict is not None:
            options["num_predict"] = int(num_predict)
        if options:
            body["options"] = options
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if images:
            import base64
            body["images"] = [base64.b64encode(image).decode("ascii") for image in images]
        try:
            with httpx.Client(timeout=httpx.Timeout(_GENERATE_TIMEOUT)) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=body)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001 — bench calls report, never raise
            logger.debug(
                "[ollama_state] generate failed for %s: %s", body.get("model"), exc,
            )
            return None
        self.invalidate()
        return payload if isinstance(payload, dict) else None

    def _post_generate(self, body: dict[str, Any]) -> bool:
        try:
            with httpx.Client(timeout=httpx.Timeout(_GENERATE_TIMEOUT)) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=body)
                resp.raise_for_status()
                return True
        except Exception as exc:  # noqa: BLE001 — load/unload report, never raise
            logger.warning(
                "[ollama_state] /api/generate failed for %s: %s",
                body.get("model"), exc,
            )
            return False
