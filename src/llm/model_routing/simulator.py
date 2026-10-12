"""Deterministic fake Ollama host for routing simulations and tests."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping

from src.llm.model_routing.ollama_state import normalize_model

_BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class FakeModel:
    size_mb: int = 1
    size_by_ctx: Mapping[int, int] = field(default_factory=dict)
    load_s: float = 0.0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0

    def size_at(self, ctx: int) -> int:
        points = sorted((int(k), int(v)) for k, v in self.size_by_ctx.items())
        if not points:
            return max(0, int(self.size_mb))
        if ctx <= points[0][0]:
            return points[0][1]
        if ctx >= points[-1][0]:
            if len(points) == 1:
                return points[0][1]
            (ctx_a, size_a), (ctx_b, size_b) = points[-2:]
        else:
            (ctx_a, size_a), (ctx_b, size_b) = next(
                (left, right)
                for left, right in zip(points, points[1:])
                if left[0] <= ctx <= right[0]
            )
        slope = (size_b - size_a) / max(1, ctx_b - ctx_a)
        return max(0, round(size_a + (ctx - ctx_a) * slope))


class FakeOllama:
    """A tiny VRAM-limited host with LRU eviction and Ollama-like state."""

    def __init__(
        self,
        budget_mb: int,
        models: Mapping[str, FakeModel | Mapping[str, Any] | int],
    ) -> None:
        self.budget_mb = max(0, int(budget_mb))
        self.models = {
            normalize_model(name): self._coerce_model(model)
            for name, model in models.items()
        }
        self.loaded: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.last_evicted: tuple[str, ...] = ()
        self.load_seconds = 0.0

    @staticmethod
    def _coerce_model(model: FakeModel | Mapping[str, Any] | int) -> FakeModel:
        if isinstance(model, FakeModel):
            return model
        if isinstance(model, (int, float)):
            return FakeModel(size_mb=int(model))
        size_by_ctx = model.get("size_by_ctx") or {}
        return FakeModel(
            size_mb=int(model.get("size_mb") or model.get("size_vram_mb") or 1),
            size_by_ctx={int(k): int(v) for k, v in size_by_ctx.items()},
            load_s=float(model.get("load_s") or 0.0),
            prefill_tps=float(model.get("prefill_tps") or 0.0),
            decode_tps=float(model.get("decode_tps") or 0.0),
        )

    @classmethod
    def from_plan(
        cls,
        plan: Mapping[str, Any],
        *,
        vram_mb: int | None = None,
    ) -> "FakeOllama":
        stats = plan.get("stats") or {}
        contexts = plan.get("ctx") or {}
        models: dict[str, FakeModel] = {}
        names = set(stats) | set(contexts)
        profiles = plan.get("profiles") or {}
        for profile in profiles.values():
            names.add(str(profile.get("home") or ""))
            for entries in (profile.get("accept_resident") or {}).values():
                names.update(str(entry.get("model") or "") for entry in entries)
        cold_start = plan.get("cold_start") or {}
        if cold_start.get("model"):
            names.add(str(cold_start["model"]))

        for name in names:
            model = normalize_model(name)
            if not model:
                continue
            stat = stats.get(name) or stats.get(model) or {}
            measured_ctx = int(stat.get("ctx") or contexts.get(name)
                               or contexts.get(model) or 4096)
            size_mb = int(stat.get("size_vram_mb") or stat.get("size_mb") or 1)
            size_by_ctx = {
                int(ctx): int(size)
                for ctx, size in (stat.get("size_by_ctx") or {}).items()
            }
            size_by_ctx.setdefault(measured_ctx, size_mb)
            models[model] = FakeModel(
                size_mb=size_mb,
                size_by_ctx=size_by_ctx,
                load_s=float(stat.get("load_s") or 0.0),
                prefill_tps=float(stat.get("prefill_tps") or 0.0),
                decode_tps=float(stat.get("decode_tps") or 0.0),
            )

        budget_mb = cls._usable_budget(plan.get("host") or {}, vram_mb)
        if budget_mb is None:
            budget_mb = max((model.size_mb for model in models.values()), default=1)
        return cls(budget_mb, models)

    @staticmethod
    def _usable_budget(host: Mapping[str, Any], vram_mb: int | None) -> int | None:
        total = vram_mb if vram_mb is not None else host.get("vram_budget_mb")
        if not isinstance(total, (int, float)) or total <= 0:
            return None
        total = int(total)
        baseline = int(host.get("vram_reserve_mb")
                       or host.get("baseline_vram_mb")
                       or host.get("headroom_mb") or 0)
        embedding = int(host.get("embedding_vram_mb") or 0)
        usable = max(0, total - baseline - embedding)
        percent = host.get("vram_percent_cap")
        if isinstance(percent, (int, float)) and 0 < percent <= 100:
            usable = min(usable, total * int(percent) // 100)
        return usable

    def size_at(self, model: str, ctx: int) -> int:
        spec = self.models.get(normalize_model(model), FakeModel())
        return spec.size_at(int(ctx))

    @property
    def used_mb(self) -> int:
        return sum(int(entry["size_mb"]) for entry in self.loaded.values())

    def is_loaded(self, model: str, ctx: int | None = None) -> bool:
        entry = self.loaded.get(normalize_model(model))
        return entry is not None and (ctx is None or entry["context_length"] == ctx)

    def load(self, model: str, *, ctx: int = 4096) -> bool:
        canonical = normalize_model(model)
        self.last_evicted = ()
        spec = self.models.get(canonical)
        if spec is None:
            return False
        current = self.loaded.get(canonical)
        if current is not None and current["context_length"] == ctx:
            self.loaded.move_to_end(canonical)
            return True
        size_mb = spec.size_at(ctx)
        if size_mb > self.budget_mb:
            return False
        evicted: list[str] = []
        if current is not None:
            self.loaded.pop(canonical)
            evicted.append(canonical)
        while self.loaded and self.used_mb + size_mb > self.budget_mb:
            old_model, _ = self.loaded.popitem(last=False)
            if old_model not in evicted:
                evicted.append(old_model)

        self.loaded[canonical] = {
            "size_mb": size_mb,
            "context_length": int(ctx),
            "processor": "100% GPU",
            "load_s": spec.load_s,
        }
        self.last_evicted = tuple(evicted)
        self.load_seconds += spec.load_s
        return True

    def unload(self, model: str) -> bool:
        self.last_evicted = ()
        return self.loaded.pop(normalize_model(model), None) is not None

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            model: {
                "name": model,
                "size": int(entry["size_mb"]) * _BYTES_PER_MB,
                "size_vram": int(entry["size_mb"]) * _BYTES_PER_MB,
                "context_length": entry["context_length"],
                "processor": entry["processor"],
            }
            for model, entry in self.loaded.items()
        }

    def api_ps(self) -> dict[str, list[dict[str, Any]]]:
        """Return a payload shaped like Ollama's ``/api/ps`` response."""
        return {"models": [
            {
                "name": model,
                "size": int(entry["size_mb"]) * _BYTES_PER_MB,
                "size_vram": int(entry["size_mb"]) * _BYTES_PER_MB,
                "context_length": entry["context_length"],
                "processor": entry["processor"],
                "runner": "llamacpp",
            }
            for model, entry in self.loaded.items()
        ]}

    def generate(self, model: str, prompt: str, *, ctx: int = 4096) -> dict[str, int] | None:
        canonical = normalize_model(model)
        was_loaded = self.is_loaded(canonical, ctx)
        if not self.load(canonical, ctx=ctx):
            return None
        spec = self.models[canonical]
        prompt_tokens = len(prompt.split())
        output_tokens = 1
        prefill_ns = (int(prompt_tokens / spec.prefill_tps * 1e9)
                      if spec.prefill_tps > 0 else 0)
        eval_ns = (int(output_tokens / spec.decode_tps * 1e9)
                   if spec.decode_tps > 0 else 0)
        return {
            "load_duration": 0 if was_loaded else int(spec.load_s * 1e9),
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": prefill_ns,
            "eval_count": output_tokens,
            "eval_duration": eval_ns,
        }