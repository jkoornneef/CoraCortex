"""Live check: does the config-driven `calculate` allow-list actually work?

Reads the REAL config/app.yaml and confirms:

  1. the synthesis model's probed tool capability,
  2. the route's `tools.allowed` is honoured (only `calculate` offered),
  3. a tool-capable synthesis model DOES call `calculate` for a scaling
     question,
  4. a model WITHOUT tool support is cleanly reported as unusable for
     tools, rather than silently erroring.

Requires a running Ollama. Run:
    python scripts/live_calculate_check.py

Pass a model name to force a specific synthesis model:
    python scripts/live_calculate_check.py mistral
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx                                                     # noqa: E402

from src.config import AppConfig                                  # noqa: E402
from src.llm.agent_tools import resolve_agent_tools                # noqa: E402
from src.llm.capability_resolver import CapabilityResolver         # noqa: E402
from src.llm.model_profiles import ModelProfileStore             # noqa: E402
from src.llm.modality import ModelRoute                            # noqa: E402
from src.llm.model_router import ModelRouter                       # noqa: E402


RECIPE_QUESTION = (
    "A cookie recipe calls for 250 g of flour and makes 24 cookies. "
    "I need to make 60 cookies. How many grams of flour do I need? "
    "Answer in grams, and show the working."
)

NO_MATH_QUESTION = (
    "In one or two sentences, what is the difference between a stock and a "
    "bond? No calculations are needed."
)

CONVERSION_QUESTION = (
    "My oven recipe calls for 450 degrees Fahrenheit. What temperature "
    "should I set it to in Celsius, and how many kilograms is 2.5 pounds? "
    "Use the tool for every conversion and report the exact numbers."
)


def _instrument(handlers: dict) -> tuple[dict, list]:
    calls: list[tuple[str, dict]] = []

    def _wrap(name, fn):
        def _inner(args):
            result = fn(args)
            calls.append((name, dict(args)))
            return result
        return _inner

    return {n: _wrap(n, f) for n, f in handlers.items()}, calls


def _build(cfg: AppConfig):
    """Build a router with a real CapabilityResolver attached."""
    router = ModelRouter(cfg)
    resolver = CapabilityResolver(
        cfg.providers,
        profile_store=ModelProfileStore(ROOT / "data" / "model_profiles.json"),
    )
    resolver.resolve_all(cfg.model_routes)
    router.set_capability_resolver(resolver)
    return router, resolver


def _force_model(cfg: AppConfig, model: str) -> None:
    route = cfg.model_routes["synthesis"]
    cfg.model_routes["synthesis"] = ModelRoute(
        provider=route.provider,
        model=model,
        tier=route.tier,
        vision=route.vision,
        tools_enabled=route.tools_enabled,
        tools_allowed=route.tools_allowed,
        tools_disallowed=route.tools_disallowed,
    )


def _supports_tools(model: str) -> bool:
    """Ask Ollama directly — /api/show is authoritative."""
    r = httpx.post("http://localhost:11434/api/show",
                   json={"model": model}, timeout=20)
    return "tools" in (r.json().get("capabilities") or [])


def main() -> int:
    cfg = AppConfig.from_file(str(ROOT / "config" / "app.yaml"))
    if len(sys.argv) > 1:
        _force_model(cfg, sys.argv[1])

    router, resolver = _build(cfg)
    route = router.get_synthesis_route()
    supports = _supports_tools(route.model)
    allowed = route.effective_tools() or ()

    print("=" * 72)
    print(f"synthesis route : {route.provider}/{route.model}")
    print(f"  tools_enabled : {route.tools_enabled}")
    print(f"  allowed       : {route.tools_allowed}")
    print(f"  disallowed    : {route.tools_disallowed}")
    print(f"  effective     : {route.effective_tools()}")
    print(f"  model reports tool support : {supports}")
    print("=" * 72)

    # Mirror generator._route_tools.
    schemas, handlers = [], {}
    if allowed and supports:
        schemas, handlers = resolve_agent_tools(
            list(allowed), caps_tools=True,
            caps_disallowed=route.tools_disallowed,
        )
    offered = [s["function"]["name"] for s in schemas]
    print(f"\ntools offered to model: {offered}")

    if allowed and not supports:
        print("NOTE: this model cannot call tools. generator withholds the "
              "allow-list and falls back to plain generation.")
        if offered:
            print("FAIL: tools offered to a model that cannot use them")
            return 1
        print("OK: correctly withheld tools from an incapable model.")
        return 0

    if offered != list(allowed):
        print(f"FAIL: offered {offered} != allow-list {list(allowed)}")
        return 1
    print("OK: allow-list honoured — only the named tool reaches the model.")

    system = (
        "You are answering a question from the user's personal documents.\n\n"
        "Tool rules:\n"
        f"- If answering requires any arithmetic (scaling quantities, "
        f"totalling costs, converting units), you MUST call the "
        f"available tool: {', '.join(offered)}.\n"
        "- Never compute a result in your head.\n"
        "- Do not state a numeric result until the tool has returned it.\n"
        "- If a tool call fails, say so rather than guessing.\n"
        "- Keep your usual citation and tone conventions."
    )
    llm = router._model(route)
    try:
        _routing, exec_fallback = resolver.get_routing_flags("synthesis")
    except Exception:
        exec_fallback = False
    print(f"text_tool_calls (execution fallback): {exec_fallback}")

    def ask(prompt):
        wrapped, calls = _instrument(handlers)
        t0 = time.time()
        text, _ = llm.generate_with_tools(
            prompt, system=system, tools=schemas,
            handlers=wrapped, temperature=0.2,
            text_tool_calls=exec_fallback,
        )
        return text, calls, time.time() - t0

    failures = 0
    print("\n" + "-" * 72)
    print("CASE 1: recipe scaling (250g flour, 24 -> 60 cookies)")
    print("-" * 72)
    text, calls, secs = ask(RECIPE_QUESTION)
    for n, a in calls:
        print(f"  TOOL CALL -> {n}({a})")
    print(f"  [{secs:.1f}s]\n{text}")
    if not calls:
        print("  FAIL: no tool call for a scaling question")
        failures += 1
    else:
        print("  OK: calculate was called.")

    print("\n" + "-" * 72)
    print("CASE 2: conceptual question (no arithmetic needed)")
    print("-" * 72)
    text, calls, secs = ask(NO_MATH_QUESTION)
    for n, a in calls:
        print(f"  TOOL CALL -> {n}({a})")
    print(f"  [{secs:.1f}s]\n{text}")
    if calls:
        print("  NOTE: called the tool anyway (wasteful but not fatal).")
    else:
        print("  OK: no spurious tool call.")

    print("\n" + "-" * 72)
    print("CASE 3: unit conversion (450F -> C, 2.5 lb -> kg)")
    print("-" * 72)
    text, calls, secs = ask(CONVERSION_QUESTION)
    for n, a in calls:
        print(f"  TOOL CALL -> {n}({a})")
    print(f"  [{secs:.1f}s]\n{text}")
    if not any(n == "convert_units" for n, _ in calls):
        print("  FAIL: no convert_units call for a conversion question")
        failures += 1
    else:
        print("  OK: convert_units was called.")

    print("\n" + "=" * 72)
    print("RESULT:", "PASS" if not failures else f"{failures} FAILURE(S)")
    print("=" * 72)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
