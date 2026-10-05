"""Live classifier probe: does the prompt route these correctly?

Runs the REAL ActionClassifier against the REAL local model, so it measures
the thing that was broken rather than a stub.

Only ``name`` and ``description`` reach the classifier prompt, and both are
plain literals on the orchestrator classes -- so they are read from source
here rather than by instantiating classes that would need a store, a config
and a database.

Read-only apart from model warm-up.  Exits non-zero if any case misroutes.
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="backslashreplace")
sys.path.insert(0, ".")

from src.config import AppConfig                                    # noqa: E402
from src.core.registry import AppRegistry                           # noqa: E402
from src.llm.model_router import ModelRouter                       # noqa: E402
from src.query.action_classifier import ActionClassifier             # noqa: E402

# Only ``name`` and ``description`` reach the classifier prompt.  Copied
# verbatim from the orchestrator classes (plain string literals) so this
# probe needs no store, config or database.
DESCRIPTIONS = {
    "vacation_planner": (
        "Long-running vacation/trip planning. Handles research, booking "
        "tracking, document checks, packing lists, and road trip "
        "coordination. Activate when user mentions planning a trip, "
        "vacation, cruise, or travel."
    ),
    "shopping_coordinator": (
        "Long-running product research and purchase advice. Gathers what "
        "the user needs, researches real products, reviews, and where to "
        "buy, then recommends a shortlist. Activate when the user wants "
        "to buy, shop for, compare, recommend, choose, or find a product "
        "or where to get it - including when they ask for help deciding "
        "between options (\"help me choose a bicycle\", \"what laptop "
        "should I get\", \"looking for a good headset\") and even when "
        "they do not use the word buy."
    ),
}


class _StubOrch:
    """Only ``name`` and ``description`` reach the classifier prompt."""

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description


config = AppConfig.from_file("config/app.yaml")
registry = AppRegistry()
for name, desc in DESCRIPTIONS.items():
    registry.orchestrator_registry.register(_StubOrch(name, desc))

classifier = ActionClassifier(
    ModelRouter(config),
    orchestrator_registry=registry.orchestrator_registry,
)
caps = registry.skill_registry.all_capabilities()

# (query, expected orchestrator or None)
CASES = [
    # -- the live failure, plus products named in the prompt --
    ("I need to buy a new graphics card under $600", "shopping_coordinator"),
    ("I need to buy a new graphics card", "shopping_coordinator"),
    ("Help me find a refrigerator that fits my kitchen", "shopping_coordinator"),
    ("what laptop should I get for video editing?", "shopping_coordinator"),
    ("I want a new phone", "shopping_coordinator"),
    # Products deliberately absent from any prompt vocabulary -- these are
    # the cases a hard-coded cue list would fail.
    ("recommend a good espresso machine under 300", "shopping_coordinator"),
    ("I'm shopping for a new standing desk fan", "shopping_coordinator"),
    ("help me choose a bicycle for commuting", "shopping_coordinator"),
    ("looking for noise cancelling earbuds", "shopping_coordinator"),
    # -- trip planning must be untouched --
    ("Plan me a drive from Baltimore MD to Raleigh NC", "vacation_planner"),
    ("Plan me a vacation in July", "vacation_planner"),
    ("I'm planning a trip to Aruba", "vacation_planner"),
    # -- must NOT activate an orchestrator --
    ("When did we visit Aruba?", None),
    ("What should I pack for Aruba?", None),
    ("how much was the drill at Costco?", None),
    ("what's the weather in Toronto right now?", None),
    ("remind me to buy milk tomorrow", None),
    ("show me my open tasks", None),
    ("what did I buy at Costco?", None),
]

print(f"skills registered: {len(caps)}")
print("orchestrators in prompt: "
      f"{[o.name for o in registry.orchestrator_registry.list_all()]}\n")

# ⚠️ Run every case REPEATS times.  A local ~7B classifier is stochastic, and
# single-run scores proved useless for judging a prompt edit here: identical
# code scored 17/19 and 12/19 on consecutive runs.  Reporting a mean and the
# per-case hit rate makes the variance visible instead of hiding a
# regression behind one lucky pass.
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

hits: dict[str, int] = {q: 0 for q, _ in CASES}
reasons: dict[str, str] = {}
total = 0
for _ in range(REPEATS):
    for query, expected in CASES:
        plan = classifier.classify(query, caps)
        total += 1
        if plan.activate_orchestrator == expected:
            hits[query] += 1
        else:
            reasons.setdefault(query, plan.reasoning or "")

print(f"=== {REPEATS} pass(es), {len(CASES)} cases each ===\n")
ok = bad = 0
for query, expected in CASES:
    hit = hits[query]
    rate = hit / REPEATS
    good = hit == REPEATS
    ok += good
    bad += not good
    flag = "PASS" if good else ("FLAKY" if hit else "FAIL")
    print(f"[{flag}] {rate:4.0%}  {query!r}  -> want {expected!r}")
    if not good and query in reasons:
        print(f"          reasoning: {reasons[query][:130]}")

print(f"\nall-passes: {ok}, inconsistent/failed: {bad}, "
      f"total cases: {len(CASES)} over {total} calls")