"""Quality gates: does a candidate model answer as well as the home?

Plan Phase 5, TASK-042 (spec §8, stage 5).  A gate NEVER executes host
state itself — it takes an ``ask(model, prompt) -> reply`` callable, so
the optimizer CLI wires the real transport and tests wire a fake.

Verdicts:

* ``pass`` — replayed agreement ≥ the threshold (default 95%);
* ``fail`` — agreement below it; the entry is NEVER accepted (spec);
* ``none`` — nothing to replay (no logged prompts, no golden cases).
  Recorded honestly in the plan and the report; the compile stage then
  restricts that entry to same-or-higher-tier candidates on ``decision``
  steps only (spec §8.5).

Replay source: the ``CORA_TRACE_FILE`` JSONL with the opt-in
``CORA_TRACE_PROMPTS=1`` body capture (llm_trace).  Char counts alone
cannot be replayed, so with the default sink the verdict is ``none`` —
the conservative behavior the spec's §16 mandates.  Golden tool-call
cases are consulted from the repository when they exist; today none do,
which the report states rather than papers over.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

#: Replay budget per candidate (spec §8: "up to 30").
DEFAULT_LIMIT = 30
#: Agreement required to pass (spec §8: 95%).
DEFAULT_MIN_AGREEMENT = 0.95

_INTENT_RE = re.compile(r'"intent"\s*:\s*"([a-z_]+)"')


@dataclass(frozen=True)
class GateResult:
    profile: str
    candidate: str
    verdict: str                 # pass | fail | none
    agreement: float | None = None
    samples: int = 0
    detail: str = ""


def load_replay_prompts(
    trace_path: Path | str | None,
    *,
    label: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> list[str]:
    """Logged prompts eligible for replay, newest last, capped.

    Only records carrying the opt-in ``prompt`` body qualify; a sink
    with char counts produces an empty list, which the gates report as
    ``none`` rather than pretending to a comparison.
    """
    path = Path(trace_path) if trace_path else None
    if path is None or not path.exists():
        return []
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if label and label not in str(record.get("label") or ""):
            continue
        prompt = record.get("prompt")
        system = record.get("system")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        # llm_call inlines the system prompt into the user prompt for most
        # paths; replay the same combined shape so the model sees what it
        # saw live.
        if isinstance(system, str) and system.strip():
            prompt = f"{system}\n\n{prompt}"
        prompts.append(prompt)
    return prompts[-limit:]


def golden_tool_cases(profile: str) -> list[dict]:
    """Golden tool-call cases for *profile*, when the repo has any.

    Today: none exist (recon §1/§6) — returning ``[]`` is what makes the
    gate ``none`` for tool-using profiles, which is the spec's
    conservative default, not an omission.
    """
    del profile
    return []


def _intent_of(reply: str) -> str | None:
    match = _INTENT_RE.search(reply or "")
    return match.group(1) if match else None


def agreement_gate(
    ask: Callable[[str, str], str],
    *,
    profile: str,
    candidate: str,
    home: str,
    prompts: list[str],
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
) -> GateResult:
    """Replay *prompts* through candidate and home; compare intents.

    A sample counts only when BOTH models produced a parseable intent —
    an unparseable reply is disagreement (the candidate could not do the
    home's job under the same prompt), never silently dropped.
    """
    if not prompts:
        return GateResult(
            profile=profile, candidate=candidate, verdict="none",
            detail="no replayable prompts (enable CORA_TRACE_PROMPTS=1 "
                   "and chat a while, then re-run optimize)",
        )
    agreements = 0
    for prompt in prompts:
        try:
            home_intent = _intent_of(ask(home, prompt))
            candidate_intent = _intent_of(ask(candidate, prompt))
        except Exception as exc:  # noqa: BLE001 — a gate crash is a fail
            logger.warning("[gates] Replay failed for %s/%s: %s",
                           profile, candidate, exc)
            return GateResult(
                profile=profile, candidate=candidate, verdict="fail",
                samples=len(prompts), detail=f"replay crashed: {exc}",
            )
        if home_intent is not None and home_intent == candidate_intent:
            agreements += 1
    ratio = agreements / len(prompts)
    verdict = "pass" if ratio >= min_agreement else "fail"
    return GateResult(
        profile=profile, candidate=candidate, verdict=verdict,
        agreement=round(ratio, 3), samples=len(prompts),
        detail=f"{agreements}/{len(prompts)} intents agree "
               f"(need {min_agreement:.0%})",
    )


def gate_for(
    profile: str,
    candidate: str,
    home: str,
    *,
    uses_tools: bool,
    ask: Callable[[str, str], str] | None = None,
    trace_path: Path | str | None = None,
    replay_label: str | None = None,
) -> GateResult:
    """The gate entry point used by the optimizer's compile driver.

    Tool-using profiles look for golden cases (none exist today →
    ``none``); the analysis-style profile replays logged prompts when
    bodies were captured; everything else is ``none`` — honestly.
    """
    if uses_tools:
        cases = golden_tool_cases(profile)
        # Future: replay cases through ask(); the list is empty today, so
        # the verdict is the spec's conservative default.
        return GateResult(
            profile=profile, candidate=candidate, verdict="none",
            detail=(f"{len(cases)} golden tool-call cases found; replay not "
                    "implemented" if cases else
                    "no golden tool-call cases in the repository"),
        )
    if ask is None:
        return GateResult(
            profile=profile, candidate=candidate, verdict="none",
            detail="no replay transport provided",
        )
    prompts = load_replay_prompts(trace_path, label=replay_label)
    return agreement_gate(
        ask, profile=profile, candidate=candidate, home=home, prompts=prompts,
    )
