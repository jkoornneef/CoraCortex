"""Match a route's exits to the imported exit database, and shortlist stops.

This is step 4: the join between *where the route goes* (routing) and *what is
beside it* (the imported exit store).

The hard part is not "look up exit 27" — it is deciding **which state's exit 27**.
Measured on the real dataset: on I-95, **36% of exit numbers appear in more than
one state** and exit 7 alone exists in **ten** of them.  A route step carries a
highway reference and an exit number but *no state*, so "I-95 exit 27" is
genuinely ambiguous.  Returning all six candidates is not a shortlist; it is a
confusion.

How the state is resolved
-------------------------
Two facts from the real data make it tractable:

1. **Within one state's stretch of a highway, exit numbers ascend
   monotonically** — verified across all 15 I-95 states.  A route's own exit
   steps are therefore also near-ascending within each state it passes through.
2. **Each state occupies a distinct slice of the number space** — New York
   I-95 runs 1–22, Georgia 1–109, Florida 1–380, Virginia 4–177.  A run of
   consecutive high numbers is therefore strong evidence of a specific state.

So: score every (highway, state) the route touches by how well its stored
exit-number sequence explains the route's observed sequence, and take the best.
The score favours states that **contain** the observed numbers and whose range
**fits** them, penalising states that would require a wild jump.

This is inference from structure, not a lookup.  When the best score is poor or
ambiguous, the result says so rather than guessing — a wrong state produces a
confidently wrong shortlist of restaurants, which is worse than none.

No coordinates are involved, because the source publishes none: an exit's
places are recorded by *distance from the exit*, not latitude and longitude.
Geocoding happens later, only for the handful of places actually shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from src.llm.exits import Exit, ExitPlace, ExitStore, get_store, normalise_exit_number

_LEADING_INT_RE = re.compile(r"^(\d+)")


def _lead_number(exit_number: str) -> int | None:
    """The leading integer of an exit number, or ``None`` if it has none.

    ``"84A"`` -> 84, ``"1B-C"`` -> 1, ``"EXIT"`` -> None.  Only the integer part
    is comparable across states; suffixes are local conventions.
    """
    m = _LEADING_INT_RE.match((exit_number or "").strip())
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchedExit:
    """One route exit step resolved to a stored exit, or left unresolved.

    Carries both halves — the route's view (number, position along the route)
    and the store's view (state, cross streets, places) — because the planner
    needs the offset to place the exit in a day's driving and the state to know
    the exit is the right one.
    """

    exit: Exit
    #: The exit number as the route reported it.
    route_exit_number: str
    #: Seconds from the start of the route at which the exit occurs.
    offset_s: float
    #: The highway reference from the route step, already formatted (e.g. "I-95").
    road_label: str = ""
    #: The route step's own label, for display when richer than ours.
    route_label: str = ""

    @property
    def label(self) -> str:
        return f"{self.exit.label()} ({self.exit.state})"

    @property
    def url(self) -> str:
        """The source page for this exit, for a human to check."""
        return self.exit.url

    def places_in(self, category: str = "") -> tuple[ExitPlace, ...]:
        if category:
            return tuple(p for p in self.exit.places if p.category == category)
        return self.exit.places


@dataclass(frozen=True)
class ShortlistPlace:
    """A place offered to the planner, with the reason it was offered."""

    place: ExitPlace
    exit: Exit
    #: Why this place is here: "worth the stop", "at the exit", or "nearby".
    reason: str

    @property
    def name(self) -> str:
        return self.place.name

    @property
    def url(self) -> str:
        # The place's own URL if the source gave one; otherwise the exit page
        # it was found on, which is always better than nothing.
        return self.place.url or self.exit.url

    @property
    def exit_label(self) -> str:
        return f"{self.exit.label()} ({self.exit.state})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.place.name,
            "category": self.place.category,
            "subtype": self.place.subtype,
            "distance_mi": self.place.distance_mi,
            "at_exit": self.place.at_exit,
            "reason": self.reason,
            "exit": self.exit_label,
            "exit_url": self.exit.url,
            "url": self.url,
        }


@dataclass
class ExitMatchResult:
    """The outcome of matching one route's exits.

    ``unresolved`` holds route exits that no stored exit explained.  They are
    reported rather than dropped so a caller can say "I found fuel at exit 27
    but I don't know which exit 27 that is" instead of quietly offering the
    wrong one.
    """

    matched: list[MatchedExit] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    #: The state chosen for each highway, e.g. {"i-95": "Georgia"}.
    states_chosen: dict[str, str] = field(default_factory=dict)
    #: How confident the state choice was, 0..1.  Low means "treat as a guess".
    confidence: float = 0.0
    #: Corridors the route uses that have no imported data yet.
    missing_corridors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.matched)

    def places_near(
        self,
        start_s: float,
        end_s: float,
        *,
        categories: Sequence[str] = ("gas", "food"),
        per_exit: int = 3,
    ) -> list[ShortlistPlace]:
        """Shortlist stops between two points on the route.

        This is the query the planner actually issues: "between here and here,
        what should I stop for?"  Exits are considered in route order and each
        contributes up to *per_exit* places, so one dense urban interchange
        cannot crowd out the rest of the drive.
        """
        wanted = set(categories)
        out: list[ShortlistPlace] = []
        for matched in self.matched:
            if not (start_s <= matched.offset_s <= end_s):
                continue
            for place in matched.exit.places:
                if wanted and place.category not in wanted:
                    continue
                out.append(ShortlistPlace(
                    place=place,
                    exit=matched.exit,
                    reason=(
                        "worth the stop" if place.editorial
                        else "at the exit" if place.at_exit
                        else "nearby"
                    ),
                ))
                if per_exit and sum(
                    1 for o in out
                    if o.exit.key == matched.exit.key and o.place.category == place.category
                ) >= per_exit:
                    break
        return out


# ---------------------------------------------------------------------------
# State resolution
# ---------------------------------------------------------------------------

def _score_state(
    observed: Sequence[int],
    candidate_numbers: Sequence[int],
) -> float:
    """How well one state's exit sequence explains the route's.

    The score rewards **coverage** (how many observed numbers the state
    actually has) and **fit** (how tightly the observed range sits inside the
    state's range).  A state that contains every observed number but spans the
    whole country scores below one that contains them all in a tight band,
    because the tighter band is the better explanation.
    """
    if not observed or not candidate_numbers:
        return 0.0

    available = set(candidate_numbers)
    hits = sum(1 for n in observed if n in available)
    coverage = hits / len(observed)
    if coverage == 0.0:
        return 0.0

    # Fit: the state's span should not be wildly larger than what we saw.
    state_span = max(candidate_numbers) - min(candidate_numbers) or 1
    observed_span = max(observed) - min(observed) or 1
    span_ratio = min(observed_span, state_span) / max(observed_span, state_span)

    # Density: a state with many exits covering the observed numbers is a better
    # explanation than one with three.
    density = min(1.0, len(available) / max(4, len(observed)))

    return 0.6 * coverage + 0.25 * span_ratio + 0.15 * density


def resolve_states(
    store: ExitStore,
    route_steps: Iterable[Any],
) -> tuple[dict[str, str], float, list[str]]:
    """Choose a state per highway from the route's exit steps.

    Returns ``(states, confidence, missing_corridors)``.  *confidence* is the
    winning score normalised to 0..1; below roughly 0.5 the caller should treat
    the state as a guess and say so.
    """
    from src.llm.exits import corridors_for_route

    steps = list(route_steps or ())
    # Observed exit numbers, grouped by highway, in route order.
    observed_by_highway: dict[str, list[int]] = {}
    for step in steps:
        if not getattr(step, "is_exit", False):
            continue
        road = getattr(step, "ref", "") or ""
        number = _lead_number(getattr(step, "exits", "") or "")
        if number is None:
            continue
        from src.llm.exits import normalise_highway
        for segment in str(road).split(";"):
            canonical = normalise_highway(segment)
            if canonical:
                observed_by_highway.setdefault(canonical, []).append(number)

    states: dict[str, str] = {}
    missing: list[str] = []
    best_scores: list[float] = []

    for highway, observed in observed_by_highway.items():
        if not store.have_corridor(highway):
            missing.append(highway)
            continue
        # Candidate numbers per state for this corridor.
        per_state: dict[str, list[int]] = {}
        for candidate in store.find_corridor(highway):
            number = _lead_number(candidate.exit_number)
            if number is not None:
                per_state.setdefault(candidate.state, []).append(number)
        if not per_state:
            missing.append(highway)
            continue

        scored = sorted(
            ((_score_state(observed, nums), state)
             for state, nums in per_state.items()),
            key=lambda pair: (-pair[0], pair[1]),
        )
        top_score, top_state = scored[0]
        # A tie between two states means the evidence genuinely does not
        # separate them; taking the alphabetically-first would be a coin flip
        # dressed as a decision.
        if len(scored) > 1 and abs(scored[0][0] - scored[1][0]) < 0.02:
            states[highway] = ""
            best_scores.append(0.0)
        else:
            states[highway] = top_state
            best_scores.append(top_score)

    confidence = (sum(best_scores) / len(best_scores)) if best_scores else 0.0
    return states, confidence, missing


# ---------------------------------------------------------------------------
# Matching a route
# ---------------------------------------------------------------------------

def match_exits_for_route(
    route: Any,
    *,
    store: ExitStore | None = None,
) -> ExitMatchResult:
    """Resolve a route's exit steps against the imported exit database.

    *route* is anything with ``steps``, ``exits()`` and an offset timeline —
    in practice a :class:`~src.llm.routing.Route`.  Passed loosely so a test can
    supply a stand-in without constructing a full route.

    Returns an :class:`ExitMatchResult`.  Exits with no imported data, or whose
    state could not be decided, land in ``unresolved`` rather than being
    silently dropped or, worse, matched to the wrong state.
    """
    store = store or get_store()
    steps = list(getattr(route, "steps", ()) or ())
    result = ExitMatchResult()

    states, confidence, missing = resolve_states(store, steps)
    result.states_chosen = {h: s for h, s in states.items() if s}
    result.confidence = confidence
    result.missing_corridors = missing

    # Group this route's exit steps by the highway each belongs to, so each is
    # looked up in the state chosen for that highway.
    by_highway: dict[str, list[tuple[Any, str, int | None]]] = {}
    for step in steps:
        if not getattr(step, "is_exit", False):
            continue
        from src.llm.exits import normalise_highway
        road = getattr(step, "ref", "") or ""
        canonical = next(
            (normalise_highway(s) for s in str(road).split(";")
             if normalise_highway(s)),
            "",
        )
        number = normalise_exit_number(getattr(step, "exits", "") or "")
        lead = _lead_number(number)
        by_highway.setdefault(canonical, []).append((step, number, lead))

    for highway, entries in by_highway.items():
        state = states.get(highway, "")
        # Every distinct exit number this highway contributed.
        numbers = sorted({n for _, _, n in entries if n})
        if not numbers:
            for step, number, _ in entries:
                result.unresolved.append({
                    "exit_number": number or "(none)",
                    "highway": highway or "(unknown)",
                    "reason": "exit step carried no exit number",
                })
            continue

        found = store.exits_by_number(highway, numbers, state=state) if state else []
        by_key = {(e.state.casefold(), e.exit_number): e for e in found}

        chosen_state = state
        if not chosen_state:
            # Ambiguous state: fall back to matching by number alone and let
            # every candidate through as unresolved-but-present.
            found_any = store.exits_by_number(highway, numbers)
            for exit_ in found_any:
                by_key.setdefault(
                    (exit_.state.casefold(), exit_.exit_number), exit_
                )

        for step, number, _ in entries:
            offset_s = float(getattr(step, "cum_duration_s", 0.0) or 0.0)
            road_label = _road_label(getattr(step, "ref", "") or "")
            route_label = ""
            try:
                route_label = step.exit_label()
            except Exception:
                route_label = ""

            if not chosen_state:
                result.unresolved.append({
                    "exit_number": number,
                    "highway": road_label or highway,
                    "reason": (
                        "could not decide which state this exit is in; "
                        "the number exists on several"
                    ),
                    "candidate_states": sorted({
                        e.state for e in found
                    })[:6],
                })
                continue

            exit_ = by_key.get((chosen_state.casefold(), number))
            if exit_ is None:
                result.unresolved.append({
                    "exit_number": number,
                    "highway": road_label or highway,
                    "state": chosen_state,
                    "reason": f"no {chosen_state} exit {number} in the imported data",
                })
                continue

            result.matched.append(MatchedExit(
                exit=exit_,
                route_exit_number=number,
                offset_s=offset_s,
                road_label=road_label,
                route_label=route_label,
            ))

    # Present in route order.
    result.matched.sort(key=lambda m: m.offset_s)
    return result


def _road_label(ref: str) -> str:
    """``"I 95"`` -> ``"I-95"``.  Delegates to routing's formatter."""
    try:
        from src.llm.routing import _format_road_ref
        return _format_road_ref(ref)
    except Exception:
        return ref.strip()