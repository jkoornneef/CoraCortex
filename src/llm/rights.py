"""Tool rights: the single authority for what a model may be offered.

The algebra, in one place, so no call site can reimplement it differently::

    rights = needs ∩ grants ∩ caps ∩ ¬escape_hatches

Why three inputs and not two.  ``grants`` is what the operator configured
and ``caps`` is what the model can actually do, but **nothing in the
codebase declared what it requires** before this module — the third input
was simply missing, which is why ``ingestion_plugins.json``'s ``tools.disallowed``
looked like a needs declaration while being denials-only and read by
nobody.

``needs`` as a hard ceiling
--------------------------
With no ``needs``, ``grants`` alone decides, so a config typo silently
conveys a capability the calling code was never written for.  Making
``needs`` a ceiling means the code always wins: config can *remove* a
tool, never introduce one.

The escape-hatch tier
---------------------
``run_command`` is not a bigger member of the same set — it is the whole
OS.  A set intersection over names cannot tell "this model may add two
to a total" from "this model may execute arbitrary shell", so hatches are
tracked as a distinct kind and are never satisfiable by a skill.  See
``notes/llm_model_refactor.md`` Part 9; there is deliberately no partial
``commands:`` allow-list.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

logger = logging.getLogger(__name__)

WILDCARD = "*"

#: Capabilities that are all-or-nothing rather than name-scoped.  A hatch
#: cannot be narrowed by listing programs, so it is granted whole or not
#: at all, and only ever by explicit configuration.
ESCAPE_HATCHES = frozenset({"run_command"})


def is_hatch(name: str) -> bool:
    """True when *name* is an escape hatch rather than a scoped capability."""
    return name in ESCAPE_HATCHES


@dataclass(frozen=True)
class RightsRequest:
    """The three inputs to the algebra.

    Parameters
    ----------
    needs:
        Tools the calling code requires.  ``None`` means "declares
        nothing", which is distinct from an empty tuple ("needs no
        tools").  ``None`` is treated as unconstrained so a caller that
        has not opted in is not silently stripped; pass an explicit
        collection to make code a hard ceiling.
    grants:
        Operator allow-list.  ``None`` = no allow-list; ``()`` = none;
        ``("*",)`` = every tool (minus ``denies``).
    denies:
        Operator deny-list.  Wins over ``grants`` in all cases.
    caps_allowed:
        Allow-list from resolved model capabilities.
    caps_tools:
        Whether the model supports tool calling at all.
    available:
        The tools that actually exist in the registry.  A need that is
        not here can never be satisfied, and saying so is the point of the
        diagnostics.
    """

    needs: Iterable[str] | None = None
    grants: Iterable[str] | None = None
    denies: Iterable[str] = ()
    caps_allowed: Iterable[str] | None = None
    caps_tools: bool = True
    available: Iterable[str] = ()


@dataclass(frozen=True)
class RightsResult:
    """Outcome of the algebra, plus why anything was dropped.

    ``denied_but_needed`` is the load-bearing field: it is what turns a
    silent capability reduction into something the user is told about.
    A skill that quietly stops working is far harder to diagnose than one
    that says which tool it could not get and why.
    """

    tools: tuple[str, ...] = ()
    #: needs satisfied by configuration — the genuinely requested set.
    granted: tuple[str, ...] = ()
    #: needs that survived every filter, i.e. the effective tool set.
    effective: tuple[str, ...] = ()
    #: needs dropped, each with a human-readable reason.
    denied_but_needed: tuple[tuple[str, str], ...] = ()
    #: hatches that were requested and not granted.
    denied_hatches: tuple[str, ...] = ()
    #: True when a need was dropped. Drives the caller-facing warning.
    degraded: bool = False


def _as_set(value: Iterable[str] | None) -> set[str] | None:
    """Normalise an allow-list.  ``None`` means "no allow-list"."""
    if value is None:
        return None
    result = set(value)
    # A wildcard is the explicit spelling of "everything", which is what
    # an absent allow-list already means — so it collapses onto the same
    # branch rather than becoming a literal tool named "*".
    if WILDCARD in result:
        return None
    # An empty allow-list means "nothing", which is NOT the same as absent.
    return result


def resolve_rights(request: RightsRequest) -> RightsResult:
    """Apply ``needs ∩ grants ∩ caps`` and explain every drop.

    This is the *only* function that decides a tool set.  Callers that
    filter on their own will drift from it, which is how the two
    policy-semantics inversions between the model layer and the plugin
    layer survived in the first place.
    """
    grants = _as_set(request.grants)
    # _as_set collapses a wildcard to None (same meaning as absent), so the
    # explicit-wildcard case is remembered here for the hatch check below.
    grants_wildcard = request.grants is not None and WILDCARD in set(request.grants)
    caps = _as_set(request.caps_allowed)
    denies = set(request.denies or ())
    available = set(request.available or ())

    def permitted(name: str) -> tuple[bool, str]:
        """Can *name* be granted at all, ignoring needs?"""
        # Deny-list is checked FIRST and applies to hatches too.  A hatch is
        # not exempt from configuration — only from *narrowing*.  Getting
        # this backwards would let ``allowed: []`` still hand out the whole
        # OS, which is precisely the class of inversion this module exists
        # to remove.
        if name in denies:
            return False, f"'{name}' is in tools.disallowed"
        if not request.caps_tools:
            # Applies to hatches too: a model that cannot call tools at all
            # cannot be handed one, hatch or not.
            return False, "the resolved model does not support tool calling"
        if is_hatch(name):
            # A hatch is never narrowed by a name intersection.  It is
            # admitted only by an absent or wildcard allow-list, and then
            # whole — there is deliberately no partial form.
            if available and name not in available:
                return False, f"'{name}' is not a registered capability"
            if grants is not None and not grants_wildcard:
                return False, (
                    f"'{name}' needs an explicit grant; the route's "
                    f"tools.allowed does not include it"
                )
            return True, ""
        if grants is not None and name not in grants:
            return False, f"'{name}' is not in the route's tools.allowed"
        if caps is not None and name not in caps:
            return False, f"'{name}' is not available on the resolved model"
        return True, ""

    # No declared needs: the operator's grants are the whole story.
    if request.needs is None:
        pool = sorted(available)
        selected = tuple(n for n in pool if permitted(n)[0])
        return RightsResult(tools=selected, granted=selected, effective=selected)

    needs = list(request.needs)
    granted: list[str] = []
    effective: list[str] = []
    dropped: list[tuple[str, str]] = []
    denied_hatches: list[str] = []

    for name in needs:
        ok, why = permitted(name)
        if not ok:
            dropped.append((name, why))
            if is_hatch(name):
                denied_hatches.append(name)
            continue
        if available and name not in available:
            dropped.append((name, f"'{name}' is not a registered capability"))
            continue
        granted.append(name)
        effective.append(name)

    result = RightsResult(
        tools=tuple(granted),
        granted=tuple(granted),
        effective=tuple(effective),
        denied_but_needed=tuple(dropped),
        denied_hatches=tuple(denied_hatches),
        degraded=bool(dropped),
    )
    if dropped:
        # Warn even when nobody reads the return value: silent degradation
        # is the root cause of most dead code in this codebase.
        for name, why in dropped:
            logger.warning(
                "Right '%s' denied despite being required: %s", name, why,
            )
    return result


__all__ = [
    "ESCAPE_HATCHES",
    "RightsRequest",
    "RightsResult",
    "WILDCARD",
    "is_hatch",
    "resolve_rights",
]