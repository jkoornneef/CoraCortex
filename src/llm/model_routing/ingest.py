"""Ingest profile lock (spec §11; plan REQ-005, TASK-026).

Text ingestion is locked to the ``analysis`` profile and image ingestion
to ``vision_ingest`` — enforced HERE in code, not by convention.  A new
ingest module must go through :func:`ingest_profile`; asking for anything
else raises, so a typo cannot quietly route ingest work through (say) the
synthesis model and burn interactive VRAM in the background.

Callers should pair the returned profile with the ingest call defaults:
``force='home'`` (skip accept-lists — background work must not borrow a
resident interactive model) and ``priority='background'`` (no prewarm,
no TurnContext accounting).
"""

from __future__ import annotations

from typing import Final

#: kind → locked profile.  The two vision branches are separate BY DESIGN
#: and must never cross in either direction (spec §6 firewall).
INGEST_PROFILES: Final[dict[str, str]] = {
    "text": "analysis",
    "image": "vision_ingest",
}

#: The call kwargs every ingest LLM call carries (spec §11).
INGEST_CALL_DEFAULTS: Final[dict[str, str]] = {
    "force": "home",
    "priority": "background",
}


def ingest_profile(kind: str) -> str:
    """Return the ONLY profile an ingest call of *kind* may request.

    Raises ``ValueError`` for anything outside :data:`INGEST_PROFILES` —
    including the chat-side ``vision`` profile, which is the firewall's
    whole point (a photo described during ingest must never land on the
    chat vision model, nor the reverse).
    """
    try:
        return INGEST_PROFILES[kind]
    except KeyError:
        raise ValueError(
            f"ingest kind {kind!r} is not locked to a profile; use one of "
            f"{sorted(INGEST_PROFILES)}"
        ) from None
