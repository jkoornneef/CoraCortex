"""
Optional image enrichment — LLM describe and OCR — shared by every source.

Three layers resolve the effective options for an image (most specific
wins, keys that are absent are inherited)::

    global  (app.yaml  ingestion.images)
      < source   (microsoft_graph.onedrive / google_workspace.drive)
        < collection (ingestion_plugins.json photo_album)

So the user's case — *"describe on for the photo album, but not for loose
files"* — is just ``global.describe=False`` + ``photo_album.describe_images=True``.

Everything runs through the shared vision call in :func:`describe_image`,
which honours the LLM resource lock (descriptions pause while the user is
chatting) and the plugin's ``model_requirements.vision`` tool-policy gate.

The options above decide *whether* to enrich, never *which model*.  The model
is the ``models.vision_ingest`` profile, so a background describe and an
interactive chat question about the same image are answered by two different
models on purpose: ingest runs constantly and wants a small, fast one.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Proven prompt from L:/PhotoProcess/describe_images.py — used by the photo
# album and by any source that does not supply its own vision_prompt.
DEFAULT_VISION_PROMPT = """\
Describe this photograph in detail for use in a personal \
photo-search system.

The description should make the photograph searchable by concepts, \
objects, places, activities, people, events, and visual characteristics.

Include, when applicable:

- Main subject and important objects
- Mountains, landscapes, buildings, beaches, water, snow, forests, etc.
- Vehicles, boats, airplanes, and identifiable aircraft
- Signs, logos, and other visible text
- Activities taking place
- Recognizable landmarks or locations
- Weather, season, and general environment
- Colors or distinctive visual characteristics
- Types of animals
- Types of vehicles or aircraft when reasonably identifiable
- Any other distinctive details that would help someone find this photo

If text is visible in the photograph, transcribe it.

Do not invent information that cannot reasonably be determined from \
the image. If a location, person, aircraft, or other object is uncertain, \
describe it as uncertain rather than guessing.

Write a concise but reasonably detailed natural-language description. \
Do not use JSON or markdown headings.\
"""

# OCR is not a separate engine — it is the vision model asked to transcribe.
OCR_PROMPT = """\
Transcribe every piece of text visible in this image exactly as written, \
preserving line breaks and reading order. Output only the transcribed \
text, nothing else. If there is no text in the image, reply with exactly: \
NONE
"""

_SCOPE_KEYS = (
    "describe",
    "ocr",
    "vision_prompt",
    "scope",
)


@dataclass(frozen=True)
class ImageEnrichOptions:
    """Resolved describe/OCR settings for one ingest scope.

    Holds *whether* to enrich, never *which model*.  The model is the
    ``models.vision_ingest`` profile, resolved by the router like every other
    LLM call.  ``vision_provider``/``vision_model`` used to live here and
    looked like they chose the ingest model, but on the wired path the route
    was hardcoded to ``vision`` and they were read only by an unwired
    ``ChatAgent`` fallback — so an operator could set them and watch nothing
    change.  See :func:`describe_image`.
    """

    describe: bool = False
    ocr: bool = False
    vision_prompt: str = ""
    scope: str = ""

    @property
    def enabled(self) -> bool:
        """True when at least one enrichment pass is switched on."""
        return self.describe or self.ocr

    @classmethod
    def from_image_config(cls, cfg: Any, scope: str = "") -> "ImageEnrichOptions":
        """Build from an ``app.yaml`` ``ingestion.images`` block."""
        if cfg is None:
            return cls(scope=scope)
        return cls(
            describe=bool(getattr(cfg, "describe", False)),
            ocr=bool(getattr(cfg, "ocr", False)),
            vision_prompt=getattr(cfg, "vision_prompt", "") or "",
            scope=scope,
        )

    def merged_with(self, scope: dict[str, Any]) -> "ImageEnrichOptions":
        """Return a copy with *scope* overrides applied.

        Only keys present in *scope* with a non-``None`` value win — that
        is the per-scope override rule (collection > source > global).
        """
        overrides = {
            key: scope[key]
            for key in _SCOPE_KEYS
            if key in scope and scope[key] is not None
        }
        if not overrides:
            return self
        data = asdict(self)
        data.update(overrides)
        return ImageEnrichOptions(**data)

    def as_scope_dict(self) -> dict[str, Any]:
        """The settable keys — handy for building override layers."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def describe_vision_routing(config) -> list[str]:
    """Describe which vision profile each path uses, one line per path.

    There are two vision PROFILES and they are selected by context, not by
    which config block you edited:

    - **Ingest** (``models.vision_ingest``) serves :func:`describe_image` —
      photo albums, loose files, and email attachments.  It goes through the
      router like any other LLM call.
    - **Chat** (``models.vision``) serves a *query* that mentions an image
      ("look at this photo").

    This docstring previously claimed ingest "applies vision_provider /
    vision_model directly — it builds a ChatAgent and never goes through the
    model router."  That stopped being true when :func:`describe_image` was
    rerouted through ``llm_call``, and the stale text outlived the code: the
    ingest path had been running on the CHAT route, so the model an operator
    configured under ``ingestion.images`` was never used.  The split into two
    profiles is what makes the choice visible and configurable again.

    Surfacing both at startup removes the "I configured vision and nothing
    changed" confusion — in either direction.

    Returns plain strings rather than logging directly so the summary is
    unit-testable without importing the application entry point (which
    reconfigures logging and starts schedulers on import).
    """
    images = getattr(config, "image_ingest", None)
    if images is None:
        return []

    routes = getattr(config, "model_routes", None) or {}
    ingest_route = routes.get("vision_ingest")
    if ingest_route is not None:
        tier = getattr(ingest_route.tier, "value", ingest_route.tier)
        lines = [
            "Vision routing — INGEST (describe/OCR of ingested images): "
            f"profile=vision_ingest provider={ingest_route.provider} "
            f"model={ingest_route.model} tier={tier} "
            f"| describe={images.describe} ocr={images.ocr}"
        ]
    else:
        lines = [
            "Vision routing — INGEST: no models.vision_ingest profile "
            "configured (ingest vision calls will fail)"
        ]

    route = routes.get("vision")
    if route is not None:
        tier = getattr(route.tier, "value", route.tier)
        lines.append(
            "Vision routing — CHAT (queries mentioning an image): "
            f"profile=vision provider={route.provider} "
            f"model={route.model} tier={tier}"
        )
    else:
        lines.append(
            "Vision routing — CHAT: no models.vision route configured"
        )

    attachments = getattr(config, "email_attachments", None)
    if attachments is not None and getattr(attachments, "enabled", False):
        image_cfg = getattr(attachments, "images", None)
        if image_cfg is not None:
            # Shares the ingest profile — same code path, same model.  The
            # line is still worth printing because the FLAGS are separate, and
            # a silent no-op here is the usual reason an attachment photo was
            # never described.
            lines.append(
                "Vision routing — EMAIL ATTACHMENTS: profile=vision_ingest "
                f"(shared with ingest) "
                f"| describe_photos={image_cfg.describe_photos} "
                f"ocr={image_cfg.ocr}"
            )
    return lines


class ImageEnrichmentMixin:
    """Shared describe/OCR plumbing for plugins that can enrich images.

    Provides ``set_resource_lock`` / ``set_enrich_options`` / ``set_model_router``
    / ``set_subagents`` plus the slots every enrichment call reads from.

    ``set_subagents`` is optional.  With it, enrichment becomes a ``NEW``
    subagent: a named relation with fresh state, rather than an unnamed
    one-shot completion.  Without it the mixin still works exactly as
    before via :func:`_call_via_llm_call` — ingestion plugins must not
    break merely because the app was wired without a subagent runner.
    """

    enrich_options: ImageEnrichOptions = ImageEnrichOptions()
    _resource_lock: Any = None
    # Injected by main.py at startup.  When set, vision calls go through
    # llm_call (capability resolver + checks + time awareness); when None
    # they fall back to a direct ChatAgent.
    _model_router: Any = None
    _capability_resolver: Any = None
    # Optional SubagentRunner.  See set_subagents.
    _subagents: Any = None

    def set_resource_lock(self, lock: Any) -> None:
        """Inject the LLM resource lock (called by main.py at startup)."""
        self._resource_lock = lock

    def set_enrich_options(self, options: ImageEnrichOptions) -> None:
        """Install the resolved per-scope options (main.py at startup)."""
        self.enrich_options = options

    def set_model_router(self, model_router: Any, capability_resolver: Any = None) -> None:
        """Inject the model router so vision calls use the shared LLM path."""
        self._model_router = model_router
        self._capability_resolver = capability_resolver

    def set_subagents(self, subagents: Any) -> None:
        """Inject the subagent runner (optional).

        Enrichment is relation ``NEW``: it is not part of any user's turn, it
        must not advance a conversation's clock, and it gets its own skill
        routing so a long ingest cannot exhaust an interactive session's
        skill TTL.  It also gets no memory writer — a description of an
        untrusted third-party image must never be able to write durable
        state, which is why the runner is called without one.
        """
        self._subagents = subagents


# ---------------------------------------------------------------------------
# The single vision call
# ---------------------------------------------------------------------------

def _call_via_subagent(
    prompt: str,
    attachment: dict,
    *,
    subagents: Any,
    label: str = "image-enrich",
) -> str | None:
    """Vision call as a ``NEW`` subagent.

    Preferred over :func:`_call_via_llm_call` once a runner is available,
    because the relation is then explicit rather than implied by a set of
    ``None`` fields.  Behaviourally identical for enrichment — fresh state,
    no tools, no history, no memory writes — but it is one call shape
    instead of two, so the "what state does this see?" question has a
    single answer to point at.
    """
    from src.conversation.subagent import Relation

    result = subagents.run(
        prompt,
        relation=Relation.NEW,
        route_name="vision_ingest",
        vision=True,
        # Enrichment must never be handed the agent toolset: it runs over
        # untrusted third-party images (email attachments, Drive files).
        tools=[],
        attachments=[attachment],
        label=label,
    )
    return (result.text or "").strip() or None


def _call_via_llm_call(
    prompt: str,
    attachment: dict,
    *,
    model_router: Any,
    capability_resolver: Any = None,
) -> str | None:
    """Vision call routed through the shared LLM entry point.

    Enrichment is a plain one-shot completion: no tools, no history, no
    conversation state.  ``vision=True`` is what the request declares; the
    model itself comes from the ``vision_ingest`` profile.

    ``vision_ingest`` and not ``vision``: this runs continuously in the
    background over untrusted third-party images, so it wants a small, fast
    model rather than the strong, slow one interactive chat can afford.
    """
    from src.llm.llm_call import llm_call
    from src.llm.modality import LLMPermissionRequest

    request = LLMPermissionRequest(
        model_category="vision_ingest",
        vision=True,
        # Enrichment must never be handed the agent toolset: it runs over
        # untrusted third-party images (email attachments, Drive files).
        requested_tools=[],
    )
    response, _history = llm_call(
        request,
        prompt=prompt,
        attachments=[attachment],
        model_router=model_router,
        capability_resolver=capability_resolver,
    )
    return (response or "").strip() or None


def describe_image(
    image: bytes | str | Path,
    prompt: str,
    *,
    options: ImageEnrichOptions,
    lock: Any = None,
    task_id: str = "",
    vision_allowed: bool = True,
    model_router: Any = None,
    capability_resolver: Any = None,
    subagents: Any = None,
) -> str | None:
    """Call the vision model on *image* and return its text (or ``None``).

    *image* may be raw bytes (cloud payloads) or a path (local files).

    Gates, in order: ``vision_allowed`` (the plugin's
    ``model_requirements.vision``), then the shared resource lock
    (descriptions pause while the user is chatting, timeout 300 s).

    The call always goes through a governed path — :func:`_call_via_subagent`
    or :func:`_call_via_llm_call` — so it gets the capability resolver,
    capability checks, and time awareness.  With neither ``subagents`` nor
    ``model_router`` supplied there is **no** call: a raw ``ChatAgent`` built
    from an ``ImageEnrichOptions`` model used to sit here as a fallback, and
    because it bypassed every check above it was a second vision path whose
    only policy was the boolean ``vision_allowed``.  It was removed with the
    ``vision_provider``/``vision_model`` fields it read; the model now comes
    from the ``vision_ingest`` profile and nowhere else.

    ``subagents`` takes priority over ``model_router`` when both are given:
    a ``NEW`` subagent is the named form of the same call, and preferring it
    means there is one code path in production instead of two that differ
    only in which state fields they happen to set.
    """
    if not vision_allowed:
        logger.debug(
            "model_requirements.vision=false — skipping %s for %s",
            "OCR" if task_id.startswith("ocr:") else "describe",
            task_id or "image",
        )
        return None

    try:
        image_b64 = _to_base64(image)
        attachment = {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
        }

        def _call() -> str | None:
            # Preferred: an explicit NEW subagent.  Falls back to the bare
            # llm_call shape when no runner was injected, so an unwired
            # plugin behaves exactly as it did before.
            if subagents is not None:
                return _call_via_subagent(
                    prompt,
                    attachment,
                    subagents=subagents,
                    label=task_id or "image-enrich",
                )
            if model_router is not None:
                return _call_via_llm_call(
                    prompt,
                    attachment,
                    model_router=model_router,
                    capability_resolver=capability_resolver,
                )
            # No router and no subagent.  There used to be a third path here
            # that built a raw ChatAgent from options.vision_provider/
            # vision_model — but that bypassed capability checking, the tool
            # policy, and time awareness entirely, so it was a second vision
            # path whose only policy was the boolean ``vision_allowed``.  It
            # is gone: there is one way to call a model, and a caller that has
            # not been wired gets no vision call rather than an ungoverned one.
            logger.warning(
                "Vision enrichment for %s skipped — no model_router or subagent "
                "runner was supplied, so there is no governed way to call a "
                "model.  Wire the router into the ingest plugin (see "
                "generic_processor.set_image_enrichment) rather than restoring "
                "the direct ChatAgent path.",
                task_id or "image",
            )
            return None

        if lock is not None and getattr(lock, "config", None) is not None:
            if lock.config.enabled:
                if not lock.acquire(task_id=task_id or "vision", timeout=300):
                    logger.warning(
                        "Timed out waiting for LLM resource for %s",
                        task_id or "image",
                    )
                    return None
                try:
                    return _call()
                finally:
                    lock.release(task_id=task_id or "vision")

        return _call()

    except Exception as exc:
        logger.error("Vision call failed for %s: %s", task_id or "image", exc)
        return None


def enrich_image_markdown(
    content: str,
    image: bytes | str | Path,
    *,
    options: ImageEnrichOptions,
    lock: Any = None,
    file_name: str = "",
    context: str = "",
    vision_allowed: bool = True,
    model_router: Any = None,
    capability_resolver: Any = None,
    subagents: Any = None,
) -> str:
    """Append describe/OCR sections to *content* (usually EXIF markdown).

    Returns *content* unchanged when enrichment is off or produces
    nothing, so a failed LLM call never costs the file its EXIF entry.
    """
    if not options.enabled:
        return content

    label = file_name or "image"
    sections: list[tuple[str, str]] = []

    if options.describe:
        prompt = augment_vision_prompt(
            options.vision_prompt or DEFAULT_VISION_PROMPT, label, context
        )
        description = describe_image(
            image,
            prompt,
            options=options,
            lock=lock,
            task_id=f"describe:{label}",
            vision_allowed=vision_allowed,
            model_router=model_router,
            capability_resolver=capability_resolver,
            subagents=subagents,
        )
        if description:
            sections.append(("Description", description))

    if options.ocr:
        prompt = augment_vision_prompt(OCR_PROMPT, label, context)
        text = describe_image(
            image,
            prompt,
            options=options,
            lock=lock,
            task_id=f"ocr:{label}",
            vision_allowed=vision_allowed,
            model_router=model_router,
            capability_resolver=capability_resolver,
            subagents=subagents,
        )
        if text and text.strip() and text.strip().upper() != "NONE":
            sections.append(("Text in image (OCR)", text))

    if not sections:
        return content

    extra = "\n\n".join(f"## {title}\n\n{body}" for title, body in sections)
    return f"{content.rstrip()}\n\n{extra}\n"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def augment_vision_prompt(base: str, file_name: str, context: str) -> str:
    """Filename/context hints — the model may use them but must not invent."""
    parts = [base]
    if context:
        parts.append(
            f"\n\n### CONTEXT INFORMATION:\n{context}\n\n"
            "This context applies to the following image and is "
            "verified factual and may be referred to:"
        )
    if file_name:
        parts.append(f"\n\nThe original filename is: {file_name}")
    parts.append(
        "\nThe filename and/or file path may contain useful context "
        "(trip, location, event, date), but do not assume that "
        "information is true unless the image supports it."
    )
    return "".join(parts)


def _to_base64(image: bytes | str | Path) -> str:
    """Base64-encode raw bytes or a local file."""
    data = image if isinstance(image, (bytes, bytearray)) else Path(image).read_bytes()
    return base64.b64encode(bytes(data)).decode("utf-8")
