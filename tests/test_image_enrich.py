"""Tests for image enrichment (describe/OCR) and per-scope option resolution.

Scope rule under test: **collection > source > global** — an absent key
inherits, a present key wins (photo_album ``describe: true`` beats a
global ``describe: false``, a source can still opt out).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.config import AppConfig
from src.ingestion import image_enrich
from src.ingestion.image_enrich import (
    ImageEnrichmentMixin,
    ImageEnrichOptions,
    augment_vision_prompt,
    describe_image,
    enrich_image_markdown,
)


# ---------------------------------------------------------------------------
# Option resolution
# ---------------------------------------------------------------------------

def test_defaults_are_off():
    opts = ImageEnrichOptions()
    assert opts.describe is False
    assert opts.ocr is False
    assert opts.enabled is False


def test_collection_overrides_global():
    """photo_album describe: true beats a global describe: false."""
    global_opts = ImageEnrichOptions(describe=False, ocr=True)
    album = global_opts.merged_with({"describe": True, "scope": "photo_album"})

    assert album.describe is True
    assert album.ocr is True               # unset key inherits
    assert album.scope == "photo_album"


def test_source_can_opt_out_when_global_enabled():
    global_opts = ImageEnrichOptions(describe=True, ocr=True)
    source = global_opts.merged_with({"describe": False, "scope": "onedrive"})

    assert source.describe is False   # explicit False wins over global True
    assert source.ocr is True         # untouched key inherits


def test_none_scope_values_inherit():
    global_opts = ImageEnrichOptions(describe=True)
    merged = global_opts.merged_with({"describe": None, "ocr": None})
    assert merged is global_opts


def test_global_block_parsed_from_app_yaml(tmp_path):
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text(
        "ingestion:\n"
        "  images:\n"
        "    describe: true\n"
        "    ocr: true\n"
        '    vision_prompt: "bakllava"\n',
        encoding="utf-8",
    )
    config = AppConfig.from_file(str(cfg_file))
    opts = ImageEnrichOptions.from_image_config(config.image_ingest)

    assert opts.describe is True
    assert opts.ocr is True
    assert opts.vision_prompt == "bakllava"
    # No model: the describe call resolves the vision_ingest profile.
    assert not hasattr(opts, "vision_model")


def test_global_block_defaults_when_absent(tmp_path):
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text("app:\n  name: test\n", encoding="utf-8")
    config = AppConfig.from_file(str(cfg_file))

    assert config.image_ingest.describe is False
    assert ImageEnrichOptions.from_image_config(config.image_ingest).enabled is False


def test_per_source_overrides_parse_as_optional(tmp_path):
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text(
        "microsoft_graph:\n"
        "  onedrive:\n"
        "    describe_images: true\n"
        "google_workspace:\n"
        "  drive:\n"
        "    ocr_images: true\n",
        encoding="utf-8",
    )
    config = AppConfig.from_file(str(cfg_file))

    # Present key → parsed; absent key → None ("inherit the global")
    assert config.microsoft_graph.onedrive_describe_images is True
    assert config.microsoft_graph.onedrive_ocr_images is None
    assert config.google_workspace.drive_ocr_images is True
    assert config.google_workspace.drive_describe_images is None


# ---------------------------------------------------------------------------
# enrich_image_markdown
# ---------------------------------------------------------------------------

def test_enrichment_is_a_passthrough_when_disabled(monkeypatch):
    monkeypatch.setattr(
        image_enrich,
        "describe_image",
        lambda *a, **k: pytest.fail("must not call the vision model"),
    )
    assert enrich_image_markdown(
        "exif stuff", b"jpeg", options=ImageEnrichOptions()
    ) == "exif stuff"


def test_describe_section_is_appended(monkeypatch):
    monkeypatch.setattr(
        image_enrich, "describe_image", lambda *a, **k: "A sunny beach at noon"
    )
    out = enrich_image_markdown(
        "- camera: TestCam",
        b"jpeg",
        options=ImageEnrichOptions(describe=True),
        file_name="beach.jpg",
    )

    assert out.startswith("- camera: TestCam")
    assert "## Description" in out
    assert "A sunny beach at noon" in out


def test_ocr_section_skipped_when_model_reports_no_text(monkeypatch):
    monkeypatch.setattr(image_enrich, "describe_image", lambda *a, **k: "NONE")
    out = enrich_image_markdown(
        "exif", b"jpeg", options=ImageEnrichOptions(ocr=True), file_name="x.jpg"
    )
    assert out == "exif"


def test_ocr_and_describe_are_separate_calls(monkeypatch):
    calls = []

    def fake(image, prompt, *, options, **kwargs):
        calls.append(prompt)
        return "desc" if len(calls) == 1 else "VISIBLE TEXT"

    monkeypatch.setattr(image_enrich, "describe_image", fake)
    out = enrich_image_markdown(
        "exif",
        b"jpeg",
        options=ImageEnrichOptions(describe=True, ocr=True),
        file_name="x.jpg",
    )

    assert len(calls) == 2
    assert "## Description" in out
    assert "## Text in image (OCR)" in out
    assert "VISIBLE TEXT" in out


def test_failed_enrichment_never_loses_the_exif_entry(monkeypatch):
    monkeypatch.setattr(image_enrich, "describe_image", lambda *a, **k: None)
    out = enrich_image_markdown(
        "exif stuff", b"jpeg", options=ImageEnrichOptions(describe=True, ocr=True)
    )
    assert out == "exif stuff"


def test_prompt_augmentation_carries_filename_and_context():
    prompt = augment_vision_prompt("BASE", "beach.jpg", "Aruba 2026")
    assert "BASE" in prompt
    assert "beach.jpg" in prompt
    assert "Aruba 2026" in prompt
    assert "do not assume" in prompt.lower()


# ---------------------------------------------------------------------------
# describe_image — gates and the resource lock
# ---------------------------------------------------------------------------

def _agent(monkeypatch, response=("a beach", None)):
    """A stub that intercepts ``llm_call`` and returns *response*.

    ``describe_image`` no longer builds a raw ``ChatAgent``: the call always
    goes through ``llm_call`` (or a subagent) so it inherits the capability
    resolver, the tool policy, and time awareness.  Tests stub that seam
    rather than the provider client.
    """
    calls: list = []

    def _fake_llm_call(request, **kwargs):
        calls.append(request)
        return response[0], None

    monkeypatch.setattr("src.llm.llm_call.llm_call", _fake_llm_call)
    return MagicMock(run=MagicMock(return_value=response), calls=calls)


def _lock(enabled=True, acquire_ok=True):
    lock = MagicMock()
    lock.config.enabled = enabled
    lock.acquire.return_value = acquire_ok
    return lock


def test_vision_policy_gate_blocks_the_call(monkeypatch):
    agent = _agent(monkeypatch)
    out = describe_image(
        b"jpeg",
        "prompt",
        options=ImageEnrichOptions(describe=True),
        vision_allowed=False,
        task_id="onedrive:x.jpg",
        model_router=MagicMock(),
    )
    assert out is None
    assert agent.run.call_count == 0


def test_describe_acquires_and_releases_the_resource_lock(monkeypatch):
    agent = _agent(monkeypatch, response=("  a beach  ", None))
    lock = _lock()

    out = describe_image(
        b"jpeg",
        "prompt",
        options=ImageEnrichOptions(describe=True),
        lock=lock,
        task_id="photo:x.jpg",
        model_router=MagicMock(),
    )

    assert out == "a beach"
    lock.acquire.assert_called_once()
    lock.release.assert_called_once()


def test_lock_timeout_skips_without_calling_the_llm(monkeypatch):
    agent = _agent(monkeypatch)
    lock = _lock(acquire_ok=False)

    out = describe_image(
        b"jpeg",
        "prompt",
        options=ImageEnrichOptions(describe=True),
        lock=lock,
        task_id="photo:x.jpg",
        model_router=MagicMock(),
    )

    assert out is None
    assert agent.run.call_count == 0
    lock.release.assert_not_called()


def test_disabled_lock_still_calls(monkeypatch):
    agent = _agent(monkeypatch)
    lock = _lock(enabled=False)

    out = describe_image(
        b"jpeg", "prompt", options=ImageEnrichOptions(describe=True), lock=lock,
        model_router=MagicMock(),
    )

    assert out == "a beach"
    lock.acquire.assert_not_called()


def test_llm_failure_returns_none(monkeypatch):
    def _boom(request, **kwargs):
        raise RuntimeError("ollama down")

    monkeypatch.setattr("src.llm.llm_call.llm_call", _boom)

    assert (
        describe_image(
            b"jpeg", "prompt", options=ImageEnrichOptions(describe=True),
            model_router=MagicMock(),
        )
        is None
    )


# ---------------------------------------------------------------------------
# photo album — collection scope wiring
# ---------------------------------------------------------------------------

def test_photo_album_scope_beats_global():
    from src.plugins.photos.plugin import PhotoAlbumPlugin

    plugin = PhotoAlbumPlugin({"describe_images": True, "source_type": "photo"})
    assert plugin.describe_images is True

    # Global says "no describe" but the album set it: the album's explicit
    # value survives, the unset keys (ocr) inherit.
    plugin.apply_global_defaults(
        ImageEnrichOptions(describe=False, ocr=True, vision_prompt="global")
    )
    assert plugin.describe_images is True
    assert plugin.ocr_images is True
    assert plugin.vision_prompt == "global"


def test_photo_album_inherits_global_when_key_absent():
    from src.plugins.photos.plugin import PhotoAlbumPlugin

    plugin = PhotoAlbumPlugin({"source_type": "photo"})
    assert plugin.describe_images is False

    plugin.apply_global_defaults(ImageEnrichOptions(describe=True))
    assert plugin.describe_images is True


def test_album_cannot_select_its_own_vision_model():
    """Regression guard: the per-album model override never worked.

    ``vision_provider`` / ``vision_model`` sat in this plugin's config for a
    long time and looked authoritative, but ``describe_image`` hardcoded the
    route to ``vision`` — so whatever an album set was ignored on the wired
    path.  They are gone.  A source that needs a different vision model gets
    its own PROFILE under ``models:``, which is the only knob that actually
    reaches the router.
    """
    from src.plugins.photos.plugin import PhotoAlbumPlugin

    plugin = PhotoAlbumPlugin({
        "source_type": "photo",
        "describe_images": True,
        # A plugin author might still try this.
        "vision_provider": "google",
        "vision_model": "vision-api",
    })
    plugin.apply_global_defaults(ImageEnrichOptions(describe=False))

    assert plugin.describe_images is True
    # The model knobs are not exposed on the plugin at all.
    assert not hasattr(plugin, "vision_provider")
    assert not hasattr(plugin, "vision_model")


def test_photo_album_absent_prompt_inherits_global():
    """An absent key must inherit, never reset to the dataclass default."""
    from src.plugins.photos.plugin import PhotoAlbumPlugin

    plugin = PhotoAlbumPlugin({"source_type": "photo", "describe_images": True})
    plugin.apply_global_defaults(
        ImageEnrichOptions(vision_prompt="global-prompt")
    )
    assert plugin.vision_prompt == "global-prompt"


def test_ingest_never_uses_the_chat_vision_profile():
    """``models.vision`` is the CHAT profile; ingest resolves ``vision_ingest``.

    They are separate because they want opposite models: chat is interactive
    and can afford a strong, slow one, while ingest runs continuously in the
    background.  Before the split, ingest hardcoded the chat route — so the
    operator's configured ingest model was never used.
    """
    from src.ingestion.image_enrich import describe_vision_routing
    from src.llm.modality import ModelRoute, ProcessingTier

    class _Cfg:
        class image_ingest:
            describe = False
            ocr = False
            vision_prompt = ""

        email_attachments = None
        model_routes = {
            "vision": ModelRoute(
                provider="google", model="vision-api",
                tier=ProcessingTier.COMPLEX,
            ),
            "vision_ingest": ModelRoute(
                provider="ollama", model="llava:7b",
                tier=ProcessingTier.FAST,
            ),
        }

    lines = describe_vision_routing(_Cfg())
    ingest = next(l for l in lines if "INGEST" in l)
    chat = next(l for l in lines if "CHAT" in l)
    # The two are reported independently — the ingest profile's local model,
    # not the chat profile's google/vision-api.
    assert "profile=vision_ingest" in ingest
    assert "llava:7b" in ingest
    assert "vision-api" not in ingest
    assert "profile=vision" in chat
    assert "vision-api" in chat


# ---------------------------------------------------------------------------
# Loose local files — the global scope covers what no collection claims
# ---------------------------------------------------------------------------

class _FakeVector:
    def __init__(self):
        self.items = {}

    def add_documents(self, ids, documents, metadatas):
        self.items[ids[0]] = (documents[0], metadatas[0])

    add = add_documents

    def delete(self, where):
        self.items = {}


def test_loose_local_image_gets_global_describe(tmp_path, monkeypatch):
    """ingestion.images.describe=true reaches a bare .jpg in the KB."""
    from src.ingestion.generic_processor import GenericDocumentProcessor

    monkeypatch.setattr(
        image_enrich,
        "describe_image",
        lambda *a, **k: "A red car parked in a snowy driveway " * 3,
    )

    image = tmp_path / "car.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0junkjpeg")

    config = AppConfig(
        kb_root=tmp_path, metadata_db_path=tmp_path / "metadata.db"
    )
    processor = GenericDocumentProcessor(config)
    processor.vector_db = _FakeVector()
    processor.set_image_enrichment(ImageEnrichOptions(describe=True))
    try:
        status = processor._process_generic(image, "local", False)
        assert status == "new"
        contents = [content for content, _ in processor.vector_db.items.values()]
        assert any("## Description" in text for text in contents)
        assert any("snowy driveway" in text for text in contents)
    finally:
        processor.close()


def test_loose_local_image_untouched_when_describe_off(tmp_path, monkeypatch):
    from src.ingestion.generic_processor import GenericDocumentProcessor

    monkeypatch.setattr(
        image_enrich,
        "describe_image",
        lambda *a, **k: pytest.fail("vision must not be called"),
    )

    image = tmp_path / "car.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0junkjpeg")

    config = AppConfig(
        kb_root=tmp_path, metadata_db_path=tmp_path / "metadata.db"
    )
    processor = GenericDocumentProcessor(config)
    processor.vector_db = _FakeVector()
    try:
        # Default options: enrichment off → image without EXIF is too short
        status = processor._process_generic(image, "local", False)
        assert status == "skipped"
        assert processor.vector_db.items == {}
    finally:
        processor.close()


# ---------------------------------------------------------------------------
# Phase 2.3: vision calls go through llm_call when a router is available
# ---------------------------------------------------------------------------

def test_vision_uses_llm_call_when_router_supplied(monkeypatch):
    """With a router, enrichment must not build a raw ChatAgent.

    The raw path bypassed the capability resolver, every policy check, and
    time awareness; its only gate was the boolean vision_allowed.
    """
    import src.llm.llmrequest as llmrequest_mod

    def explode(**kwargs):  # pragma: no cover - must never run
        raise AssertionError("raw ChatAgent path taken despite a router")

    monkeypatch.setattr(llmrequest_mod, "ChatAgent", explode)

    captured = {}

    def fake_llm_call(request, **kwargs):
        captured["request"] = request
        captured["kwargs"] = kwargs
        return ("a beach", [])

    monkeypatch.setattr("src.llm.llm_call.llm_call", fake_llm_call)

    router = MagicMock()
    out = describe_image(
        b"jpeg",
        "prompt",
        options=ImageEnrichOptions(describe=True),
        task_id="photo:x.jpg",
        model_router=router,
    )

    assert out == "a beach"
    req = captured["request"]
    # The ingest profile, NOT the chat one — this is the whole point of the
    # split, and it is the assertion that fails if someone retargets it back.
    assert req.model_category == "vision_ingest"
    assert req.vision is True
    assert req.requested_tools == [], "enrichment must never get the toolset"
    assert captured["kwargs"]["model_router"] is router
    # The image must actually reach the model.
    assert captured["kwargs"]["attachments"][0]["type"] == "image_url"


def test_vision_without_a_router_makes_no_call(monkeypatch):
    """No router and no subagent means NO call — not a raw ChatAgent.

    The direct ``ChatAgent`` fallback bypassed the capability resolver, the
    tool policy, and time awareness; its only gate was the boolean
    ``vision_allowed``.  It was the last consumer of the retired
    ``vision_provider`` / ``vision_model`` fields.  An unwired caller now gets
    ``None`` (a file keeps its EXIF entry) instead of a describe that skipped
    every check.
    """
    import src.llm.llmrequest as llmrequest_mod

    def explode(**kwargs):  # pragma: no cover - must never run
        raise AssertionError("raw ChatAgent path must not be reachable")

    monkeypatch.setattr(llmrequest_mod, "ChatAgent", explode)

    out = describe_image(
        b"jpeg",
        "prompt",
        options=ImageEnrichOptions(describe=True),
        task_id="photo:x.jpg",
    )
    assert out is None


def test_enrich_image_markdown_threads_router(monkeypatch):
    """The router must reach describe_image through the markdown wrapper."""
    seen = {}

    def fake_describe(image, prompt, **kwargs):
        seen.update(kwargs)
        return "desc"

    monkeypatch.setattr("src.ingestion.image_enrich.describe_image", fake_describe)

    router = MagicMock()
    enrich_image_markdown(
        "base",
        b"jpeg",
        options=ImageEnrichOptions(describe=True, ocr=True),
        file_name="x.jpg",
        model_router=router,
    )
    assert seen["model_router"] is router


def test_mixin_exposes_set_model_router():
    class P(ImageEnrichmentMixin):
        pass

    p = P()
    r = MagicMock()
    p.set_model_router(r, "resolver")
    assert p._model_router is r
    assert p._capability_resolver == "resolver"
