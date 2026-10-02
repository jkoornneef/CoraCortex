"""Tests for the two-profile vision split.

Chat and ingest both run the SAME code — :func:`src.ingestion.image_enrich.describe_image`
goes through ``llm_call`` either way — and are separated only by which model
profile they resolve:

- **Ingest** resolves ``models.vision_ingest``.  Continuous background work,
  so it wants a small, fast model.
- **Chat** resolves ``models.vision``, reached only when a *query* mentions an
  image.  Interactive, so it can afford a strong, slow one.

This replaced an earlier split keyed on ``ingestion.images.vision_provider`` /
``vision_model``.  Those fields *looked* like they chose the ingest model, but
the code had been rerouted through ``llm_call`` and hardcoded the chat route, so
they were inert — the module docstring here still claimed ingest "never touches
the model router" long after it stopped being true.  A per-source override is no
longer possible; a source that needs a different model gets a new profile.

Email attachments resolve their own FLAGS so a globally-disabled
``ingestion.images`` does not silently turn ``describe_photos`` into a no-op,
but they share the ingest profile — same code path, same model.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.config import AppConfig
from src.ingestion.generic_processor import GenericDocumentProcessor
from src.ingestion.image_enrich import (
    ImageEnrichOptions,
    describe_vision_routing,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(tmp_path: Path, body: str) -> AppConfig:
    config_file = tmp_path / "app.yaml"
    config_file.write_text(body, encoding="utf-8")
    return AppConfig.from_file(str(config_file))


def _processor_for(config: AppConfig) -> GenericDocumentProcessor:
    """A processor with just enough state to resolve attachment options.

    Built via ``__new__`` so the test does not stand up ModelRouter, a
    DocumentDB, or a vector store for a pure config-resolution check.
    """
    processor = GenericDocumentProcessor.__new__(GenericDocumentProcessor)
    processor.config = config
    processor.image_enrich_options = ImageEnrichOptions.from_image_config(
        config.image_ingest
    )
    return processor


# ---------------------------------------------------------------------------
# The split itself
# ---------------------------------------------------------------------------

def test_ingest_and_chat_vision_profiles_are_independent(tmp_path: Path):
    """The two vision profiles are separately configured and separately named.

    This is the property the old per-source model override was *supposed* to
    provide and never did.  Both routes now come from ``models:``, so pointing
    chat at a cloud vision model and ingest at a small local one is a real,
    visible configuration rather than two strings that get ignored.
    """
    config = _load(
        tmp_path,
        """
models:
  vision:
    provider: "google"
    model: "vision-api"
    tier: "complex"
    vision: true
  vision_ingest:
    provider: "ollama"
    model: "llava:7b"
    tier: "fast"
    vision: true
ingestion:
  images:
    describe: true
""",
    )
    # Chat is strong/slow; ingest is small/fast.  They are different models.
    assert config.model_routes["vision"].model == "vision-api"
    assert config.model_routes["vision_ingest"].model == "llava:7b"
    # And the chat model does not leak into the ingest options, which carry
    # no model at all — there is nothing to leak.
    options = _processor_for(config)._attachment_enrich_options()
    assert options is not None
    assert not hasattr(options, "vision_model")


# ---------------------------------------------------------------------------
# Attachment options resolve independently of the global switch
# ---------------------------------------------------------------------------

def test_attachment_describe_is_not_a_no_op_when_global_is_off(tmp_path: Path):
    """Regression: reusing ingestion.images made describe_photos inert.

    The global block is normally describe:false/ocr:false.  If attachment
    enrichment reused those options, enrich_image_markdown would return
    early and a photo would never be described.
    """
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    describe: false
    ocr: false
  email_attachments:
    images:
      describe_photos: true
      ocr: true
""",
    )
    processor = _processor_for(config)
    # The global is genuinely off...
    assert processor.image_enrich_options.enabled is False
    # …but attachment enrichment is on, with its own model resolution.
    options = processor._attachment_enrich_options()
    assert options.describe is True
    assert options.ocr is True
    assert options.enabled is True
    assert options.scope == "email_attachment"


def test_attachments_share_the_ingest_profile(tmp_path: Path):
    """An attachment photo is described by the ingest profile, like a photo.

    There is no per-source model override any more.  It existed in config for
    a long time and never took effect, so removing it changes no behaviour —
    this test exists to pin that so nobody re-adds a knob that does nothing.
    """
    config = _load(
        tmp_path,
        """
models:
  vision_ingest:
    provider: "ollama"
    model: "llava:7b"
    tier: "fast"
    vision: true
ingestion:
  images:
    describe: true
  email_attachments:
    images:
      describe_photos: true
""",
    )
    options = _processor_for(config)._attachment_enrich_options()
    assert options is not None
    assert options.describe is True
    assert options.scope == "email_attachment"
    # The single source of the ingest model is the profile.
    assert config.model_routes["vision_ingest"].model == "llava:7b"
    # A source needing a different model gets its own PROFILE, not a key here.
    assert not hasattr(options, "vision_provider")
    assert not hasattr(options, "vision_model")


def test_describe_off_leaves_ocr_available(tmp_path: Path):
    config = _load(
        tmp_path,
        """
ingestion:
  email_attachments:
    images:
      describe_photos: false
      ocr: true
""",
    )
    options = _processor_for(config)._attachment_enrich_options()
    assert options.describe is False
    assert options.ocr is True


def test_defaults_enable_attachment_enrichment(tmp_path: Path):
    """Out of the box, attachment images are enriched.

    Unlike the global ``ingestion.images`` block (off by default), the
    attachment block ships with ``ocr``/``describe_photos`` on — that is the
    intended behaviour for a feature users opt into by enabling
    ``email_attachments.enabled``.
    """
    config = _load(tmp_path, "app:\n  name: test\n")
    options = _processor_for(config)._attachment_enrich_options()
    assert options is not None
    assert options.describe is True
    assert options.ocr is True
    # But the *global* image enrichment stays off — loose KB images are not
    # silently enriched just because attachments are.
    assert _processor_for(config).image_enrich_options.enabled is False


# ---------------------------------------------------------------------------
# Startup summary (discoverability)
# ---------------------------------------------------------------------------
#
# These target :func:`describe_vision_routing` — a pure formatter — rather
# than importing ``src.main``, which reconfigures logging, starts
# schedulers, and fires a live LLM capability probe on import.  Testing the
# formatter keeps this hermetic and network-free.

def test_routing_summary_names_both_models(tmp_path: Path):
    """The ingest profile and the chat profile must both be named.

    This is the fix for "I configured vision and nothing happened" — the
    operator can see at startup which model each path uses, and *which
    profile* it came from, so a stale ``ingestion.images.vision_model`` is
    visibly not the thing in play any more.
    """
    config = _load(
        tmp_path,
        """
models:
  vision:
    provider: "google"
    model: "vision-api"
    tier: "complex"
    vision: true
  vision_ingest:
    provider: "ollama"
    model: "llava:7b"
    tier: "fast"
    vision: true
ingestion:
  images:
    describe: true
  email_attachments:
    images:
      describe_photos: true
""",
    )
    summary = "\n".join(describe_vision_routing(config))

    assert "INGEST" in summary
    assert "vision_ingest" in summary
    assert "llava:7b" in summary
    assert "CHAT" in summary
    assert "profile=vision" in summary
    assert "vision-api" in summary
    assert "EMAIL ATTACHMENTS" in summary


def test_routing_summary_says_a_yaml_block_is_optional(tmp_path: Path):
    """Omitting the YAML block is not an error — the profile still exists.

    ``model_routes`` is built from the closed vocabulary in ``src/config.py``,
    not from the YAML, so ``vision_ingest`` is always a key.  A config that
    omits the block simply gets the code default.  This is the same
    all-or-nothing property the pricing table has: an absent section means
    "not configured yet", not "this feature is off".
    """
    config = _load(
        tmp_path,
        """
models:
  vision:
    provider: "ollama"
    model: "qwen2.5vl:7b"
    vision: true
""",
    )
    # The profile exists (it is in the code's vocabulary) and falls back to
    # the default route rather than raising.
    assert "vision_ingest" in config.model_routes
    summary = "\n".join(describe_vision_routing(config))
    assert "INGEST" in summary
    assert "profile=vision_ingest" in summary


def test_routing_summary_says_attachments_share_the_ingest_profile(tmp_path: Path):
    """Attachments are reported as sharing, not as inheriting or overriding."""
    config = _load(
        tmp_path,
        """
models:
  vision_ingest:
    provider: "ollama"
    model: "llava:7b"
    tier: "fast"
    vision: true
ingestion:
  images:
    describe: true
  email_attachments:
    images:
      describe_photos: true
      ocr: true
""",
    )
    summary = "\n".join(describe_vision_routing(config))
    assert "EMAIL ATTACHMENTS" in summary
    assert "profile=vision_ingest" in summary
    # The FLAGS are still per-source and must remain visible — a silent
    # no-op there is the usual reason an attachment was never described.
    assert "describe_photos=True" in summary
    assert "ocr=True" in summary
    # The removed vocabulary must not reappear in operator-facing output.
    assert "inherited from" not in summary
    assert "vision_provider" not in summary


def test_routing_summary_omits_attachments_when_disabled(tmp_path: Path):
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
  email_attachments:
    enabled: false
""",
    )
    summary = "\n".join(describe_vision_routing(config))
    assert "EMAIL ATTACHMENTS" not in summary


def test_routing_summary_survives_a_bare_config(tmp_path: Path):
    """A minimal config must still produce a usable summary, not raise."""
    config = _load(tmp_path, "app:\n  name: test\n")
    summary = describe_vision_routing(config)
    assert isinstance(summary, list)
    assert any("INGEST" in line for line in summary)
