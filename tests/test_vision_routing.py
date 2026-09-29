"""Tests for the two-model vision split.

There are two independent vision paths in CoraCortex, and they read
*different* config blocks — configuring one and expecting the other is the
classic confusion this module pins down:

- **Ingest** uses ``ingestion.images.vision_provider`` / ``vision_model``,
  applied directly by :func:`src.ingestion.image_enrich.describe_image`
  (it builds a ``ChatAgent`` and never touches the model router).
- **Chat** uses the ``models.vision`` route, reached only when a *query*
  mentions an image.

Email attachments resolve their own options so a globally-disabled
``ingestion.images`` does not silently turn ``describe_photos`` into a
no-op, and so attachments can run a different model from chat.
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

def test_ingest_and_chat_vision_routes_are_independent(tmp_path: Path):
    """models.vision must NOT leak into the ingest enrichment options."""
    config = _load(
        tmp_path,
        """
models:
  vision:
    provider: "google"
    model: "vision-api"
    tier: "complex"
    vision: true
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
""",
    )
    options = _processor_for(config)._attachment_enrich_options()
    # Ingest resolves to the ingestion.images pair, not the chat route.
    assert options.vision_provider == "ollama"
    assert options.vision_model == "llava:13b"
    # …while the chat route is a separate, differently-configured thing.
    assert config.model_routes["vision"].model == "vision-api"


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


def test_attachment_inherits_global_vision_model_when_unset(tmp_path: Path):
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
  email_attachments:
    images:
      describe_photos: true
""",
    )
    options = _processor_for(config)._attachment_enrich_options()
    assert (options.vision_provider, options.vision_model) == (
        "ollama",
        "llava:13b",
    )


def test_attachment_can_override_the_vision_model(tmp_path: Path):
    """A small/fast model for background ingest, a strong one for chat."""
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
  email_attachments:
    images:
      describe_photos: true
      vision_provider: "google"
      vision_model: "gemini-2.0-flash"
""",
    )
    options = _processor_for(config)._attachment_enrich_options()
    assert options.vision_provider == "google"
    assert options.vision_model == "gemini-2.0-flash"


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
    """The ingest model and the chat route must both be named.

    This is the fix for "I configured vision and nothing happened" — the
    operator can see at startup which model each path uses.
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
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
    describe: true
  email_attachments:
    images:
      describe_photos: true
""",
    )
    summary = "\n".join(describe_vision_routing(config))

    assert "INGEST" in summary
    assert "llava:13b" in summary
    assert "CHAT" in summary
    assert "vision-api" in summary
    assert "EMAIL ATTACHMENTS" in summary


def test_routing_summary_reports_inheritance(tmp_path: Path):
    """When attachments inherit the global model, the summary says so."""
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
  email_attachments:
    images:
      describe_photos: true
""",
    )
    summary = "\n".join(describe_vision_routing(config))
    assert "inherited from ingestion.images" in summary


def test_routing_summary_reports_explicit_override(tmp_path: Path):
    """An explicitly-set attachment model is attributed to its own block."""
    config = _load(
        tmp_path,
        """
ingestion:
  images:
    vision_provider: "ollama"
    vision_model: "llava:13b"
  email_attachments:
    images:
      describe_photos: true
      vision_provider: "google"
      vision_model: "gemini-2.0-flash"
""",
    )
    summary = "\n".join(describe_vision_routing(config))
    assert "gemini-2.0-flash" in summary
    assert "from ingestion.email_attachments.images" in summary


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
