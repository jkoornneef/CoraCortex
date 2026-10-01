"""
Photo album folder tree plugin for ingestion.

Discovers image files in a directory tree, extracts EXIF metadata, reads
directory-level context files, and optionally generates LLM-based image
descriptions.

Key features:
- EXIF/IPTC/XMP extraction (camera, GPS, date, keywords)
- Path metadata (year, date, event from folder names)
- Companion ``.txt`` descriptions (from ``describe_images.py`` or prior runs)
- Directory-level ``context.md`` / ``context.txt`` files for LLM context
- Optional LLM image description (controlled by ``describe_images`` config)
- Respects the global LLM Resource Lock — image descriptions pause when
  the user is chatting and resume after idle timeout

Expected directory structures::

    <root>/2024/07 - Aruba Vacation/beach.jpg
    <root>/Family/2023 Christmas/tree.jpg
    <root>/2024-07-15 - Birthday Party/cake.jpg

Each directory may contain a ``context.md`` or ``context.txt`` file
that provides LLM-friendly context about its contents.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Generator

from src.ingestion.image_enrich import (
    DEFAULT_VISION_PROMPT as _DEFAULT_VISION_PROMPT,
    OCR_PROMPT,
    ImageEnrichOptions,
    ImageEnrichmentMixin,
    augment_vision_prompt,
    describe_image,
)
from src.ingestion.photo_metadata import (
    extract_path_metadata,
    find_companion_description,
    is_image_file,
    photo_to_markdown,
    read_context_file,
)
from src.plugins.base import DocumentPlugin, PluginDocument, PluginSkip
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)

# Default vision prompt is shared with the cloud image sources — see
# DEFAULT_VISION_PROMPT in src/ingestion/image_enrich.py (imported above).


class PhotoAlbumPlugin(ImageEnrichmentMixin, DocumentPlugin):
    """Plugin for ingesting a photo album folder tree.

    Each image becomes a ``PluginDocument`` whose ``content`` is a
    Markdown report of EXIF metadata, path context, and optional LLM
    description.

    Configuration::

        {
            "root_path": "D:/Photos",
            "source_type": "photo",
            "describe_images": false,     # enable LLM descriptions
            "ocr_images": false,          # enable OCR pass
            "vision_provider": "ollama",  # provider hosting vision_model
            "vision_model": "llava",      # model for image description
            "vision_prompt": "...",       # custom prompt (optional)
        }

    Every key here is optional and overrides the global
    ``ingestion.images`` defaults in app.yaml for this album only; an absent
    key inherits the global value.  Note these select the **ingest** vision
    model, not the chat one — ``models.vision`` is a separate, router-driven
    path used when a *query* mentions an image.
    """

    name = "photo_album"
    version = "1.0.0"
    description = "Photo album ingestion — EXIF, path metadata, optional LLM description"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        # root_path is set dynamically by main.py when the user registers
        # a directory via the KB tab — not from plugins.json.
        root = config.get("root_path") or config.get("photo_path")
        self.root_path = Path(root) if root else Path("__unset__")
        self.source_type = config.get("source_type", "photo")

        # Per-scope enrichment options: only the keys PRESENT in
        # plugins.json override the global app.yaml `ingestion.images`
        # defaults (main.py applies those via apply_global_defaults()).
        # That is the per-scope override rule — album describe: true beats
        # a global describe: false, and an absent key inherits.
        self._scope_overrides: dict = {"scope": "photo_album"}
        if "describe_images" in config:
            self._scope_overrides["describe"] = config["describe_images"]
        if "ocr_images" in config:
            self._scope_overrides["ocr"] = config["ocr_images"]
        if "vision_provider" in config:
            # Provider and model must be overridable together — a model
            # name is only meaningful relative to its provider (llava on
            # ollama, gemini on google).  This was silently ignored before,
            # so an album could never select anything but the global
            # ingest provider.
            self._scope_overrides["vision_provider"] = config["vision_provider"]
        if "vision_model" in config:
            self._scope_overrides["vision_model"] = config["vision_model"]
        if "vision_prompt" in config:
            self._scope_overrides["vision_prompt"] = config["vision_prompt"]
        self.enrich_options = ImageEnrichOptions().merged_with(self._scope_overrides)

        # Lazily initialised LLM resource lock (injected by main.py; the
        # setter comes from ImageEnrichmentMixin)
        self._resource_lock = None

    # Effective settings (collection scope, else global default)
    @property
    def describe_images(self) -> bool:
        return self.enrich_options.describe

    @property
    def ocr_images(self) -> bool:
        return self.enrich_options.ocr

    @property
    def vision_provider(self) -> str:
        return self.enrich_options.vision_provider

    @property
    def vision_model(self) -> str:
        return self.enrich_options.vision_model

    @property
    def vision_prompt(self) -> str:
        return self.enrich_options.vision_prompt

    def apply_global_defaults(self, global_options: ImageEnrichOptions) -> None:
        """Layer the global ``ingestion.images`` defaults UNDER this album's.

        Most specific scope wins: keys this album sets explicitly keep
        their value, everything else falls back to the global default.
        """
        self.enrich_options = global_options.merged_with(self._scope_overrides)

    def validate_config(self) -> bool:
        if not self.root_path.exists():
            # This is expected during startup — root_path starts as a
            # placeholder from plugins.json and gets updated to the real
            # directory when the user registers it via the KB tab.
            logger.debug("Photo root path not yet set: %s", self.root_path)
            return False
        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Recursively yield image files from the root directory.

        Uses a generator for memory efficiency with large photo collections.
        """
        if not self.root_path.exists():
            return

        for path in self.root_path.rglob("*"):
            if path.is_file() and is_image_file(path):
                yield path

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load and process a single image file.

        1. Extract EXIF metadata
        2. Extract path metadata
        3. Read directory context file
        4. Check for companion .txt description
        5. Optionally generate LLM description (with resource lock)
        """
        # ── Path metadata ──
        path_meta = extract_path_metadata(file_path, self.root_path)

        # ── Directory context ──
        context_text = read_context_file(file_path.parent)

        # ── Companion .txt description ──
        existing_desc = find_companion_description(file_path)

        # ── LLM description (optional) ──
        llm_description = existing_desc
        if self.enrich_options.describe and not existing_desc:
            llm_description = self._generate_llm_description(
                file_path, context_text, path_meta
            )

        # ── OCR pass (optional — a second, transcription-only call) ──
        ocr_text = self._generate_ocr_text(file_path, context_text)
        if ocr_text:
            block = f"### TEXT IN IMAGE (OCR):\n{ocr_text}"
            llm_description = (
                f"{llm_description}\n\n{block}" if llm_description else block
            )

        # ── Build Markdown content ──
        heading = self._build_heading(file_path, path_meta)
        content = photo_to_markdown(
            file_path,
            heading=heading,
            path_metadata=path_meta,
            llm_description=llm_description,
            context_text=context_text,
        )

        # ── Build plugin metadata ──
        metadata = self._build_metadata(file_path, path_meta, llm_description)

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata=metadata,
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            detected_language="en",
        )

    def process_file(self, file_path: Path) -> PluginDocument | PluginSkip | None:
        """Route images, context files, and companion descriptions locally."""
        if is_image_file(file_path):
            return self.load_document(file_path)

        if file_path.name.lower() in ("context.md", "context.txt"):
            return None

        for extension in {".jpg", ".jpeg", ".png", ".gif", ".webp",
                          ".tiff", ".tif", ".heic", ".bmp"}:
            companion = file_path.with_suffix(extension)
            if companion.exists():
                print(
                    f"  ↳ Skipping companion file: {file_path.name} "
                    f"(image: {companion.name})"
                )
                return PluginSkip("already embedded in image entry")

        return None

    def _build_heading(self, file_path: Path, path_meta: dict) -> str:
        """Create a descriptive heading."""
        # Use folder name as context (e.g. "07 - Aruba Vacation")
        dirs = path_meta.get("path_directories", [])
        if dirs:
            return f"{dirs[-1]} / {file_path.stem}"
        return file_path.stem

    def _build_metadata(
        self, file_path: Path, path_meta: dict, llm_description: str | None
    ) -> dict:
        """Build scalar metadata for ChromaDB."""
        metadata: dict[str, Any] = {
            "source_type": self.source_type,
            "filename": file_path.name,
            "stem": file_path.stem,
        }

        # Path-derived metadata
        for key in ("path_year", "path_date", "path_month_description",
                     "path_year_description", "path_relative"):
            if key in path_meta:
                metadata[key] = path_meta[key]

        dirs = path_meta.get("path_directories", [])
        if dirs:
            metadata["path_hierarchy"] = " / ".join(dirs)

        # Mark whether an LLM description is available
        metadata["has_llm_description"] = bool(llm_description)

        return metadata

    def _generate_llm_description(
        self,
        file_path: Path,
        context_text: str | None,
        path_meta: dict,
    ) -> str | None:
        """Generate an image description via the LLM vision model.

        Respects both the tool policy and the LLM resource lock.
        If the tool policy disables tools or vision, the call is skipped.
        """
        # ── Tool policy gate ──
        policy = self.tool_policy
        if not policy.model_vision:
            logger.debug(
                "Photo plugin: model_requirements.vision=false — "
                "skipping LLM description for %s",
                file_path.name,
            )
            return None

        prompt = self._build_vision_prompt(file_path, context_text, path_meta)
        desc = describe_image(
            file_path,
            prompt,
            options=self.enrich_options,
            lock=self._resource_lock,
            task_id=f"photo:{file_path.name}",
            model_router=getattr(self, "_model_router", None),
            capability_resolver=getattr(self, "_capability_resolver", None),
            subagents=getattr(self, "_subagents", None),
        )
        if desc:
            print(f"LLMImageDesc: {file_path.name}: {desc[:200]}")
        return desc

    def _generate_ocr_text(
        self, file_path: Path, context_text: str | None
    ) -> str | None:
        """Optional OCR pass — the vision model transcribing visible text."""
        if not self.enrich_options.ocr:
            return None
        if not self.tool_policy.model_vision:
            logger.debug(
                "Photo plugin: model_requirements.vision=false — skipping OCR",
            )
            return None

        prompt = augment_vision_prompt(OCR_PROMPT, file_path.name, context_text or "")
        return describe_image(
            file_path,
            prompt,
            options=self.enrich_options,
            lock=self._resource_lock,
            task_id=f"ocr:{file_path.name}",
            model_router=getattr(self, "_model_router", None),
            capability_resolver=getattr(self, "_capability_resolver", None),
            subagents=getattr(self, "_subagents", None),
        )

    def _build_vision_prompt(
        self, file_path: Path, context_text: str | None, path_meta: dict
    ) -> str:
        """Build the prompt for the vision LLM.

        Based on the proven prompt from ``L:/PhotoProcess/describe_images.py``
        but adapted for the plugin's richer context pipeline.
        """
        base_prompt = self.vision_prompt or _DEFAULT_VISION_PROMPT

        parts = [base_prompt]

        # Add context file content if it exists
        if context_text:
            parts.append(
                f"\n\n### CONTEXT INFORMATION:\n{context_text}\n\n"
                "This context applies to the following image and is "
                "verified factual and may be referred to:"
            )

        # Add filename context
        parts.append(
            f"\n\nThe original filename is: {file_path.name}"
        )

        # Add path context
        dirs = path_meta.get("path_directories", [])
        if dirs:
            parts.append(
                f"\n\nThe image resides in directory structure: "
                f"{' / '.join(dirs)}"
            )

        parts.append(
            "\nThe filename and/or file path may contain useful context "
            "(trip, location, event, date), but do not assume that "
            "information is true unless the image supports it."
        )

        return "".join(parts)
