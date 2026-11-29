# Import a photo library

This guide imports local photos with EXIF metadata, optional companion
descriptions, and optional vision-model descriptions.

## Manual setup

1. Choose the library folder. Common formats include JPG, JPEG, PNG, and TIFF.
2. Optionally add a companion `.txt` file with the same base name as a photo
   (for example, `P4214310.txt` beside `P4214310.JPG`). A companion description
   avoids a vision-model call for that photo.
3. Optionally add a `context.txt` file to describe a folder or collection.
4. Verify `photo_album` is enabled in `config/ingestion_plugins.json`:

```json
"photo_album": {
  "enabled": true,
  "config": {
    "source_type": "photo",
    "describe_images": true,
    "ocr_images": false
  },
  "model_requirements": {
    "vision": true
  }
}
```

5. Configure `models.vision_ingest` in `config/app.yaml` if automatic descriptions
   should use a different Ollama model.
6. In the Knowledge Base UI, choose `photo_album` as the source type, enter the
   folder path, and select Add and Index.

The photo plugin only processes image files. Non-image files in the folder
fall back to generic extraction and may still be indexed.

## Agent setup

Ask the agent to:

- Inspect `photo_album` configuration and the selected library folder.
- Enable the plugin and any requested vision/ocr settings.
- Preserve the existing vision-ingest model unless a change is requested.
- Register the folder through the Knowledge Base ingestion path.
- Report unsupported formats, missing companion files, or indexing failures.

Example prompt:

```text
Follow docs/SETUP-PHOTO-LIBRARY.md. Register C:\Pictures\Family as a
photo_album source, enable automatic image descriptions, and use the current
vision_ingest model. Ask me before adding OCR or changing models.
```
