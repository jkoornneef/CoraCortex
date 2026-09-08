"""
Shared helpers for normalizing binary file input across converters.

Every binary-source converter (PDF, image EXIF, MP3 tags, …) accepts the
same four input shapes: a file path, raw bytes, or an open binary stream.
"""

from __future__ import annotations

import io
import os
from typing import BinaryIO, Union

FileInput = Union[str, "os.PathLike[str]", bytes, bytearray, BinaryIO]


def to_stream(file_input: FileInput) -> BinaryIO:
    """Normalize a path, bytes, or file-like object into a seekable BytesIO."""
    if isinstance(file_input, (bytes, bytearray)):
        return io.BytesIO(file_input)

    if isinstance(file_input, (str, os.PathLike)):
        with open(file_input, "rb") as f:
            return io.BytesIO(f.read())

    if hasattr(file_input, "read"):
        data = file_input.read()
        if isinstance(data, str):
            raise TypeError("File stream must be opened in binary ('rb') mode.")
        return io.BytesIO(data)

    raise TypeError(f"Unsupported input type: {type(file_input)!r}")


def get_mtime(file_input: FileInput) -> float | None:
    """Return the filesystem modification time when *file_input* is a path."""
    if isinstance(file_input, (str, os.PathLike)) and os.path.exists(file_input):
        return os.path.getmtime(file_input)
    name = getattr(file_input, "name", None)
    if name and os.path.exists(name):
        return os.path.getmtime(name)
    return None
