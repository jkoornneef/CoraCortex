"""Read-only subprocess client for the ThunderCraft CLI."""

from __future__ import annotations

import json
import subprocess
from typing import Any


class ThunderCraftError(RuntimeError):
    """ThunderCraft could not complete a request."""


class ThunderCraftClient:
    """Execute read-only ThunderCraft database searches."""

    def __init__(
        self,
        executable: str = "thundercraft",
        *,
        db: str = "",
        timeout_seconds: float = 30,
        default_limit: int = 50,
        max_limit: int = 200,
    ) -> None:
        self.executable = executable.strip() or "thundercraft"
        self.db = str(db).strip()
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.default_limit = max(1, min(int(default_limit), int(max_limit)))
        self.max_limit = max(1, int(max_limit))

    def search(self, **params: Any) -> dict[str, Any]:
        if "lat" in params and "lon" not in params:
            raise ThunderCraftError('"lat" requires "lon"')
        if "lon" in params and "lat" not in params:
            raise ThunderCraftError('"lon" requires "lat"')

        limit = params.pop("limit", None)
        if limit is None:
            limit = self.default_limit
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            raise ThunderCraftError("limit must be a positive integer")
        limit = int(limit)
        if limit < 1 or limit > self.max_limit:
            raise ThunderCraftError(
                f"limit must be between 1 and {self.max_limit}"
            )

        offset = params.pop("offset", 0)
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            raise ThunderCraftError("offset must be a non-negative integer")
        offset = int(offset)
        if offset < 0:
            raise ThunderCraftError("offset must be a non-negative integer")

        command = [self.executable, "--cli", "search", "--json"]

        db = str(params.pop("db", "") or "").strip() or self.db
        if db:
            command.extend(["--db", db])

        source = str(params.pop("source", "database") or "database").lower()
        if source not in {"database", "folder"}:
            raise ThunderCraftError("source must be 'database' or 'folder'")
        command.extend(["--source", source])

        flag_map = {
            "query": "--query",
            "folder": "--folder",
            "taken_from": "--taken-from",
            "taken_to": "--taken-to",
            "modified_from": "--modified-from",
            "modified_to": "--modified-to",
            "min_size": "--min-size",
            "max_size": "--max-size",
            "min_width": "--min-width",
            "max_width": "--max-width",
            "min_height": "--min-height",
            "max_height": "--max-height",
            "city": "--city",
            "province": "--province",
            "country": "--country",
            "place": "--place",
            "lat": "--lat",
            "lon": "--lon",
            "radius_km": "--radius-km",
            "people": "--people",
            "blurry_min": "--blurry-min",
            "subjectless_min": "--subjectless-min",
            "orientation": "--orientation",
            "sort": "--sort",
        }
        for key, flag in flag_map.items():
            value = params.pop(key, None)
            if value is None or value == "":
                continue
            if isinstance(value, (list, tuple)):
                value = ",".join(str(item) for item in value)
            command.extend([flag, str(value)])

        extensions = params.pop("extensions", None)
        if isinstance(extensions, str):
            extensions = [extensions]
        if extensions:
            command.extend(["--ext", ",".join(str(item).lstrip(".") for item in extensions)])

        if params.pop("recursive", False):
            command.append("--recursive")
        if params.pop("descending", False):
            command.append("--desc")
        if params.pop("has_gps", False):
            command.append("--has-gps")
        if params.pop("has_description", False):
            command.append("--has-description")
        if params.pop("no_gps", False):
            command.append("--no-gps")
        if params.pop("no_description", False):
            command.append("--no-description")

        if params:
            unknown = ", ".join(sorted(params))
            raise ThunderCraftError(f"Unsupported ThunderCraft search parameter(s): {unknown}")

        command.extend(["--limit", str(limit), "--offset", str(offset)])
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                encoding="utf-8",
                timeout=self.timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ThunderCraftError(
                f"ThunderCraft executable was not found: {self.executable}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ThunderCraftError(
                f"ThunderCraft search timed out after {self.timeout_seconds:g} seconds"
            ) from exc
        except OSError as exc:
            raise ThunderCraftError(f"Could not run ThunderCraft: {exc}") from exc

        if process.returncode:
            detail = process.stderr.strip() or process.stdout.strip()
            raise ThunderCraftError(
                f"ThunderCraft exited with status {process.returncode}"
                + (f": {detail}" if detail else "")
            )

        try:
            data = json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            preview = process.stdout.strip()[:500]
            raise ThunderCraftError(
                "ThunderCraft returned invalid JSON"
                + (f": {preview}" if preview else "")
            ) from exc
        if not isinstance(data, dict):
            raise ThunderCraftError("ThunderCraft returned a non-object JSON response")
        return data
