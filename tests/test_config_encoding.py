"""Tests for config-file encoding.

``AppConfig.from_file`` and the banner reader used to open ``app.yaml``
without an explicit encoding, so the OS default applied.  On Windows that
default is cp1252, and any non-ASCII character in the file — an em-dash in a
comment, a currency symbol, an accented name — raised
``UnicodeDecodeError`` and the application refused to start.

These pin the UTF-8 behaviour so a future edit that reintroduces an implicit
encoding fails here rather than in production.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.config import AppConfig

# Characters that are valid UTF-8 but break a cp1252 decode.
NON_ASCII = "é — ← “quoted” ¥ café"


def _write(tmp_path: Path, body: str) -> Path:
    config_file = tmp_path / "app.yaml"
    config_file.write_text(body, encoding="utf-8")
    return config_file


def test_config_with_non_ascii_loads(tmp_path: Path):
    """A config containing non-ASCII must load, not raise.

    Asserts on a field ``AppConfig`` actually persists (``logging_level``);
    the ``app:`` block's ``name`` is not stored on the dataclass.
    """
    config_file = _write(
        tmp_path,
        f"""
app:
  name: "Café {NON_ASCII}"
  logging_level: "INFO"
""",
    )
    config = AppConfig.from_file(str(config_file))
    assert config.logging_level == "INFO"


def test_non_ascii_in_comments_loads(tmp_path: Path):
    """The realistic case: an em-dash or arrow inside a YAML comment."""
    config_file = _write(
        tmp_path,
        """
# Note: the ingest vision model is the models.vision_ingest profile.
ingestion:
  images:
    ocr: true                    # ← local engine
    vision_prompt: "café"        # —
""",
    )
    config = AppConfig.from_file(str(config_file))
    # The point of this test is that the file DECODED, not which field it
    # carried; vision_prompt survived and is a real field.
    assert config.image_ingest.ocr is True
    assert config.image_ingest.vision_prompt == "café"


def test_non_ascii_in_a_value_round_trips(tmp_path: Path):
    """A non-ASCII *value* (not just a comment) must survive parsing."""
    config_file = _write(
        tmp_path,
        """
locale:
  country: "CA"
  province: "QC"
  currency: "CAD"
ingestion:
  email_attachments:
    root: "data/email_attachments — café"
""",
    )
    config = AppConfig.from_file(str(config_file))
    assert "café" in config.email_attachments.root
    assert "—" in config.email_attachments.root


@pytest.mark.skipif(
    sys.platform != "win32", reason="the failure mode is the Windows cp1252 default"
)
def test_config_file_is_read_as_utf8_not_the_os_default(tmp_path: Path):
    """Guard the specific regression: a cp1252 default would raise here."""
    # U+2190 (leftwards arrow) is the character that breaks a cp1252 decode.
    config_file = _write(
        tmp_path, 'ingestion:\n  images:\n    vision_prompt: "x"  # ←\n'
    )
    raw = config_file.read_bytes()
    with pytest.raises(UnicodeDecodeError):
        raw.decode("cp1252")
    # …and yet the loader must succeed, proving it pins UTF-8.
    assert AppConfig.from_file(str(config_file)).image_ingest.vision_prompt == "x"


def test_global_assistant_name_overrides_email_setting(tmp_path: Path):
    config_file = _write(
        tmp_path,
        """
app:
  assistant_name: "Morea"
smtp_imap:
  email:
    assistant_name: "Cora"
    whitelist: ["jim@example.com"]
    accounts:
      primary:
        channel_enabled: true
        ingestion_enabled: true
        imap_host: "imap.example.com"
        imap_username: "mail@example.com"
""",
    )

    config = AppConfig.from_file(str(config_file))

    assert config.assistant_name == "Morea"
    assert config.dual_email.assistant_name == "Morea"
    assert config.ingest_email.assistant_name == "Morea"


def test_email_assistant_name_remains_legacy_fallback(tmp_path: Path):
    config_file = _write(
        tmp_path,
        """
smtp_imap:
  email:
    assistant_name: "LegacyName"
    accounts:
      primary:
        channel_enabled: true
        ingestion_enabled: true
""",
    )

    config = AppConfig.from_file(str(config_file))

    assert config.assistant_name == "LegacyName"
    assert config.dual_email.assistant_name == "LegacyName"
    assert config.ingest_email.assistant_name == "LegacyName"


def test_real_project_config_loads():
    """The shipped app.yaml and app.yaml.sample must both stay loadable.

    Guards against a comment edit (em-dash, arrow) breaking startup.
    """
    root = Path(__file__).resolve().parent.parent
    for name in ("app.yaml", "app.yaml.sample"):
        path = root / "config" / name
        if not path.exists():  # pragma: no cover - sample may be absent
            pytest.skip(f"{name} not present")
        config = AppConfig.from_file(str(path))
        assert config.image_ingest is not None
