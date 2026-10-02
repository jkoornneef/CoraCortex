"""
Tests for the music plugin and universal audio tag extractor.

Covers:
- Audio tag extraction (MP3, FLAC via mutagen)
- Path metadata extraction from directory hierarchy
- Mismatch detection between tags and path
- Music plugin discovery and document loading
- Plugin registry integration
- Markdown output format
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.ingestion.audio_tags import (
    extract_audio_tags,
    extract_path_metadata,
    audio_tags_to_markdown,
    get_audio_extension,
    _detect_mismatches,
    _format_duration,
    _AUDIO_EXTENSIONS,
)
from src.plugins.music.plugin import MusicPlugin


# ---------------------------------------------------------------------------
# Test helpers — generate real audio files via pydub (needs ffmpeg)
# ---------------------------------------------------------------------------

def _make_test_mp3(
    tmp_path: Path,
    filename: str = "test.mp3",
    *,
    title: str = "Test Song",
    artist: str = "Test Artist",
    album: str = "Test Album",
    genre: str = "Rock",
    date: str = "2024",
    tracknumber: str = "1",
) -> Path:
    """Create a minimal valid MP3 file with ID3 tags using pydub + mutagen."""
    from pydub import AudioSegment
    from pydub.generators import Sine
    from mutagen.mp3 import MP3
    from mutagen.id3 import TIT2, TPE1, TALB, TCON, TDRC, TRCK

    # Generate a tiny silent MP3 via pydub (valid MPEG frame)
    silence = AudioSegment.silent(duration=100)  # 100ms
    file_path = tmp_path / filename
    silence.export(str(file_path), format="mp3")

    # Add/overwrite ID3 tags
    audio = MP3(str(file_path))
    if audio.tags is None:
        audio.add_tags()
    audio["TIT2"] = TIT2(encoding=3, text=[title])
    audio["TPE1"] = TPE1(encoding=3, text=[artist])
    audio["TALB"] = TALB(encoding=3, text=[album])
    audio["TCON"] = TCON(encoding=3, text=[genre])
    audio["TDRC"] = TDRC(encoding=3, text=[date])
    audio["TRCK"] = TRCK(encoding=3, text=[tracknumber])
    audio.save()

    return file_path


def _make_test_flac(
    tmp_path: Path,
    filename: str = "test.flac",
    *,
    title: str = "FLAC Song",
    artist: str = "FLAC Artist",
    album: str = "FLAC Album",
) -> Path:
    """Create a minimal valid FLAC file with Vorbis comments."""
    from pydub import AudioSegment
    from mutagen.flac import FLAC

    # Generate a tiny FLAC via pydub (valid audio data)
    file_path = tmp_path / filename
    silence = AudioSegment.silent(duration=100)  # 100ms
    silence.export(str(file_path), format="flac")

    # Add/overwrite Vorbis comment tags
    audio = FLAC(str(file_path))
    if audio.tags is None:
        audio.add_tags()
    audio["title"] = title
    audio["artist"] = artist
    audio["album"] = album
    audio.save()

    return file_path


# ---------------------------------------------------------------------------
# Tests: _format_duration
# ---------------------------------------------------------------------------

class TestFormatDuration:
    def test_seconds_only(self):
        assert _format_duration(45.0) == "0:45"

    def test_minutes_and_seconds(self):
        assert _format_duration(125.0) == "2:05"

    def test_hours(self):
        assert _format_duration(3661.0) == "1:01:01"

    def test_zero(self):
        assert _format_duration(0.0) == "0:00"


# ---------------------------------------------------------------------------
# Tests: get_audio_extension
# ---------------------------------------------------------------------------

class TestGetAudioExtension:
    def test_mp3(self):
        assert get_audio_extension("song.mp3") == ".mp3"

    def test_flac(self):
        assert get_audio_extension("song.flac") == ".flac"

    def test_m4a(self):
        assert get_audio_extension("song.m4a") == ".m4a"

    def test_aac(self):
        assert get_audio_extension("song.aac") == ".aac"

    def test_ogg(self):
        assert get_audio_extension("song.ogg") == ".ogg"

    def test_opus(self):
        assert get_audio_extension("song.opus") == ".opus"

    def test_wma(self):
        assert get_audio_extension("song.wma") == ".wma"

    def test_unsupported(self):
        assert get_audio_extension("song.txt") is None

    def test_path_object(self):
        assert get_audio_extension(Path("music/song.mp3")) == ".mp3"


# ---------------------------------------------------------------------------
# Tests: extract_audio_tags
# ---------------------------------------------------------------------------

class TestExtractAudioTags:
    def test_mp3_tags(self, tmp_path):
        mp3 = _make_test_mp3(
            tmp_path, title="My Song", artist="My Artist",
            album="My Album", genre="Jazz", date="2023", tracknumber="3",
        )
        tags = extract_audio_tags(mp3)
        assert tags["title"] == "My Song"
        assert tags["artist"] == "My Artist"
        assert tags["album"] == "My Album"
        assert tags["genre"] == "Jazz"
        assert tags["date"] == "2023"
        assert tags["tracknumber"] == "3"
        assert tags["format_name"] == "MP3"

    @pytest.mark.skipif(
        not Path(__file__).parent.parent.joinpath(".venv").exists(),
        reason="needs pydub+ffmpeg for FLAC generation",
    )
    def test_flac_tags(self, tmp_path):
        flac = _make_test_flac(
            tmp_path, title="Flac Track", artist="Flac Artist", album="Flac Album",
        )
        tags = extract_audio_tags(flac)
        assert tags["title"] == "Flac Track"
        assert tags["artist"] == "Flac Artist"
        assert tags["album"] == "Flac Album"

    def test_invalid_file_raises(self):
        with pytest.raises(ValueError, match="Could not parse audio|Unrecognised audio"):
            extract_audio_tags(b"not audio data at all")

    def test_bytes_input(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path)
        raw = mp3.read_bytes()
        tags = extract_audio_tags(raw)
        assert tags["title"] == "Test Song"

    def test_stream_input(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path)
        stream = io.BytesIO(mp3.read_bytes())
        tags = extract_audio_tags(stream)
        assert tags["artist"] == "Test Artist"


# ---------------------------------------------------------------------------
# Tests: extract_path_metadata
# ---------------------------------------------------------------------------

class TestExtractPathMetadata:
    def test_flat_collection(self, tmp_path):
        file = tmp_path / "song.mp3"
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_relative"] == "song.mp3"
        assert meta["path_directories"] == []
        assert "path_artist" not in meta

    def test_artist_album(self, tmp_path):
        file = tmp_path / "ABBA" / "Arrival" / "song.mp3"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_artist"] == "ABBA"
        assert meta["path_album"] == "Arrival"

    def test_genre_artist_album(self, tmp_path):
        file = tmp_path / "Folk" / "Roger Whittaker" / "The Best Of" / "track.flac"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_genre"] == "Folk"
        assert meta["path_artist"] == "Roger Whittaker"
        assert meta["path_album"] == "The Best Of"

    def test_year_in_path(self, tmp_path):
        file = tmp_path / "1999 - ABBA Gold" / "song.mp3"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_year"] == "1999"

    def test_artist_only(self, tmp_path):
        file = tmp_path / "Pink Floyd" / "song.mp3"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"")
        meta = extract_path_metadata(file, tmp_path)
        assert meta["path_artist"] == "Pink Floyd"
        assert "path_album" not in meta


# ---------------------------------------------------------------------------
# Tests: _detect_mismatches
# ---------------------------------------------------------------------------

class TestDetectMismatches:
    def test_no_mismatches(self):
        tags = {"artist": "ABBA", "album": "Arrival", "genre": "Pop"}
        path = {"path_artist": "ABBA", "path_album": "Arrival", "path_genre": "Pop"}
        assert _detect_mismatches(tags, path) == []

    def test_artist_mismatch(self):
        tags = {"artist": "Ozzy Osbourne", "album": "", "genre": ""}
        path = {"path_artist": "Bee Gees"}
        mm = _detect_mismatches(tags, path)
        assert len(mm) == 1
        assert "Ozzy Osbourne" in mm[0]
        assert "Bee Gees" in mm[0]

    def test_album_mismatch(self):
        tags = {"artist": "", "album": "Greatest Hits", "genre": ""}
        path = {"path_album": "Live Collection"}
        mm = _detect_mismatches(tags, path)
        assert len(mm) == 1
        assert "Greatest Hits" in mm[0]

    def test_genre_mismatch(self):
        tags = {"artist": "", "album": "", "genre": "Country"}
        path = {"path_genre": "Rock"}
        mm = _detect_mismatches(tags, path)
        assert len(mm) == 1
        assert "Country" in mm[0]

    def test_multiple_mismatches(self):
        tags = {"artist": "Wrong Artist", "album": "Wrong Album", "genre": "Wrong Genre"}
        path = {"path_artist": "Right Artist", "path_album": "Right Album", "path_genre": "Right Genre"}
        mm = _detect_mismatches(tags, path)
        assert len(mm) == 3

    def test_empty_tags_no_mismatch(self):
        tags = {"artist": "", "album": "", "genre": ""}
        path = {"path_artist": "Some Artist"}
        assert _detect_mismatches(tags, path) == []

    def test_case_insensitive(self):
        tags = {"artist": "abba", "album": "", "genre": ""}
        path = {"path_artist": "ABBA"}
        assert _detect_mismatches(tags, path) == []


# ---------------------------------------------------------------------------
# Tests: audio_tags_to_markdown
# ---------------------------------------------------------------------------

class TestAudioTagsToMarkdown:
    def test_basic_output(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path, title="Hello", artist="World")
        md = audio_tags_to_markdown(mp3)
        assert "# Hello" in md
        assert "**Artist:** World" in md
        assert "## Tags" in md
        assert "## Audio Properties" in md

    def test_custom_heading(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path)
        md = audio_tags_to_markdown(mp3, heading="Custom Title")
        assert "# Custom Title" in md

    def test_path_metadata_section(self, tmp_path):
        file = tmp_path / "Rock" / "Led Zeppelin" / "IV" / "track.mp3"
        file.parent.mkdir(parents=True)
        # Create a real MP3 in the right location
        real_mp3 = _make_test_mp3(tmp_path, filename="tmp.mp3")
        import shutil
        shutil.copy2(str(real_mp3), str(file))

        path_meta = extract_path_metadata(file, tmp_path)
        md = audio_tags_to_markdown(file, path_metadata=path_meta)
        assert "## Path Metadata" in md
        assert "**Genre (from path):** Rock" in md
        assert "**Artist (from path):** Led Zeppelin" in md

    def test_mismatch_section(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path, artist="Ozzy Osbourne")
        path_meta = {"path_artist": "Bee Gees", "path_relative": "x.mp3", "path_directories": ["Bee Gees"]}
        md = audio_tags_to_markdown(mp3, path_metadata=path_meta)
        assert "### Tag vs. Path Mismatches" in md
        assert "Ozzy Osbourne" in md
        assert "Bee Gees" in md


# ---------------------------------------------------------------------------
# Tests: MusicPlugin
# ---------------------------------------------------------------------------

class TestMusicPlugin:
    def test_init_without_root_path(self):
        # root_path is optional — set dynamically by the KB tab
        plugin = MusicPlugin({})
        assert plugin.validate_config() is False

    def test_validate_config_false_when_missing(self):
        plugin = MusicPlugin({"root_path": "/nonexistent/path/xyz"})
        assert plugin.validate_config() is False

    def test_validate_config_true_when_exists(self, tmp_path):
        plugin = MusicPlugin({"root_path": str(tmp_path)})
        assert plugin.validate_config() is True

    def test_discover_documents_yields_audio_files(self, tmp_path):
        # Create test audio files
        _make_test_mp3(tmp_path, "song1.mp3")
        _make_test_mp3(tmp_path, "song2.mp3")
        _make_test_flac(tmp_path, "track.flac")
        (tmp_path / "readme.txt").write_text("not audio")

        plugin = MusicPlugin({"root_path": str(tmp_path)})
        found = list(plugin.discover_documents())
        names = {f.name for f in found}
        assert "song1.mp3" in names
        assert "song2.mp3" in names
        assert "track.flac" in names
        assert "readme.txt" not in names

    def test_discover_documents_recursive(self, tmp_path):
        sub = tmp_path / "Artist" / "Album"
        sub.mkdir(parents=True)
        _make_test_mp3(sub, "deep.mp3")

        plugin = MusicPlugin({"root_path": str(tmp_path)})
        found = list(plugin.discover_documents())
        assert any(f.name == "deep.mp3" for f in found)

    def test_discover_empty_when_no_audio(self, tmp_path):
        (tmp_path / "readme.txt").write_text("no audio here")
        plugin = MusicPlugin({"root_path": str(tmp_path)})
        assert list(plugin.discover_documents()) == []

    def test_load_document_extracts_tags(self, tmp_path):
        mp3 = _make_test_mp3(
            tmp_path, "track.mp3",
            title="Loaded Song", artist="Loaded Artist", album="Loaded Album",
        )
        plugin = MusicPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(mp3)

        assert doc.source_type == "music"
        assert "Loaded Song" in doc.content
        assert "Loaded Artist" in doc.content
        assert doc.plugin_metadata["title"] == "Loaded Song"
        assert doc.plugin_metadata["artist"] == "Loaded Artist"
        assert doc.plugin_metadata["album"] == "Loaded Album"

    def test_process_file_defers_non_audio(self, tmp_path):
        text_file = tmp_path / "notes.txt"
        text_file.write_text("generic notes")
        plugin = MusicPlugin({"root_path": str(tmp_path)})

        assert plugin.process_file(text_file) is None

    def test_load_document_includes_path_metadata(self, tmp_path):
        sub = tmp_path / "Jazz" / "Miles Davis" / "Kind of Blue"
        sub.mkdir(parents=True)
        mp3 = _make_test_mp3(sub, "01 - So What.mp3")

        plugin = MusicPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(mp3)

        assert "## Path Metadata" in doc.content
        assert doc.plugin_metadata["path_genre"] == "Jazz"
        assert doc.plugin_metadata["path_artist"] == "Miles Davis"
        assert doc.plugin_metadata["path_album"] == "Kind of Blue"

    def test_load_document_flags_mismatch(self, tmp_path):
        sub = tmp_path / "Bee Gees"
        sub.mkdir(parents=True)
        mp3 = _make_test_mp3(sub, "stayin_alive.mp3", artist="Ozzy Osbourne")

        plugin = MusicPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(mp3)

        assert "Tag vs. Path Mismatches" in doc.content
        assert "Ozzy Osbourne" in doc.content
        assert "Bee Gees" in doc.content

    def test_load_document_metadata_is_scalar(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path, "test.mp3")
        plugin = MusicPlugin({"root_path": str(tmp_path)})
        doc = plugin.load_document(mp3)

        for key, value in doc.plugin_metadata.items():
            assert isinstance(value, (str, int, float, bool)) or value is None, \
                f"Metadata key {key!r} has non-scalar value: {type(value).__name__}"

    def test_source_type_configurable(self, tmp_path):
        mp3 = _make_test_mp3(tmp_path, "test.mp3")
        plugin = MusicPlugin({"root_path": str(tmp_path), "source_type": "audio_collection"})
        doc = plugin.load_document(mp3)
        assert doc.source_type == "audio_collection"


# ---------------------------------------------------------------------------
# Tests: Plugin registry integration
# ---------------------------------------------------------------------------

class TestMusicPluginRegistry:
    def test_music_in_built_in_plugins(self):
        from src.plugins.registry import PluginRegistry
        assert "music_collection" in PluginRegistry.BUILT_IN_PLUGINS

    def test_register_music_plugin(self, tmp_path):
        from src.plugins.registry import PluginRegistry
        registry = PluginRegistry.__new__(PluginRegistry)
        registry.config_path = tmp_path / "ingestion_plugins.json"
        registry.plugins = {}
        registry.plugin_configs = {}
        registry.tool_policies = {}

        registry.register_plugin_config("my_music", {
            "plugin_type": "music_collection",
            "enabled": True,
            "config": {"root_path": str(tmp_path)},
        })

        assert "my_music" in registry.plugins
        assert isinstance(registry.plugins["my_music"], MusicPlugin)


# ---------------------------------------------------------------------------
# Tests: Large collection efficiency (generator)
# ---------------------------------------------------------------------------

class TestMusicPluginEfficiency:
    def test_generator_yields_lazily(self, tmp_path):
        """Verify the plugin uses a generator, not a list."""
        for i in range(50):
            _make_test_mp3(tmp_path, f"track_{i:03d}.mp3")

        plugin = MusicPlugin({"root_path": str(tmp_path)})
        gen = plugin.discover_documents()

        # Should be a generator
        import types
        assert isinstance(gen, types.GeneratorType)

        # Can iterate without loading all into memory
        count = 0
        for _ in gen:
            count += 1
        assert count == 50
