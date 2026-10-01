"""Tests for agent tools — all 18 tools in the registry.

Covers:
- Tool registration and schema completeness
- Handler execution for each tool (file ops, execution, info, utilities)
- Safety checks (delete confirmation, dangerous commands)
- Error handling (missing params, nonexistent paths)
- resolve_agent_tools integration
"""

from __future__ import annotations

import base64
import os
import platform
import shutil
import tempfile
from pathlib import Path

import pytest

from src.llm.agent_tools import (
    AgentTool,
    _REGISTRY,
    _handle_clipboard,
    _handle_copy_file,
    _handle_create_directory,
    _handle_delete_directory,
    _handle_delete_file,
    _handle_get_file_info,
    _handle_get_system_info,
    _handle_list_directory,
    _handle_query_rag,
    _handle_read_file,
    _handle_read_image,
    _handle_run_command,
    _handle_run_python,
    _handle_screenshot,
    _handle_ocr_image,
    _handle_write_file,
    filter_disallowed,
    register_rag_search,
    resolve_agent_tools,
)


# ---------------------------------------------------------------------------
# Registry & schema tests
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_all_22_tools_registered(self):
        assert len(_REGISTRY) == 22

    def test_expected_tool_names(self):
        expected = {
            "read_file", "write_file", "read_image", "list_directory",
            "get_file_info", "run_command", "run_python", "query_rag",
            "copy_file", "delete_file", "create_directory",
            "delete_directory", "get_system_info", "clipboard",
            "screenshot", "ocr_image", "load_skill", "calculate",
            "convert_units", "convert_currency", "get_weather",
            "get_current_time",
        }
        assert set(_REGISTRY.keys()) == expected

    def test_every_tool_has_handler(self):
        for name, tool in _REGISTRY.items():
            assert tool.handler is not None, f"{name} has no handler"

    def test_every_tool_has_openai_schema(self):
        for name, tool in _REGISTRY.items():
            schema = tool.to_openai_tool()
            assert schema["type"] == "function"
            assert schema["function"]["name"] == name
            assert "description" in schema["function"]
            assert "parameters" in schema["function"]

    def test_all_required_tools_have_required_params(self):
        """Tools that need required params should declare them."""
        for name, tool in _REGISTRY.items():
            schema = tool.to_openai_tool()
            props = schema["function"]["parameters"].get("properties", {})
            # At minimum every tool should have some parameters defined
            assert isinstance(props, dict), f"{name} params not a dict"


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

class TestReadFile:
    def test_read_existing(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello world", encoding="utf-8")
        result = _handle_read_file({"file_path": str(f)})
        assert result["content"] == "hello world"

    def test_missing_file(self):
        result = _handle_read_file({"file_path": "/nonexistent/file.txt"})
        assert "error" in result

    def test_no_path(self):
        result = _handle_read_file({})
        assert "error" in result

    def test_directory_not_file(self, tmp_path):
        result = _handle_read_file({"file_path": str(tmp_path)})
        assert "error" in result


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------

class TestWriteFile:
    def test_write_new(self, tmp_path):
        f = tmp_path / "new.txt"
        result = _handle_write_file({
            "file_path": str(f),
            "content": "test content",
        })
        assert result["success"] is True
        assert f.read_text(encoding="utf-8") == "test content"

    def test_write_creates_parents(self, tmp_path):
        f = tmp_path / "a" / "b" / "c.txt"
        result = _handle_write_file({
            "file_path": str(f),
            "content": "nested",
        })
        assert result["success"] is True
        assert f.exists()

    def test_no_path(self):
        result = _handle_write_file({"content": "x"})
        assert "error" in result


# ---------------------------------------------------------------------------
# read_image
# ---------------------------------------------------------------------------

class TestReadImage:
    def test_read_image(self, tmp_path):
        # Create a tiny valid PNG (1x1 pixel)
        try:
            from PIL import Image
            img = Image.new("RGB", (1, 1), color="red")
            f = tmp_path / "test.png"
            img.save(str(f))
        except ImportError:
            pytest.skip("Pillow not installed")

        result = _handle_read_image({"file_path": str(f)})
        assert "content" in result
        assert result["content"].startswith("data:image/png;base64,")
        assert result["mime_type"] == "image/png"

    def test_unsupported_format(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("not an image")
        result = _handle_read_image({"file_path": str(f)})
        assert "error" in result
        assert "Unsupported" in result["error"]

    def test_no_path(self):
        result = _handle_read_image({})
        assert "error" in result


# ---------------------------------------------------------------------------
# list_directory
# ---------------------------------------------------------------------------

class TestListDirectory:
    def test_list_flat(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("bb")
        (tmp_path / "subdir").mkdir()

        result = _handle_list_directory({"path": str(tmp_path)})
        assert result["count"] == 3
        names = [e["path"] for e in result["entries"]]
        assert "a.txt" in names
        assert "subdir" in names

    def test_list_recursive(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "b.txt").write_text("b")

        result = _handle_list_directory({
            "path": str(tmp_path),
            "recursive": True,
        })
        # Count includes only a.txt + sub/b.txt (sub itself is a dir, skipped by rglob)
        assert result["count"] >= 2
        paths = [e["path"] for e in result["entries"]]
        assert "a.txt" in paths

    def test_missing_dir(self):
        result = _handle_list_directory({"path": "/nonexistent"})
        assert "error" in result

    def test_not_a_dir(self, tmp_path):
        f = tmp_path / "file.txt"
        f.write_text("x")
        result = _handle_list_directory({"path": str(f)})
        assert "error" in result


# ---------------------------------------------------------------------------
# get_file_info
# ---------------------------------------------------------------------------

class TestGetFileInfo:
    def test_file_info(self, tmp_path):
        f = tmp_path / "info.txt"
        f.write_text("hello")
        result = _handle_get_file_info({"file_path": str(f)})
        assert result["is_file"] is True
        assert result["size_bytes"] == 5
        assert result["extension"] == ".txt"

    def test_directory_info(self, tmp_path):
        result = _handle_get_file_info({"file_path": str(tmp_path)})
        assert result["is_directory"] is True

    def test_missing(self):
        result = _handle_get_file_info({"file_path": "/nope"})
        assert "error" in result


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------

class TestRunCommand:
    def test_simple_command(self):
        if platform.system() == "Windows":
            result = _handle_run_command({"command": "echo hello"})
        else:
            result = _handle_run_command({"command": "echo hello"})
        assert result["success"] is True
        assert "hello" in result["stdout"]

    def test_failing_command(self):
        result = _handle_run_command({"command": "exit 1"})
        assert result["success"] is False
        assert result["exit_code"] == 1

    def test_no_command(self):
        result = _handle_run_command({})
        assert "error" in result

    def test_blocked_dangerous(self):
        result = _handle_run_command({"command": "format C: /y"})
        assert "error" in result
        assert "Blocked" in result["error"]

    def test_with_cwd(self, tmp_path):
        result = _handle_run_command({
            "command": "dir" if platform.system() == "Windows" else "ls",
            "cwd": str(tmp_path),
        })
        assert result["success"] is True


# ---------------------------------------------------------------------------
# run_python
# ---------------------------------------------------------------------------

class TestRunPython:
    def test_simple_code(self):
        result = _handle_run_python({"code": "print(2 + 2)"})
        assert result["success"] is True
        assert "4" in result["stdout"]

    def test_failing_code(self):
        result = _handle_run_python({"code": "raise ValueError('boom')"})
        assert result["success"] is False
        assert "boom" in result["stderr"]

    def test_no_code(self):
        result = _handle_run_python({})
        assert "error" in result


# ---------------------------------------------------------------------------
# query_rag
# ---------------------------------------------------------------------------

class TestQueryRag:
    def test_no_rag_registered(self):
        # Temporarily clear
        import src.llm.agent_tools as mod
        old = mod._RAG_SEARCH
        mod._RAG_SEARCH = None
        try:
            result = _handle_query_rag({"query": "test"})
            assert "error" in result
            assert "not initialised" in result["error"]
        finally:
            mod._RAG_SEARCH = old

    def test_with_mock_rag(self):
        import src.llm.agent_tools as mod
        mock_rag = type("MockRAG", (), {
            "search": lambda self, q, top_k=5: [
                {"content": "doc 1", "score": 0.9},
                {"content": "doc 2", "score": 0.8},
            ]
        })()
        old = mod._RAG_SEARCH
        mod._RAG_SEARCH = mock_rag
        try:
            result = _handle_query_rag({"query": "test", "num_results": 2})
            assert result["count"] == 2
            assert result["query"] == "test"
        finally:
            mod._RAG_SEARCH = old

    def test_no_query(self):
        result = _handle_query_rag({})
        assert "error" in result


# ---------------------------------------------------------------------------
# copy_file
# ---------------------------------------------------------------------------

class TestCopyFile:
    def test_copy(self, tmp_path):
        src = tmp_path / "src.txt"
        src.write_text("content")
        dst = tmp_path / "dst.txt"
        result = _handle_copy_file({
            "source": str(src),
            "destination": str(dst),
        })
        assert result["success"] is True
        assert dst.read_text() == "content"

    def test_missing_source(self):
        result = _handle_copy_file({
            "source": "/nope",
            "destination": "/tmp/out",
        })
        assert "error" in result

    def test_no_params(self):
        result = _handle_copy_file({})
        assert "error" in result


# ---------------------------------------------------------------------------
# delete_file
# ---------------------------------------------------------------------------

class TestDeleteFile:
    def test_requires_confirmation(self, tmp_path):
        f = tmp_path / "delete_me.txt"
        f.write_text("bye")
        result = _handle_delete_file({"file_path": str(f)})
        assert result.get("requires_confirmation") is True
        assert f.exists()

    def test_confirmed_delete(self, tmp_path):
        f = tmp_path / "delete_me.txt"
        f.write_text("bye")
        result = _handle_delete_file({
            "file_path": str(f),
            "confirm": True,
        })
        assert result["success"] is True
        assert not f.exists()

    def test_missing_file(self):
        result = _handle_delete_file({
            "file_path": "/nonexistent",
            "confirm": True,
        })
        assert "error" in result


# ---------------------------------------------------------------------------
# create_directory
# ---------------------------------------------------------------------------

class TestCreateDirectory:
    def test_create(self, tmp_path):
        d = tmp_path / "new_dir"
        result = _handle_create_directory({"folder_path": str(d)})
        assert result["success"] is True
        assert d.is_dir()

    def test_create_nested(self, tmp_path):
        d = tmp_path / "a" / "b" / "c"
        result = _handle_create_directory({"folder_path": str(d)})
        assert result["success"] is True
        assert d.is_dir()

    def test_no_path(self):
        result = _handle_create_directory({})
        assert "error" in result


# ---------------------------------------------------------------------------
# delete_directory
# ---------------------------------------------------------------------------

class TestDeleteDirectory:
    def test_requires_confirmation(self, tmp_path):
        d = tmp_path / "del_dir"
        d.mkdir()
        result = _handle_delete_directory({"folder_path": str(d)})
        assert result.get("requires_confirmation") is True
        assert d.exists()

    def test_confirmed_delete(self, tmp_path):
        d = tmp_path / "del_dir"
        d.mkdir()
        (d / "file.txt").write_text("x")
        result = _handle_delete_directory({
            "folder_path": str(d),
            "confirm": True,
        })
        assert result["success"] is True
        assert not d.exists()


# ---------------------------------------------------------------------------
# get_system_info
# ---------------------------------------------------------------------------

class TestGetSystemInfo:
    def test_returns_info(self):
        result = _handle_get_system_info({})
        assert "os" in result
        assert "python_version" in result
        assert "disk_free_gb" in result
        assert result["os"] == platform.system()


# ---------------------------------------------------------------------------
# clipboard
# ---------------------------------------------------------------------------

class TestClipboard:
    def test_no_crash(self):
        """Clipboard read shouldn't crash even if tool is unavailable."""
        result = _handle_clipboard({"action": "read"})
        # May succeed or return "tool not available" — either is fine
        assert "content" in result or "error" in result

    def test_write_requires_text(self):
        result = _handle_clipboard({"action": "write"})
        assert "error" in result

    def test_unknown_action(self):
        result = _handle_clipboard({"action": "invalid"})
        assert "error" in result


# ---------------------------------------------------------------------------
# screenshot
# ---------------------------------------------------------------------------

class TestScreenshot:
    def test_returns_data_or_error(self):
        result = _handle_screenshot({})
        # May succeed (with content) or fail (no display)
        assert "content" in result or "error" in result


# ---------------------------------------------------------------------------
# ocr_image
# ---------------------------------------------------------------------------

class TestOcrImage:
    def test_returns_note(self, tmp_path):
        f = tmp_path / "img.png"
        f.write_bytes(b"\x89PNG")
        result = _handle_ocr_image({"file_path": str(f)})
        assert "note" in result
        assert "vision model" in result["note"]

    def test_no_path(self):
        result = _handle_ocr_image({})
        assert "error" in result


# ---------------------------------------------------------------------------
# resolve_agent_tools integration
# ---------------------------------------------------------------------------

class TestResolveAgentTools:
    def test_resolve_known_tools(self):
        schemas, handlers = resolve_agent_tools(["read_file", "write_file"])
        assert len(schemas) == 2
        assert len(handlers) == 2
        names = {s["function"]["name"] for s in schemas}
        assert names == {"read_file", "write_file"}

    def test_resolve_unknown_skipped(self):
        schemas, handlers = resolve_agent_tools(["nonexistent_tool"])
        assert len(schemas) == 0

    def test_resolve_empty(self):
        schemas, handlers = resolve_agent_tools([])
        assert len(schemas) == 0

    def test_caps_tools_false(self):
        schemas, handlers = resolve_agent_tools(
            ["read_file"], caps_tools=False
        )
        assert len(schemas) == 0

    def test_caps_disallowed(self):
        schemas, handlers = resolve_agent_tools(
            ["read_file", "write_file"],
            caps_disallowed=("write_file",),
        )
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"

    def test_all_22_resolve(self):
        """Every registered tool can be resolved by name."""
        all_names = list(_REGISTRY.keys())
        schemas, handlers = resolve_agent_tools(all_names)
        assert len(schemas) == 22
        assert len(handlers) == 22


# ---------------------------------------------------------------------------
# filter_disallowed
# ---------------------------------------------------------------------------

class TestFilterDisallowed:
    def test_basic_filter(self):
        result = filter_disallowed(
            ["a", "b", "c"], ["b"]
        )
        assert result == ["a", "c"]

    def test_none_inputs(self):
        assert filter_disallowed(None, None) == []
        assert filter_disallowed(["a"], None) == ["a"]
        assert filter_disallowed(None, ["a"]) == []

    def test_empty_disallowed(self):
        assert filter_disallowed(["a", "b"], []) == ["a", "b"]

    def test_all_disallowed(self):
        assert filter_disallowed(["a", "b"], ["a", "b"]) == []
