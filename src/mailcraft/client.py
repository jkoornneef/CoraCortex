"""Read-only client for the MCP server supplied by MailCraft."""

from __future__ import annotations

import json
import subprocess
from typing import Any


class MailCraftError(RuntimeError):
    """MailCraft could not complete a request."""


class MailCraftClient:
    """Call MailCraft's stdio MCP bridge without granting write permissions."""

    def __init__(
        self,
        executable: str,
        *,
        endpoint: str = "127.0.0.1:7991",
        timeout: float = 30,
    ) -> None:
        self.executable = executable
        self.endpoint = endpoint
        self.timeout = timeout

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name not in {
            "status", "list_folders", "list_messages", "read_message",
            "list_events", "list_tasks", "send_message",
        }:
            raise ValueError(f"Unsupported MailCraft read operation: {name}")
        return self._call(name, arguments or {})

    def export_message(self, message_id: int) -> dict[str, Any]:
        if isinstance(message_id, bool) or not isinstance(message_id, int) or message_id <= 0:
            raise ValueError("MailCraft message ID must be a positive integer")
        return self._call(
            "execute", {"command": "file.exportMessage", "params": {"id": message_id}}
        )

    def execute(self, command: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if command not in {
            "calendar.get", "calendar.new", "calendar.edit", "calendar.delete",
            "tasks.new", "tasks.edit", "tasks.delete", "tasks.complete",
        }:
            raise ValueError(f"Unsupported MailCraft write operation: {command}")
        return self._call("execute", {"command": command, "params": params or {}})

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "CoraCortex", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        ]
        payload = "".join(json.dumps(request) + "\n" for request in requests)
        try:
            process = subprocess.run(
                [self.executable, "mcp", "--connect", self.endpoint],
                input=payload,
                capture_output=True,
                encoding="utf-8",
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MailCraftError(f"Could not run MailCraft MCP: {exc}") from exc
        if process.returncode:
            raise MailCraftError(f"MailCraft MCP exited with status {process.returncode}: {process.stderr.strip()}")
        try:
            responses = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
            initialization = next(item for item in responses if item.get("id") == 1)
            if "error" in initialization or "result" not in initialization:
                raise MailCraftError("MailCraft MCP initialization failed")
            response = next(item for item in responses if item.get("id") == 2)
            if "error" in response:
                raise MailCraftError(f"MailCraft MCP request failed: {response['error']}")
            result = response["result"]
            content = result["content"]
            if len(content) != 1 or content[0].get("type") != "text":
                raise MailCraftError("Unexpected MailCraft MCP response content")
            text = content[0]["text"]
            if result.get("isError"):
                raise MailCraftError(f"MailCraft request failed: {text}")
            data = json.loads(text)
        except (ValueError, KeyError, TypeError, StopIteration, IndexError) as exc:
            raise MailCraftError("Invalid response from MailCraft MCP") from exc
        if not isinstance(data, dict):
            raise MailCraftError("MailCraft MCP returned a non-object response")
        return data
