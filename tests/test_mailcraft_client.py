import json
import subprocess

import pytest

from src.mailcraft.client import MailCraftClient, MailCraftError


def _responses(result):
    return "\n".join(
        json.dumps(response)
        for response in (
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {"jsonrpc": "2.0", "id": 2, "result": result},
        )
    )


def test_read_only_request_uses_existing_mcp_bridge(monkeypatch):
    def run(command, **kwargs):
        requests = [json.loads(line) for line in kwargs["input"].splitlines()]
        assert command == ["mailcraft-cli", "mcp", "--connect", "127.0.0.1:7991"]
        assert requests[2]["params"] == {"name": "list_tasks", "arguments": {"filter": "all"}}
        return subprocess.CompletedProcess(command, 0, _responses({
            "content": [{"type": "text", "text": '{"tasks": []}'}],
            "isError": False,
        }), "")

    monkeypatch.setattr(subprocess, "run", run)
    assert MailCraftClient("mailcraft-cli").call("list_tasks", {"filter": "all"}) == {"tasks": []}


def test_refuses_arbitrary_commands():
    client = MailCraftClient("mailcraft-cli")
    with pytest.raises(ValueError):
        client.call("execute", {"command": "mail.delete"})
    with pytest.raises(ValueError):
        client.export_message(True)


def test_execute_rejects_unknown_mutation():
    client = MailCraftClient("mailcraft-cli")
    with pytest.raises(ValueError):
        client.execute("message.delete", {"id": 1})


@pytest.mark.parametrize(
    "stdout",
    [
        _responses({"content": [{"type": "text", "text": "refused"}], "isError": True}),
        _responses({"content": [{"type": "text", "text": "not json"}]}),
        '{"id": 2, "result": {}}',
    ],
)
def test_invalid_or_failed_responses_raise(monkeypatch, stdout):
    monkeypatch.setattr(
        subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout, ""),
    )
    with pytest.raises(MailCraftError):
        MailCraftClient("mailcraft-cli").call("status")


def test_timeout_raises(monkeypatch):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(MailCraftError):
        MailCraftClient("mailcraft-cli").call("status")
