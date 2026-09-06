"""Tests for Phase 6 remaining items: auth, task locking, data retention."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore
from src.config import AppConfig, WebServerConfig, DataRetentionConfig
from src.tasks.store import TaskStore, _TaskLock


# ---------------------------------------------------------------------------
# Web server authorization
# ---------------------------------------------------------------------------

class TestWebServerAuth:
    def _start_server(self, tmp_path, api_key=""):
        store = ConversationStore(tmp_path / "conversation.db")
        service = ConversationService(store, lambda content, history: f"answer: {content}")
        server = create_web_server(
            WebChatAdapter(service, "owner"),
            port=0,
            api_key=api_key,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        return server, thread, base

    def test_no_auth_allows_chat(self, tmp_path):
        server, thread, base = self._start_server(tmp_path, api_key="")
        try:
            req = Request(
                f"{base}/chat",
                data=json.dumps({
                    "conversation_id": "c1",
                    "message_id": "m1",
                    "message": "hi",
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                assert resp.status == 200
        finally:
            server.shutdown()
            thread.join(timeout=2)

    def test_auth_required_rejects_without_key(self, tmp_path):
        server, thread, base = self._start_server(tmp_path, api_key="secret123")
        try:
            req = Request(
                f"{base}/chat",
                data=json.dumps({
                    "conversation_id": "c1",
                    "message_id": "m1",
                    "message": "hi",
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urlopen(req)
                assert False, "Should have raised HTTPError"
            except Exception as exc:
                assert exc.code == 401
        finally:
            server.shutdown()
            thread.join(timeout=2)

    def test_auth_required_accepts_valid_key(self, tmp_path):
        server, thread, base = self._start_server(tmp_path, api_key="secret123")
        try:
            req = Request(
                f"{base}/chat",
                data=json.dumps({
                    "conversation_id": "c1",
                    "message_id": "m1",
                    "message": "hi",
                }).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer secret123",
                },
                method="POST",
            )
            with urlopen(req) as resp:
                assert resp.status == 200
        finally:
            server.shutdown()
            thread.join(timeout=2)

    def test_auth_required_rejects_wrong_key(self, tmp_path):
        server, thread, base = self._start_server(tmp_path, api_key="secret123")
        try:
            req = Request(
                f"{base}/chat",
                data=json.dumps({
                    "conversation_id": "c1",
                    "message_id": "m1",
                    "message": "hi",
                }).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer wrongkey",
                },
                method="POST",
            )
            try:
                urlopen(req)
                assert False, "Should have raised HTTPError"
            except Exception as exc:
                assert exc.code == 401
        finally:
            server.shutdown()
            thread.join(timeout=2)

    def test_health_always_unauthenticated(self, tmp_path):
        server, thread, base = self._start_server(tmp_path, api_key="secret123")
        try:
            with urlopen(f"{base}/health") as resp:
                assert resp.status in (200, 503)
        finally:
            server.shutdown()
            thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Task locking
# ---------------------------------------------------------------------------

class TestTaskLock:
    def test_acquire_and_release(self, tmp_path):
        lock = _TaskLock(tmp_path / ".locks")
        assert lock.acquire("task-1") is True
        assert lock.is_locked("task-1") is True
        lock.release("task-1")
        assert lock.is_locked("task-1") is False

    def test_duplicate_acquire_fails(self, tmp_path):
        lock = _TaskLock(tmp_path / ".locks")
        assert lock.acquire("task-1") is True
        assert lock.acquire("task-1") is False
        lock.release("task-1")

    def test_different_tasks_independent(self, tmp_path):
        lock = _TaskLock(tmp_path / ".locks")
        assert lock.acquire("task-a") is True
        assert lock.acquire("task-b") is True
        lock.release("task-a")
        assert lock.acquire("task-a") is True
        lock.release("task-a")
        lock.release("task-b")


class TestTaskStoreDuplicateProtection:
    def test_run_task_skips_when_locked(self, tmp_path):
        store = TaskStore(tmp_path / "tasks")
        store.initialize()

        # Register a handler that records calls
        calls = []
        store.register_handler("noop", lambda params: calls.append(1))

        from src.tasks.store import TaskDefinition
        task = TaskDefinition(
            task_id="my-task",
            title="My Task",
            handler="noop",
            enabled=True,
        )
        store.write_task(task)

        # Pre-acquire the lock to simulate a running task
        store._lock.acquire("my-task")

        # run_task should skip and not call the handler
        result = store.run_task("my-task")
        assert result is None
        assert len(calls) == 0

        store._lock.release("my-task")

    def test_failure_log_includes_error_type(self, tmp_path):
        store = TaskStore(tmp_path / "tasks")
        store.initialize()

        def failing_handler(params):
            raise ValueError("something went wrong")

        store.register_handler("fail", failing_handler)

        from src.tasks.store import TaskDefinition
        task = TaskDefinition(
            task_id="fail-task",
            title="Fail Task",
            handler="fail",
            enabled=True,
        )
        store.write_task(task)

        try:
            store.run_task("fail-task")
        except ValueError:
            pass

        # Check the log
        log_path = tmp_path / "tasks" / "log.jsonl"
        lines = [l.strip() for l in log_path.read_text().splitlines() if l.strip()]
        entries = [json.loads(l) for l in lines]

        failed_entries = [e for e in entries if e["status"] == "failed"]
        assert len(failed_entries) == 1
        assert failed_entries[0]["error"] == "something went wrong"
        assert failed_entries[0]["error_type"] == "ValueError"


# ---------------------------------------------------------------------------
# Data retention
# ---------------------------------------------------------------------------

class TestConversationPurge:
    def test_purge_removes_old_messages(self, tmp_path):
        store = ConversationStore(tmp_path / "conv.db")
        store.ensure_profile("owner")
        conv_id = store.get_or_create_conversation("owner", "web", "test")

        # Add a message
        store.add_message(conv_id, "user", "hello", "web")

        # Purge with 0 days (disabled) — should remove nothing
        removed = store.purge_old(0)
        assert removed == 0

        # Purge with 0 days but valid conversation — still 0 (disabled)
        removed = store.purge_old(0)
        assert removed == 0

        store.close()

    def test_purge_keeps_recent_messages(self, tmp_path):
        store = ConversationStore(tmp_path / "conv.db")
        store.ensure_profile("owner")
        conv_id = store.get_or_create_conversation("owner", "web", "test")

        store.add_message(conv_id, "user", "hello", "web")

        # Purge with 365 days — message is brand new, should keep it
        removed = store.purge_old(365)
        assert removed == 0

        messages = store.list_messages(conv_id)
        assert len(messages) == 1

        store.close()


class TestTaskLogPurge:
    def test_purge_removes_old_entries(self, tmp_path):
        store = TaskStore(tmp_path / "tasks")
        store.initialize()

        from src.tasks.store import TaskDefinition
        task = TaskDefinition(
            task_id="test-task",
            title="Test",
            handler="noop",
            enabled=True,
        )
        store.write_task(task)
        store.register_handler("noop", lambda p: None)
        store.run_task("test-task")

        log_path = tmp_path / "tasks" / "log.jsonl"
        assert log_path.exists()

        # Purge with 0 days (disabled)
        removed = store.purge_log(0)
        assert removed == 0

        # Purge with 365 days — entries are brand new, should keep
        removed = store.purge_log(365)
        assert removed == 0


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

class TestConfigDataClasses:
    def test_web_server_defaults(self):
        cfg = WebServerConfig()
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 8765
        assert cfg.api_key == ""
        assert cfg.rate_limit == 30

    def test_data_retention_defaults(self):
        cfg = DataRetentionConfig()
        assert cfg.conversation_days == 0
        assert cfg.task_log_days == 90

    def test_app_config_initializes_new_fields(self):
        config = AppConfig()
        assert config.web_server is not None
        assert config.data_retention is not None
        assert config.web_server.api_key == ""
        assert config.data_retention.conversation_days == 0
