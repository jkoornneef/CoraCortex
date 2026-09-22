import json
import sqlite3
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore
from src.config import AppConfig, WebServerConfig
from src.main import PersonalAssistant


def test_web_http_endpoint_handles_chat_and_health(tmp_path: Path):
    with ConversationStore(tmp_path / "conversation.db") as store:
        service = ConversationService(store, lambda content, history: f"answer: {content}")
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(f"{base_url}/health") as response:
                health = json.loads(response.read())
                assert health["status"] == "ok"
                assert "uptime_seconds" in health
                assert "subsystems" in health

            request = Request(
                f"{base_url}/chat",
                data=json.dumps({
                    "conversation_id": "browser",
                    "message_id": "one",
                    "message": "hello",
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request) as response:
                payload = json.loads(response.read())
            assert payload["answer"] == "answer: hello"
            assert payload["duplicate"] is False
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def test_personal_assistant_starts_web_health_server(tmp_path: Path):
    config = AppConfig(
        kb_root=tmp_path / "kb",
        wiki_root=tmp_path / "wiki",
        data_root=tmp_path / "data",
        vector_db_path=tmp_path / "data" / "chroma.db",
        metadata_db_path=tmp_path / "data" / "metadata.db",
        conversation_db_path=tmp_path / "data" / "conversations.db",
        task_root=tmp_path / "tasks",
        web_server=WebServerConfig(host="127.0.0.1", port=0),
    )
    config.ensure_directories()
    sqlite3.connect(config.metadata_db_path).close()

    assistant = object.__new__(PersonalAssistant)
    assistant.config = config
    assistant.web_chat = WebChatAdapter(
        ConversationService(ConversationStore(tmp_path / "conv.db"), lambda content, history: f"answer: {content}"),
        "owner",
    )
    assistant.task_scheduler = type(
        "StubScheduler",
        (),
        {"_running": True, "_scheduler": type("StubAPS", (), {"get_jobs": lambda self: []})()},
    )()
    assistant.web_api_server = None
    assistant._web_api_thread = None

    try:
        assistant.start_web_api_server()
        assert assistant.web_api_server is not None
        base_url = f"http://127.0.0.1:{assistant.web_api_server.server_address[1]}"
        with urlopen(f"{base_url}/health") as response:
            health = json.loads(response.read())
            assert health["status"] == "ok"
    finally:
        assistant.stop_web_api_server()


class TestCORS:
    @staticmethod
    def _start(tmp_path: Path, **kwargs):
        """Spin up a web server backed by a stub conversation service."""
        service = ConversationService(
            ConversationStore(tmp_path / "conv.db"),
            lambda content, history: f"answer: {content}",
        )
        server = create_web_server(WebChatAdapter(service, "owner"), port=0, **kwargs)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        return server, thread, base_url

    @staticmethod
    def _stop(server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    def test_cors_preflight_and_headers_default_wildcard(self, tmp_path: Path):
        server, thread, base = self._start(tmp_path)  # allowed_origins defaults to ["*"]
        try:
            preflight = Request(
                f"{base}/chat",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
                method="OPTIONS",
            )
            with urlopen(preflight) as response:
                assert response.status == 204
                assert response.headers["Access-Control-Allow-Origin"] == "*"
                assert "POST" in response.headers["Access-Control-Allow-Methods"]
                assert "Content-Type" in response.headers["Access-Control-Allow-Headers"]

            # Regular responses also carry the CORS header.
            health_req = Request(f"{base}/health", headers={"Origin": "http://localhost:5173"})
            with urlopen(health_req) as response:
                assert response.headers["Access-Control-Allow-Origin"] == "*"
        finally:
            self._stop(server, thread)

    def test_cors_restricted_origin_allow_and_deny(self, tmp_path: Path):
        server, thread, base = self._start(
            tmp_path, allowed_origins=["http://localhost:5173"],
        )
        try:
            # Allowed origin is echoed back.
            ok = Request(f"{base}/health", headers={"Origin": "http://localhost:5173"})
            with urlopen(ok) as response:
                assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"

            # Disallowed origin gets no CORS header (browser will block).
            denied = Request(f"{base}/health", headers={"Origin": "http://evil.example"})
            with urlopen(denied) as response:
                assert response.headers.get("Access-Control-Allow-Origin") is None

            # Non-CORS request (no Origin) also gets no header.
            with urlopen(f"{base}/health") as response:
                assert response.headers.get("Access-Control-Allow-Origin") is None
        finally:
            self._stop(server, thread)

    def test_cors_disabled_with_empty_allow_list(self, tmp_path: Path):
        server, thread, base = self._start(tmp_path, allowed_origins=[])
        try:
            preflight = Request(
                f"{base}/chat",
                headers={"Origin": "http://localhost:5173"},
                method="OPTIONS",
            )
            with urlopen(preflight) as response:
                assert response.status == 204
                assert response.headers.get("Access-Control-Allow-Origin") is None

            req = Request(f"{base}/health", headers={"Origin": "http://localhost:5173"})
            with urlopen(req) as response:
                assert response.headers.get("Access-Control-Allow-Origin") is None
        finally:
            self._stop(server, thread)
