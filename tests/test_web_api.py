import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore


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
