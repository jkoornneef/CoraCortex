"""Live check: fire a real chat over the JSON API and poll GET /status.

Not part of the test suite — a manual smoke check that the progress store
actually updates while a turn is in flight, which unit tests with a stubbed
responder cannot prove.  Lives in scripts/ so it is not collected by pytest.
"""

import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore
from src.core.progress import ProgressStage, current_set, progress_tracker


def responder(content, history):
    """Mimics _answer_impl's stage sequence with visible delays."""
    with progress_tracker.begin("owner:api:live"):
        for stage, detail in [
            (ProgressStage.UNDERSTANDING, ""),
            (ProgressStage.RECALLING, ""),
            (ProgressStage.SEARCHING, "3 sources"),
            (ProgressStage.WRITING, ""),
        ]:
            current_set(stage, detail)
            time.sleep(0.3)
    return "answer: " + content


def main() -> int:
    tmp = tempfile.mkdtemp()
    with ConversationStore(os.path.join(tmp, "c.db")) as store:
        service = ConversationService(store, responder)
        server = create_web_server(WebChatAdapter(service, "owner"), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        result = {}
        try:
            def do_chat():
                req = urllib.request.Request(
                    f"{base}/chat",
                    data=json.dumps({
                        "conversation_id": "live",
                        "message_id": "m1",
                        "message": "weather in Toronto",
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                result["resp"] = json.loads(urllib.request.urlopen(req).read())

            chat_thread = threading.Thread(target=do_chat)
            chat_thread.start()

            seen = []
            for _ in range(20):
                time.sleep(0.15)
                with urllib.request.urlopen(f"{base}/status") as r:
                    s = json.loads(r.read())
                tag = (s.get("stage"), s.get("detail", ""))
                if not seen or seen[-1] != tag:
                    seen.append(tag)
                    print(
                        f"  polled: active={s.get('active')} "
                        f"stage={s.get('stage')} detail={s.get('detail')!r}"
                    )
            chat_thread.join(timeout=5)
            print()
            print("chat answer:", result["resp"]["answer"])
            print("distinct stages a poller observed:",
                  [x[0] for x in seen])
            ok = len([x for x in seen if x[0] not in (None, "done")]) >= 3
            print("VERDICT:", "PASS" if ok else "FAIL — badge did not update live")
            return 0 if ok else 1
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
