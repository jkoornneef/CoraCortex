# agent_test_gpu.py — run while server is up
# Iterate loop for agent
# 1. ensure server up  →  curl http://127.0.0.1:8765/health
# 2. optional clean slate  →  reset_for_shopping_testing.bat  (or trip equivalent)
# 3. run agent script  →  .venv\Scripts\python.exe agent_test_gpu.py
# 4. inspect answer / choice payload
# 5. if wrong: fix code, restart server, re-run (same CONV id continues the thread)
# Key points:
# - Same conversation_id across restarts = continuous thread — so you can reproduce a bug, restart with a fix, and pick up mid-dialogue.
# - Unique conversation_id per test scenario = clean slate without wiping the DB (safer than always running the reset bat).
# - Choices are answered by opaque ref, never by label or ordinal — the server resolves against the exact list it offered.
# - The existing scripts/check_progress_live.py shows the pattern for spinning up an in-process server + fake responder if you want unit-level integration without the full app.


import httpx, sys
BASE = "http://127.0.0.1:8765"
CONV = "agent-test-gpu"  # unique per run so you don't inherit history
def send(msg):
    r = httpx.post(f"{BASE}/chat", json={"conversation_id": CONV, "message": msg}, timeout=300)
    r.raise_for_status()
    return r.json()
def answer_choice(ref):
    r = httpx.post(f"{BASE}/chat/choice", json={"conversation_id": CONV, "ref": ref}, timeout=300)
    r.raise_for_status()
    return r.json()
# Turn 1
r1 = send("I want to buy a graphics card")
print("A1:", r1["answer"])
# assert "vram" in r1["answer"].lower() or r1.get("choice")  # whatever you expect
# Turn 2
r2 = send("12gb")
print("A2:", r2["answer"])
# BUG trigger: "There is a stop at your destination" → wrong skill routed
# If a stacked-choice came back:
choice = r2.get("choice")
if choice:
    print("Q:", choice["question"])
    for i, o in enumerate(choice["options"], 1):
        print(f"  [{i}] {o['label']}  ref={o['id']}")
    # answer with the opaque ref:
    r3 = answer_choice(choice["options"][0]["id"])
    print("A3:", r3["answer"])

