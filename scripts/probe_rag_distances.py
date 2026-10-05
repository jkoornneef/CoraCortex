"""Read-only probe: what cosine distances does a bad query actually score?

Run to calibrate the RAG relevance gate.  Does not write anything.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="backslashreplace")

import chromadb

client = chromadb.PersistentClient(path="./data/chroma.db")
col = client.get_or_create_collection(name="knowledge_base",
                                      metadata={"hnsw:space": "cosine"})
print("collection count:", col.count())

QUERIES = [
    ("BAD  (should match nothing)", "I need to buy a new graphics card under $600"),
    ("GOOD (trip)", "What should I pack for Aruba?"),
    ("GOOD (trip)", "When did we visit Aruba?"),
    ("GOOD (trip)", "Plan me a drive from Baltimore MD to Raleigh NC"),
    ("GOOD (trip)", "Where should I stay in Raleigh?"),
    ("GOOD (costco)", "How much was the drill at Costco?"),
    ("EDGE (paraphrase)", "How much money do I have in my account?"),
]

for label, q in QUERIES:
    res = col.query(query_texts=[q], n_results=5)
    print("\n" + "=" * 70)
    print(f"{label}: {q!r}")
    docs = res["documents"][0]
    dists = res["distances"][0]
    metas = res["metadatas"][0]
    for d, dist, m in zip(docs, dists, metas):
        name = m.get("file_name") or m.get("file_path") or "?"
        print(f"  dist={dist:.4f}  {str(name)[:52]:52s} | {d[:60].replace(chr(10),' ')}")