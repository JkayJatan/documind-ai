from vector_store import VectorStore
from rag import answer_question

store = VectorStore.load("index_store")
history = []

while True:
    q = input("\nYou (blank to quit): ")
    if not q:
        break
    out = answer_question(q, store, history)
    print(f"  (searched for: {out['standalone']})")
    print("\n" + out["answer"])
    for s in out["sources"]:
        print(f"   [{s['n']}] {s['source']}, page {s['page']}")

    history.append({"role": "user", "content": q})
    history.append({"role": "assistant", "content": out["answer"]})