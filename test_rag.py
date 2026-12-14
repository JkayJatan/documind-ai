from vector_store import VectorStore
from rag import answer_question

store = VectorStore.load("index_store")

while True:
    q = input("\nQuestion (blank to quit): ")
    if not q:
        break
    out = answer_question(q, store)
    print("\n" + out["answer"])
    for s in out["sources"]:
        print(f"   [{s['n']}] {s['source']}, page {s['page']} (score {s['score']:.2f})")