from ingest import load_pdf, chunk_pages
from embeddings import embed_documents, embed_query
from vector_store import VectorStore

with open("honeybees.pdf", "rb") as f:
    pages = load_pdf(f, "honeybees.pdf")
chunks = chunk_pages(pages)

vecs = embed_documents([c["text"] for c in chunks])   # served from your cache, no API cost
store = VectorStore(dim=vecs.shape[1])
store.add(vecs, chunks)
print("Vectors in index:", store.index.ntotal)

store.save("index_store")
store = VectorStore.load("index_store")               # prove save/load works
print("Reloaded:", store.index.ntotal, "vectors")

while True:
    q = input("\nQuestion (blank to quit): ")
    if not q:
        break
    for r in store.search(embed_query(q), k=3):
        print(f"  {r['score']:.3f}  {r['source']} p.{r['page']}  {r['text'][:80]!r}")