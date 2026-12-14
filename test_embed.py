import numpy as np
from ingest import load_pdf, chunk_pages
from embeddings import embed_documents, embed_query

with open("honeybees.pdf", "rb") as f:
    pages = load_pdf(f, "honeybees.pdf")
chunks = chunk_pages(pages)

doc_vecs = embed_documents([c["text"] for c in chunks])
print("Matrix shape:", doc_vecs.shape)          # (num_chunks, 768)

question = input("Ask something about your PDF: ")
q_vec = embed_query(question)                    # (1, 768)

scores = doc_vecs @ q_vec.T                      # dot product with every chunk
scores = scores.flatten()
top = np.argsort(scores)[::-1][:3]               # indices of 3 highest scores

for rank, i in enumerate(top, 1):
    c = chunks[i]
    print(f"\n#{rank}  score={scores[i]:.3f}  {c['source']} p.{c['page']}")
    print(c["text"][:300])