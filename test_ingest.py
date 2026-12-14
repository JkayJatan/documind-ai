from ingest import load_pdf, chunk_pages

with open("introduction-to-ai.pdf", "rb") as f:
    pages = load_pdf(f, "introduction-to-ai.pdf")

chunks = chunk_pages(pages)
print(f"{len(pages)} pages -> {len(chunks)} chunks")
print(chunks[0])
print(chunks[1]["text"][:3000])   # compare with the end of chunk 0 to see the overlap