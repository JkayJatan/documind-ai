from pypdf import PdfReader

def load_pdf(file, filename):
    """Return a list of {text, source, page} dicts, one per page."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():                      # skip blank/scanned pages
            pages.append({"text": text, "source": filename, "page": i})
    return pages

def chunk_pages(pages, chunk_size=1000, overlap=200):
    """Split each page's text into overlapping chunks, preserving metadata."""
    chunks = []
    step = chunk_size - overlap               # how far we advance each time
    for p in pages:
        text = p["text"]
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size]
            if piece.strip():
                chunks.append({
                    "text": piece,
                    "source": p["source"],
                    "page": p["page"],
                })
            if start + chunk_size >= len(text):   # reached the end of this page
                break
    return chunks