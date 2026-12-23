import streamlit as st
from ingest import load_pdf, chunk_pages
from embeddings import embed_documents
from vector_store import VectorStore
from rag import answer_question
import hashlib
from pathlib import Path

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.title("📄 DocuMind AI")
st.caption("Ask questions across your PDFs. Every answer cites its source file and page.")

# ---------- session state (survives reruns) ----------
st.session_state.setdefault("store", None)
st.session_state.setdefault("indexed_names", [])
st.session_state.setdefault("messages", [])      # [{role, content, sources}]


# ---------- helpers ----------
INDEX_DIR = Path("indexes")


def files_key(files):
    h = hashlib.sha256()
    for f in sorted(files, key=lambda f: f.name):
        h.update(f.name.encode())
        h.update(f.getvalue())
    return h.hexdigest()[:16]


def build_index(files, progress=None):
    """Returns (store, skipped, errors). Reuses a saved index if these exact files were seen before."""
    folder = INDEX_DIR / files_key(files)
    if (folder / "index.faiss").exists():
        return VectorStore.load(folder), [], []

    pages, skipped, errors = [], [], []
    for f in files:
        try:
            file_pages = load_pdf(f, f.name)
        except Exception as e:
            errors.append(f"{f.name}: {e}")
            continue
        if not file_pages:
            skipped.append(f.name)
        pages.extend(file_pages)

    if not pages:
        return None, skipped, errors

    chunks = chunk_pages(pages)
    vecs = embed_documents([c["text"] for c in chunks], progress=progress)
    store = VectorStore(dim=vecs.shape[1])
    store.add(vecs, chunks)
    INDEX_DIR.mkdir(exist_ok=True)
    store.save(folder)
    return store, skipped, errors


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['n']}] {s['source']}, page {s['page']}** (score {s['score']:.2f})")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


# ---------- sidebar: upload + index ----------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process documents", type="primary", disabled=not files):
        bar = st.progress(0.0, text="Reading PDFs...")

        def on_progress(done, total):
            bar.progress(done / total, text=f"Embedded {done}/{total} new chunks")

        try:
            store, skipped, errors = build_index(files, progress=on_progress)
        except Exception as e:
            st.error(f"Indexing failed: {e}")
        else:
            bar.empty()
            for name in skipped:
                st.warning(f"{name}: no text found. It may be a scanned PDF (needs OCR).")
            for msg in errors:
                st.error(msg)
            if store:
                st.session_state.store = store
                st.session_state.indexed_names = sorted(f.name for f in files)
                st.session_state.messages = []
                st.success(f"Indexed {store.index.ntotal} chunks.")

    if st.session_state.store:
        st.markdown("**Indexed:**")
        for name in st.session_state.indexed_names:
            st.markdown(f"- {name}")
        if files and sorted(f.name for f in files) != st.session_state.indexed_names:
            st.info("Your uploads changed. Click **Process documents** to update.")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------- main: chat ----------
for m in st.session_state.messages:               # redraw history on every rerun
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))

if not st.session_state.store:
    st.info("Upload one or more PDFs in the sidebar and click **Process documents** to begin.")

question = st.chat_input("Ask a question about your documents...",
                         disabled=not st.session_state.store)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            try:
                out = answer_question(question, st.session_state.store,
                                      history=st.session_state.messages)
            except Exception as e:
                out = {"answer": f"Something went wrong: {e}", "sources": []}
        st.markdown(out["answer"])
        if out.get("standalone") and out["standalone"].lower() != question.lower():
            st.caption(f"🔎 Searched for: {out['standalone']}")
        show_sources(out["sources"])

    # save AFTER answering, so the history passed in didn't include this question
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": out["answer"], "sources": out["sources"]}
    )