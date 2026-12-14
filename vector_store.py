import pickle
import faiss
import numpy as np
from pathlib import Path


class VectorStore:
    def __init__(self, dim):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)   # exact inner-product search
        self.chunks = []                      # chunks[i] <-> vector i in index

    def add(self, vectors, chunks):
        """Add vectors and their chunk metadata together, so they never drift apart."""
        assert len(vectors) == len(chunks), "vectors and chunks must match"
        assert vectors.shape[1] == self.dim, "wrong vector dimension"
        self.index.add(vectors)               # must be float32, shape (n, dim)
        self.chunks.extend(chunks)

    def search(self, query_vec, k=4):
        """Return the top-k chunks with their similarity scores."""
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vec, k)   # both shaped (1, k)

        results = []
        for score, i in zip(scores[0], ids[0]):
            if i == -1:                        # FAISS uses -1 for "no result"
                continue
            results.append({**self.chunks[i], "score": float(score)})
        return results

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        with open(folder / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        with open(folder / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        return store