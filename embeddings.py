import os
import time
import hashlib
import pickle
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

MODEL = "gemini-embedding-001"
DIM = 768
BATCH_SIZE = 50
RPM_LIMIT = 90            # stay safely under the free-tier 100/min

CACHE_FILE = Path(".embed_cache.pkl")
_cache = pickle.loads(CACHE_FILE.read_bytes()) if CACHE_FILE.exists() else {}
_sent = []                # (timestamp, count) of recent requests


def _throttle(n):
    """Block until sending n more texts keeps us under RPM_LIMIT."""
    while True:
        now = time.time()
        while _sent and now - _sent[0][0] > 60:   # forget requests older than 60s
            _sent.pop(0)
        used = sum(c for _, c in _sent)
        if used + n <= RPM_LIMIT:
            _sent.append((now, n))
            return
        wait = 60 - (now - _sent[0][0]) + 1
        print(f"Rate limit pause: waiting {wait:.0f}s...")
        time.sleep(wait)


def _call_api(batch, task_type):
    for attempt in range(5):
        try:
            _throttle(len(batch))
            result = client.models.embed_content(
                model=MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=DIM,
                ),
            )
            return [e.values for e in result.embeddings]
        except Exception as e:
            if "429" in str(e) and attempt < 4:
                print("Hit 429, waiting 30s before retrying...")
                time.sleep(30)
            else:
                raise


def _normalize(arr):
    arr = np.array(arr, dtype="float32")
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _key(text):
    return hashlib.sha256(f"{MODEL}|{DIM}|{text}".encode()).hexdigest()


def embed_documents(texts, progress=None):
    keys = [_key(t) for t in texts]
    missing = [(k, t) for k, t in zip(keys, texts) if k not in _cache]

    for i in range(0, len(missing), BATCH_SIZE):
        batch = missing[i:i + BATCH_SIZE]
        vecs = _normalize(_call_api([t for _, t in batch], "RETRIEVAL_DOCUMENT"))
        for (k, _), v in zip(batch, vecs):
            _cache[k] = v
        CACHE_FILE.write_bytes(pickle.dumps(_cache))
        done = min(i + BATCH_SIZE, len(missing))
        print(f"Embedded {done}/{len(missing)} new chunks")
        if progress:
            progress(done, len(missing))

    return np.stack([_cache[k] for k in keys])


def embed_query(text):
    return _normalize(_call_api([text], "RETRIEVAL_QUERY"))