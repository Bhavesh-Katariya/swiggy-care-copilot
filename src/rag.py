import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    _MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
except Exception:
    _MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def section_chunks(text):
    parts = re.split(r"(?=^## P\d+\b)", text, flags=re.MULTILINE)
    chunks = []
    for p in parts:
        p = p.strip()
        if p.startswith("## P"):
            cid = p.split()[1]
            chunks.append({"id": cid, "text": p})
    return chunks


def fixed_chunks(text, size=200):
    chunks = []
    for i in range(0, len(text), size):
        chunks.append({"id": f"C{i // size + 1:02d}", "text": text[i : i + size]})
    return chunks


def cosine_sim(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def retrieve(query, k=3, store="data/processed/policy_store.json"):
    if isinstance(store, str):
        with open(store, encoding="utf-8") as f:
            entries = json.load(f)
    else:
        entries = store

    q_vec = _MODEL.encode([query])[0]
    scored = []
    for entry in entries:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append({"id": entry["id"], "text": entry["text"], "score": score})

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]
