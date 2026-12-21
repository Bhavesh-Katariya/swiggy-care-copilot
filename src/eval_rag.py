import json
import sys
sys.path.append(".")

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.rag import _MODEL, cosine_sim, fixed_chunks, section_chunks

policy_text = open("data/raw/policies.md", encoding="utf-8").read()
sec = section_chunks(policy_text)
fix = fixed_chunks(policy_text, size=200)
print(f"Section chunks: {len(sec)}")
print(f"Fixed 200-char chunks: {len(fix)}")

sec_vecs = _MODEL.encode([c["text"] for c in sec])
fix_vecs = _MODEL.encode([c["text"] for c in fix])
assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384
print(f"Embedding shapes: section={sec_vecs.shape}, fixed={fix_vecs.shape}")

rng = np.random.default_rng(42)
max_diff = 0.0
for _ in range(25):
    i, j = rng.integers(0, len(sec_vecs), size=2)
    s1 = cosine_sim(sec_vecs[i], sec_vecs[j])
    s2 = float(cosine_similarity(sec_vecs[i : i + 1], sec_vecs[j : j + 1])[0, 0])
    max_diff = max(max_diff, abs(s1 - s2))
assert max_diff < 1e-6
print(f"Max cosine_sim abs diff (25 pairs): {max_diff:.12f}")

store = []
for chunk, vec in zip(sec, sec_vecs):
    store.append({"id": chunk["id"], "text": chunk["text"], "vector": vec.tolist()})
with open("data/processed/policy_store.json", "w", encoding="utf-8") as f:
    json.dump(store, f, indent=2)
print("Saved data/processed/policy_store.json")
