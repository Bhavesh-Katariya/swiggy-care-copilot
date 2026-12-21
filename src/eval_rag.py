import json
import re
import sys
sys.path.append(".")

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from src.rag import _MODEL, cosine_sim, fixed_chunks, retrieve, section_chunks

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

QUESTIONS = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

fix_store = [{"id": c["id"], "text": c["text"], "vector": v.tolist()} for c, v in zip(fix, fix_vecs)]

sec_spans = {}
for m in re.finditer(r"^## (P\d+)\b.*?(?=^## P\d+\b|\Z)", policy_text, flags=re.MULTILINE | re.DOTALL):
    sec_spans[m.group(1)] = (m.start(), m.end())

fix_overlaps = {}
for idx, c in enumerate(fix):
    cs, ce = idx * 200, min(len(policy_text), (idx + 1) * 200)
    fix_overlaps[c["id"]] = [pid for pid, (ss, se) in sec_spans.items() if max(cs, ss) < min(ce, se)]

sec_h1 = sec_h3 = fix_h1 = fix_h3 = kw_h1 = kw_h3 = 0
print("\nRetrieval Evaluation (12 Questions):")
for qid, q, gold in QUESTIONS:
    s_top = retrieve(q, k=3, store=store)
    f_top = retrieve(q, k=3, store=fix_store)

    q_words = set(w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in ENGLISH_STOP_WORDS)
    k_scored = []
    for c in sec:
        c_words = set(w for w in re.findall(r"[a-z0-9]+", c["text"].lower()) if w not in ENGLISH_STOP_WORDS)
        k_scored.append({"id": c["id"], "score": len(q_words & c_words)})
    k_scored.sort(key=lambda x: x["score"], reverse=True)
    k_top = k_scored[:3]

    sec_h1 += s_top[0]["id"] == gold
    sec_h3 += gold in [r["id"] for r in s_top]
    fix_h1 += gold in fix_overlaps[f_top[0]["id"]]
    fix_h3 += any(gold in fix_overlaps[r["id"]] for r in f_top)
    kw_h1 += k_top[0]["id"] == gold and k_top[0]["score"] > 0
    kw_h3 += any(r["id"] == gold and r["score"] > 0 for r in k_top)

    print(
        f"Q{qid:02d} ({gold}): sec={s_top[0]['id']} ({s_top[0]['score']:.3f}) | "
        f"fix={f_top[0]['id']} {fix_overlaps[f_top[0]['id']]} ({f_top[0]['score']:.3f}) | "
        f"kw={k_top[0]['id']} (words={k_top[0]['score']})"
    )

print(f"Section semantic : hit@1={sec_h1}/12 ({sec_h1/12*100:.1f}%), hit@3={sec_h3}/12 ({sec_h3/12*100:.1f}%)")
print(f"Fixed semantic   : hit@1={fix_h1}/12 ({fix_h1/12*100:.1f}%), hit@3={fix_h3}/12 ({fix_h3/12*100:.1f}%)")
print(f"Keyword baseline : hit@1={kw_h1}/12 ({kw_h1/12*100:.1f}%), hit@3={kw_h3}/12 ({kw_h3/12*100:.1f}%)")
