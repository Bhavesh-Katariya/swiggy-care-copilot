# Policy Retrieval & Grounded Answers (RAG) Report

## 1. Chunking (`src/rag.py`)

| Chunker | Number of Chunks | Description |
| --- | ---: | --- |
| Section chunker (`section_chunks`) | 12 | One chunk per policy section (`P01` to `P12`), keeping each policy ID with its text. |
| Fixed-size chunker (`fixed_chunks`, 200 chars) | 15 | Slices the full `2,976`-character `policies.md` text every `200` characters. |

### Three Fixed-Size Chunks Split Mid-Word or Mid-Sentence

1. **Chunk `C02`:** starts mid-sentence (`" more after the promised ETA, the credit is 100 INR..."`) and ends mid-word (`"...original paym"` — cutting `"payment"`).
2. **Chunk `C03`:** starts mid-word (`"ent method. Wallet refunds..."`) and ends mid-word (`"...when the order was pl"` — cutting `"placed"`).
3. **Chunk `C05`:** starts mid-sentence (`", whichever the customer prefers..."`) and ends mid-word (`"...Verified complaints receive a ref"` — cutting `"refund"`).

**Effect on meaning:** Cutting across sentence and policy boundaries splits key words (`paym` / `ent`, `ref` / `und`) so tokenizers and embeddings lose exact terms, and mixes the end of one policy with the heading/start of the next policy so a single chunk loses its condition or compensation rule.

## 2. Embeddings & Similarity Verification

- Embedded both chunk sets with `all-MiniLM-L6-v2` and asserted `384` columns: section matrix `(12, 384)`, fixed matrix `(15, 384)`.
- Verified custom `cosine_sim(a, b)` against `sklearn.metrics.pairwise.cosine_similarity` across **`25`** random vector pairs: largest absolute difference = **`0.000000054038`** (`< 1e-6`).
- Saved section-chunk store (`id`, `text`, `vector`) to `data/processed/policy_store.json`.
