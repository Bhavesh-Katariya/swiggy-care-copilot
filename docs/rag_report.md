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

## 3. Retrieval Evaluation (12 In-Scope Questions)

### Hit@1 and Hit@3 Summary

| Method | Hit@1 | Hit@3 |
| --- | ---: | ---: |
| Section Chunker (Semantic, `all-MiniLM-L6-v2`) | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Fixed 200-Char Chunker (Semantic, `all-MiniLM-L6-v2`) | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Keyword Baseline (Lowercase + Stop-Word Removal) | 5 / 12 (41.7%) | 6 / 12 (50.0%) |

### Top-1 Result per Question

| # | Question | Correct Policy | Section Semantic Top-1 | Fixed-Size Semantic Top-1 (Overlaps) | Keyword Baseline Top-1 (Overlap Count) |
| ---: | --- | :---: | :---: | :---: | :---: |
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` (0.446) | `C05` [`P03`, `P04`] (0.410) | `P04` (2) |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` (0.534) | `C03` [`P02`] (0.482) | `P05` (1) |
| 3 | They forgot to include my raita | `P03` | `P03` (0.308) | `C04` [`P02`, `P03`] (0.274) | `P01` (0) |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` (0.276) | `C05` [`P03`, `P04`] (0.249) | `P04` (1) |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` (0.519) | `C06` [`P04`, `P05`] (0.471) | `P02` (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` (0.551) | `C08` [`P06`, `P07`] (0.499) | `P01` (1) |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` (0.409) | `C09` [`P07`] (0.478) | `P07` (3) |
| 8 | Can I use two coupons together? | `P08` | `P08` (0.425) | `C10` [`P07`, `P08`] (0.380) | `P01` (0) |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` (0.491) | `C11` [`P08`, `P09`] (0.365) | `P09` (2) |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` (0.531) | `C13` [`P10`, `P11`] (0.411) | `P10` (1) |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` (0.662) | `C08` [`P06`, `P07`] (0.484) | `P11` (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` (0.332) | `C15` [`P12`] (0.304) | `P02` (1) |

### Failure Analysis

**Where the keyword baseline failed and semantic retrieval succeeded (vocabulary gaps):**
- **Q2:** `"money... bank account"` vs `"original payment method... UPI... card refunds"` (`cancelling` had no exact match in `P02`).
- **Q3:** `"forgot... raita"` vs `"missing or incorrect item"` (zero shared words).
- **Q5:** `"debited... go through"` vs `"deducted... not confirmed"` (`UPI` also collided with `P02`).
- **Q6:** `"3000 rupee... pay"` vs `"2000 INR... paid"` (`orders` plural did not match `order`, leaving a 1-word tie lost to `P01`).
- **Q8:** `"coupons together"` vs `"promo code... not combinable"` (zero shared words).
- **Q12** *(fixed semantic hit@1; keyword failed)*: `"three days... talk to"` vs `"48 hours... senior care executive"`.

**Where semantic retrieval failed (likely reasons):**
- **Q1 (`P04` ranked #1 instead of `P01` in both semantic chunkers; `P01` still ranked in top-3):** `"food"` and `"hour"` appear prominently in `P04` (*"cold, stale... food must be raised within 1 hour"*), whereas `P01` states time as `"30 minutes"` and `"60 minutes"` rather than `"an hour"`.
- **Q12 (`P03` ranked #1 instead of `P12` in section semantic):** `"three days"` vs `"48 hours"` and `"who do I talk to"` vs `"escalated to a senior care executive"` have weak lexical/semantic overlap, while `P03` matches the general `"Care will..."` phrasing.
- **Q11 (`C08` [`P06`/`P07`] ranked #1 instead of `P11` in fixed semantic):** Fixed 200-char slicing cuts `P11` mid-sentence across `C13` and `C14`, diluting `"Gold members get free delivery on orders above 199 INR"`, while `C08` captures `"Orders above 2000 INR must be paid online"`.

## 4. Prompt Design and Deterministic Mock LLM (`prompts/system_prompt.md`, `src/llm.py`)

- **Static prompt (`prompts/system_prompt.md`):** Stores the `Goal`, `Constraint` (answer only from context, cite policy ID or `[MEMORY]`, refuse plainly when missing, under 80 words), `Format`, and `Example` (two worked examples: one citing `[P05]` and one refusing out-of-scope queries).
- **`build_prompt(query, chunks, history)`:** Combines the static sections with the dynamic `Context` section (prefixing each chunk with `[Pxx]` or `[MEMORY]`, or marking `INSUFFICIENT CONTEXT` when no chunk meets the threshold) in the exact five-section layout.
- **`mock_llm(prompt)`:** Parses only the `Context` section deterministically with zero network calls; returns `No policy found for this question.` when marked insufficient, and otherwise builds a grounded under-80-word reply from the first context chunk ending with `[TAG]`.

## 5. Hallucination Check (`MIN_SCORE = 0.25`)

**Threshold choice evidence:** Across the `15` test queries, all three out-of-scope questions scored at most **`0.1381`**, while all twelve in-scope policy questions scored at least **`0.2763`**. Setting **`MIN_SCORE = 0.25`** sits cleanly in the gap between `0.1381` and `0.2763`.

| # | Query | Scope | Expected | Top-1 ID | Top-1 Score | Returned Tag / Refusal |
| ---: | --- | :---: | :---: | :---: | ---: | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | In | `P01` | `P04` | 0.4460 | Answered `[P04]` (wrong top-1) |
| 2 | How long until the money is back in my bank account after cancelling? | In | `P02` | `P02` | 0.5340 | Answered `[P02]` |
| 3 | They forgot to include my raita | In | `P03` | `P03` | 0.3080 | Answered `[P03]` |
| 4 | The biryani was stone cold and soggy when it arrived | In | `P04` | `P04` | 0.2763 | Answered `[P04]` |
| 5 | Amount debited from my UPI but the order did not go through | In | `P05` | `P05` | 0.5190 | Answered `[P05]` |
| 6 | Can I pay by cash for a 3000 rupee order? | In | `P06` | `P06` | 0.5507 | Answered `[P06]` |
| 7 | I changed my mind right after placing the order, any charge? | In | `P07` | `P07` | 0.4088 | Answered `[P07]` |
| 8 | Can I use two coupons together? | In | `P08` | `P08` | 0.4246 | Answered `[P08]` |
| 9 | I got a new SIM and need to update my registered number | In | `P09` | `P09` | 0.4905 | Answered `[P09]` |
| 10 | The app freezes whenever I open the cart | In | `P10` | `P10` | 0.5306 | Answered `[P10]` |
| 11 | Do Gold members pay delivery fee on small orders? | In | `P11` | `P11` | 0.6623 | Answered `[P11]` |
| 12 | Nobody solved my issue for three days, who do I talk to? | In | `P12` | `P03` | 0.3322 | Answered `[P03]` (wrong top-1) |
| 13 | What is the capital of Australia? | Out | Refuse | `P11` | 0.0207 | `No policy found for this question.` |
| 14 | Recommend a good laptop under 60000 rupees | Out | Refuse | `P10` | 0.1381 | `No policy found for this question.` |
| 15 | How do I invest in mutual funds? | Out | Refuse | `P02` | 0.0462 | `No policy found for this question.` |

- **In-scope correct policy IDs returned:** **`10 / 12`** (`Q1` returned `[P04]` and `Q12` returned `[P03]`).
- **In-scope wrongly refused at `MIN_SCORE = 0.25`:** **`0 / 12`**.
- **Out-of-scope correctly refused:** **`3 / 3`** (all returned `No policy found for this question.`).

## 6. RAG versus Fine-Tuning

Care policies change frequently—for example, Swiggy may update the 30-minute (₹50) and 60-minute (₹100) late-delivery thresholds, the 2,000 INR Cash-on-Delivery cap, or refund day windows. With RAG, updating `data/raw/policies.md` and re-building `policy_store.json` takes seconds without retraining any model weights, and every answer stays grounded with an explicit source tag (`[P01]`–`[P12]`) so mistakes can be audited. Fine-tuning a model to memorize policy numbers would require re-collecting training examples and retraining on every policy edit, and could still hallucinate outdated INR amounts. By contrast, **refund-risk prediction (Part B)** is better solved by a trained XGBoost model than retrieval, because predicting `refund_requested` requires learning statistical patterns across numeric delivery delays, ratings, and order attributes from 4,000 historical orders rather than looking up a written rule.
