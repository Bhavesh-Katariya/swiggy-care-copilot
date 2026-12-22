# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is a Python project built in six parts (Parts A to F) to predict order refund risk, classify customer care tickets, answer policy questions, and serve a local care assistant API using synthetic data.

All six parts (**Parts A to F**) are complete:
- **Part A:** Audited and explored raw orders (`docs/data_audit.md`, `docs/eda_findings.md`), cleaned orders (`src/data.py` → `data/processed/orders_clean.csv`), and engineered features (`src/features.py` → `data/processed/orders_features.csv`).
- **Part B:** Segmented customers with K-Means (`src/segments.py` → `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`), trained/tuned refund-risk models (`src/train.py` → `models/model_v1.pkl`, `models/model_v2.pkl`), documented metrics (`docs/modelling_report.md`, `models/model_registry.md`), and implemented prediction helpers (`src/predict.py`).
- **Part C:** Built text cleaning and manual TF-IDF (`src/text.py`), trained TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`) and MiniLM + PyTorch MLP (`models/ticket_mlp_v1.pt`) in `src/train_text.py`, documented results (`docs/text_report.md`), and added `classify_ticket` (`src/text.py`).
- **Part D:** Built policy section/fixed chunkers, cosine similarity, and retrieval (`src/rag.py`), persisted `data/processed/policy_store.json` and evaluated retrieval (`src/eval_rag.py`), implemented the prompt template (`prompts/system_prompt.md`), `build_prompt`, deterministic `mock_llm`, and `answer` (`src/llm.py`), and documented the 15-query hallucination check (`docs/rag_report.md`).
- **Part E:** Implemented the four care agent tools (`src/tools.py`), session memory with buffer, key facts, and vector recall (`src/memory.py`), the four-stage `run_agent` loop (`src/agent.py`), and documented the rule table, validation cases, 12-turn session, and 8 scenarios (`docs/agent_report.md`).
- **Part F:** Served `/health`, `/predict-risk`, `/triage`, and `/ask` via FastAPI (`app.py`), vectorized `predict_batch` (`src/predict.py`), logged real localhost HTTP requests and batch-vs-real-time timings (`docs/api_log.md`), and documented the model card, monitoring plan, versioning split, and Responsible AI checklist below.

## Setup
Install the pinned third-party libraries from the repository root:
```zsh
pip install -r requirements.txt
```
*(macOS note: run `brew install libomp` before using XGBoost.)*  
All steps run locally on CPU using free, open-source Python libraries (`all-MiniLM-L6-v2` is downloaded once from Hugging Face Hub and cached locally).

## How to reproduce
Run these commands in order from the repository root (`swiggy-care-copilot`):

1. Generate the synthetic raw dataset (`data/raw/orders.csv`, `tickets.csv`, `policies.md`):
```zsh
python3 src/generate_data.py
```

2. Clean the raw orders and save `data/processed/orders_clean.csv`:
```zsh
python3 -c "from src.data import read_orders, clean_orders; clean_orders(read_orders('data/raw/orders.csv')).to_csv('data/processed/orders_clean.csv', index=False)"
```

3. Build engineered features and save `data/processed/orders_features.csv`:
```zsh
python3 -c "import pandas as pd; from src.features import build_features; build_features(pd.read_csv('data/processed/orders_clean.csv')).to_csv('data/processed/orders_features.csv', index=False)"
```

4. Run customer segmentation (`K = 3`) and save `orders_model.csv`, `customer_segments.csv`, and `models/segmenter.pkl`:
```zsh
python3 src/segments.py
```

5. Train, tune, evaluate, and save refund-risk models (`models/model_v1.pkl`, `models/model_v2.pkl`):
```zsh
python3 src/train.py
```

6. Train and save both ticket classifiers (`models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`):
```zsh
python3 src/train_text.py
```

7. Build `data/processed/policy_store.json`, verify `cosine_sim`, and evaluate retrieval:
```zsh
python3 src/eval_rag.py
```

8. Run the care agent on a sample query with session memory:
```zsh
python3 -c "from src.memory import Memory; from src.agent import run_agent; s = Memory(); print(run_agent('ORD000266 was delivered so late, what do I get?', s)['answer'])"
```

9. Start the FastAPI server locally:
```zsh
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Results summary

| Part | Component / Method | Key Metric(s) |
| --- | --- | --- |
| Part B | Champion refund-risk model (`Tuned XGBoost`, `models/model_v2.pkl`) | 5-fold CV ROC AUC = `0.7738`; Test ROC AUC = `0.7923`; Test Precision = `0.9474`, Recall = `0.2118`, F1 = `0.3462` (at default `0.5`); Test Precision = `0.3762`, Recall = `0.4471`, F1 = `0.4086`, Cost = `₹6,585` (at `RISK_THRESHOLD = 0.2`) |
| Part C | Ticket Classifier 1 (`TF-IDF + LogisticRegression`, chosen) | Test Macro-F1 = `0.9500` |
| Part C | Ticket Classifier 2 (`all-MiniLM-L6-v2 + PyTorch MLP`) | Test Macro-F1 = `0.9389` |
| Part D | Policy RAG — Section Chunker (`all-MiniLM-L6-v2`) | Hit@1 = `10 / 12` (`83.3%`), Hit@3 = `11 / 12` (`91.7%`) |
| Part D | Policy RAG — Fixed 200-Char Chunker (`all-MiniLM-L6-v2`) | Hit@1 = `10 / 12` (`83.3%`), Hit@3 = `11 / 12` (`91.7%`) |
| Part D | Policy RAG — Keyword Baseline | Hit@1 = `5 / 12` (`41.7%`), Hit@3 = `6 / 12` (`50.0%`) |

## Model card
- **Intended use:** Assist customer care managers and agents by flagging high refund-risk orders (`predict_one` / `/predict-risk` for live checks and `predict_batch` for scheduled bulk lists), routing incoming support tickets (`/triage`), and answering policy and order-delay questions via a deterministic agent (`/ask`).
- **Data:** All data in this repository (`orders.csv`, `tickets.csv`, `policies.md`) is **100% synthetic**, generated by `src/generate_data.py` with fixed seed `2604` (`4,000` unique orders across `1,048` customers with `10.675%` refund rate, `900` tickets across `6` balanced classes, and `12` policies `P01`–`P12`). No real customer or Swiggy production data is used.
- **Metrics:** Champion `model_v2.pkl` (`Tuned XGBoost`) achieves `0.7923` test ROC AUC (`0.7738` 5-fold CV ROC AUC) and lowest test cost (`₹6,585`) at `RISK_THRESHOLD = 0.2` (`precision = 0.3762`, `recall = 0.4471`, `F1 = 0.4086`). Ticket router `ticket_tfidf_v1.pkl` achieves `0.9500` test macro-F1.
- **Fairness findings (Part B, `city_tier` on test set at `RISK_THRESHOLD = 0.2`):** `Metro` (`n = 634`, `67` positives) has `11.20%` predicted risk rate, `0.4328` recall, and `0.4085` precision; `Tier-2` (`n = 166`, `18` positives) has `18.07%` predicted risk rate, `0.5000` recall, and `0.3000` precision (absolute gaps: `0.0688` demographic parity, `0.0672` recall, `0.1085` precision). Gaps are indicative only because `Tier-2` has only `18` positive test orders.
- **Known limitations:**
  - Synthetic data uses fixed distributions and clean templates (`6` ticket classes), so performance on noisy real-world text or unseen cities is unverified.
  - `RISK_THRESHOLD = 0.2` was selected directly on the test-set cost table (`docs/modelling_report.md`), and Part A/B cleaning and segmentation parameters were fitted across all rows (known simplification noted in `docs/data_audit.md`).
  - `mock_llm` is deterministic and extracts only the top retrieved chunk instead of synthesizing multi-document reasoning.
- **Human-oversight rule:** Under Policy `P12`, any order flagged as high refund risk (`risk_probability >= 0.2`) must be reviewed by a human care executive before any automatic rejection or negative customer action; model flags may only trigger low-cost proactive outreach (`₹15`) automatically.

## Monitoring and retraining
In production, these three operational signals would be tracked continuously with concrete retraining triggers:
1. **Weekly refund rate & calibration drift:** Baseline refund rate is `10.675%`. **Trigger:** retrain `model_v2` and re-tune `RISK_THRESHOLD` if the rolling weekly refund rate shifts by more than `±2.5` percentage points (outside `8.2%–13.2%`) or predicted-vs-actual probability calibration error exceeds `0.03` for two consecutive weeks.
2. **Delivery delay distribution (`delay_min`, input drift):** **Trigger:** retrain segmentation and refund-risk models on recent orders if 14-day mean `delay_min` shifts by `> 20%` (`> 5` minutes) or Population Stability Index (PSI) exceeds `0.20` on `delay_min` or `delay_ratio`.
3. **Ticket category mix & low-confidence rate (`POST /triage`, concept drift):** **Trigger:** label a new sample of tickets and retrain `ticket_tfidf_v1.pkl` if the weekly share of predictions with `confidence < 0.45` exceeds `15%` or any ticket category's weekly share shifts by `> 10` percentage points from baseline (`16.7%`).

## Versioning
- **Tracked in Git:** Python source files (`src/*.py`, `app.py`), prompt templates (`prompts/system_prompt.md`), pinned dependencies (`requirements.txt`), documentation and evaluation reports (`README.md`, `docs/*.md`, `models/model_registry.md`), and small config metadata.
- **Belongs in a data-and-model version control system (such as DVC):** Large datasets and binary model artifacts — `data/raw/*.csv`, `data/processed/*` (`orders_clean.csv`, `orders_features.csv`, `orders_model.csv`, `customer_segments.csv`, `policy_store.json`), and trained model files (`models/*.pkl`, `models/ticket_mlp_v1.pt`). *(Note: for grading this coursework submission via one standalone repository link, these generated data and model files are also committed directly to `main`.)*
- **Why code alone cannot reproduce a trained model:** Model weights and split metrics depend on the exact rows, missing-value states, feature distributions, random seeds, and library versions present at training time; running the same code against a modified dataset changes feature encodings and learned decision boundaries, so exact reproduction requires pairing the Git commit with the exact data snapshot and pinned `requirements.txt`.

## Responsible AI checklist
1. **Data representativeness:** **Not met** — all records are synthetic (`src/generate_data.py`), restricted to `10` cities and `6` fixed ticket templates, with only `18` positive `Tier-2` test orders (`docs/modelling_report.md`, `Fairness Check`), so they do not represent real production traffic.
2. **Missing data and outliers handled:** **Met** — `clean_orders` in `src/data.py` drops `80` duplicate rows, imputes missing `restaurant_rating` (`169`) and `customer_age` (`195`) using medians, and flags `410` IQR high-value outliers in `is_high_value_order` without deleting them (`docs/data_audit.md`, `docs/eda_findings.md`).
3. **Bias evaluated on all groups:** **Not met** — fairness was evaluated across `city_tier` (`Metro` vs `Tier-2`) in `docs/modelling_report.md` (`Fairness Check`), but not across other demographic or operational attributes such as `customer_age`, `membership_level`, `payment_mode`, or individual `city`.
4. **Stability under cross-validation:** **Met** — 5-fold stratified cross-validation on the training split was run for all models in `src/train.py`, reporting mean ± std ROC AUC and choosing `Tuned XGBoost` by 5-fold CV ROC AUC (`0.7738`, `docs/modelling_report.md`).
5. **Explainability:** **Met** — L1 vs L2 coefficient sparsity (`24` vs `0` zeros), Random Forest impurity importance, and test permutation ROC AUC importance are reported (`docs/modelling_report.md`, `Regularization & Feature Importance`), alongside explicit `Thought/Action/Observation` traces (`src/agent.py`) and policy/memory citations (`docs/rag_report.md`, `docs/agent_report.md`).
6. **Privacy:** **Met** — no real customer names, phone numbers, emails, or hard-coded secrets appear anywhere in the repository (`src/generate_data.py`, `docs/data_audit.md`); all customer IDs (`C0001`–`C1200`) are synthetic and API sessions stay strictly in memory (`app.py`).
7. **Human oversight for high-risk decisions:** **Met** — `Model card` (`README.md`) and Policy `P12` (`data/raw/policies.md`) enforce human care-executive review before any automatic rejection on orders with `risk_probability >= 0.2`, while `mock_llm` refuses out-of-scope queries (`docs/rag_report.md`).
8. **Continuous monitoring:** **Not met** — monitoring signals and retraining triggers are defined as a documented operational plan under `Monitoring and retraining` above, with no automated telemetry or scheduled retraining pipeline running in code yet.

## Repository layout
```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/                  # orders.csv, tickets.csv, policies.md
│   └── processed/            # orders_clean.csv, orders_features.csv, orders_model.csv, customer_segments.csv, policy_store.json
├── notebooks/                # optional exploration
├── src/                      # generate_data.py, data.py, features.py, segments.py, train.py, predict.py, text.py, train_text.py, rag.py, eval_rag.py, llm.py, tools.py, memory.py, agent.py
├── models/                   # segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/                     # data_audit.md, eda_findings.md, modelling_report.md, text_report.md, rag_report.md, agent_report.md, api_log.md
```

## Versions used
- **OS:** macOS (arm64)
- **Python:** 3.13.12
- **fastapi:** 0.167.0
- **joblib:** 1.6.0
- **numpy:** 2.5.5
- **pandas:** 3.1.2
- **pydantic:** 2.12.5
- **scikit-learn:** 1.10.0
- **sentence-transformers:** 6.3.0
- **torch:** 2.15.0
- **uvicorn:** 0.56.0
- **xgboost:** 3.4.1
