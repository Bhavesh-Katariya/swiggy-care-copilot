# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is a Python project built in six parts (Parts A to F) to predict order refund risk, classify customer care tickets, answer policy questions, and serve a local care assistant API using synthetic data.

So far, **Parts A, B, C, D, and E** are complete:
- **Part A:** Audited and explored raw orders (`docs/data_audit.md`, `docs/eda_findings.md`), cleaned orders (`src/data.py` → `data/processed/orders_clean.csv`), and engineered features (`src/features.py` → `data/processed/orders_features.csv`).
- **Part B:** Segmented customers with K-Means (`src/segments.py` → `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`), trained/tuned refund-risk models (`src/train.py` → `models/model_v1.pkl`, `models/model_v2.pkl`), documented metrics (`docs/modelling_report.md`, `models/model_registry.md`), and implemented prediction helpers (`src/predict.py`).
- **Part C:** Built text cleaning and manual TF-IDF (`src/text.py`), trained TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`) and MiniLM + PyTorch MLP (`models/ticket_mlp_v1.pt`) in `src/train_text.py`, documented results (`docs/text_report.md`), and added `classify_ticket` (`src/text.py`).
- **Part D:** Built policy section/fixed chunkers, cosine similarity, and retrieval (`src/rag.py`), persisted `data/processed/policy_store.json` and evaluated retrieval (`src/eval_rag.py`), implemented the prompt template (`prompts/system_prompt.md`), `build_prompt`, deterministic `mock_llm`, and `answer` (`src/llm.py`), and documented the 15-query hallucination check (`docs/rag_report.md`).
- **Part E:** Implemented the four care agent tools (`src/tools.py`), session memory with buffer, key facts, and vector recall (`src/memory.py`), the four-stage `run_agent` loop (`src/agent.py`), and documented the rule table, validation cases, 12-turn session, and 8 scenarios (`docs/agent_report.md`).

*(Part F will be added here once completed.)*

## Setup
Install the pinned third-party libraries from the repository root:
```zsh
pip install -r requirements.txt
```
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
└── docs/                     # data_audit.md, eda_findings.md, modelling_report.md, text_report.md, rag_report.md, agent_report.md, and Part F api_log.md
```

## Versions used
- **OS:** macOS (arm64)
- **Python:** 3.13.12
- **joblib:** 1.6.0
- **numpy:** 2.5.5
- **pandas:** 3.1.2
- **scikit-learn:** 1.10.0
- **sentence-transformers:** 6.3.0
- **torch:** 2.15.0
- **xgboost:** 3.4.1
