# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is a Python project built in six parts (Parts A to F) to predict order refund risk, classify customer care tickets, answer policy questions, and serve a local care assistant API using synthetic data.

So far, **Part A** is complete:
- Audited and explored the synthetic raw orders (`docs/data_audit.md`, `docs/eda_findings.md`)
- Cleaned the raw orders into `data/processed/orders_clean.csv` (`src/data.py`)
- Created engineered order features in `data/processed/orders_features.csv` (`src/features.py`)

*(Parts B to F will be added here as each part is completed.)*

## Setup
Install the pinned third-party libraries from the repository root:
```zsh
pip install -r requirements.txt
```
All steps run locally on CPU using free, open-source Python libraries.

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

## Repository layout
```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/                  # orders.csv, tickets.csv, policies.md
│   └── processed/            # orders_clean.csv, orders_features.csv
├── notebooks/                # optional exploration
├── src/                      # generate_data.py, data.py, features.py, and Parts B-E modules
├── models/                   # saved models and model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/                     # data_audit.md, eda_findings.md, and Parts B-F reports
```

## Versions used
- **OS:** macOS (arm64)
- **Python:** 3.13.12
- **numpy:** 2.5.5
- **pandas:** 3.1.2
