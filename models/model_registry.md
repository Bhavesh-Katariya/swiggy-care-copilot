# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (`StandardScaler` + `LogisticRegression`) | `max_iter=1000`, `random_state=42` | 0.7901 | 0.3429 | 2026-12-21 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost (`XGBClassifier`) | `n_estimators=200`, `max_depth=2`, `learning_rate=0.02`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42` | 0.7923 | 0.3462 (at 0.5) / 0.4086 (at `RISK_THRESHOLD=0.2`) | 2026-12-21 |
