# Modelling Report

## Customer Segmentation (`src/segments.py`)

Built a customer-level table of `1,048` unique customers (`orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`), standardized all three columns, and ran K-Means (`random_state=42`) for `K = 2` to `6`:

| K | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 282.63 | 0.5625 |

**Chosen K (`K = 3`):** Both metrics clearly support `K = 3`. Inertia drops sharply from `1473.63` at `K = 2` down to `465.91` at `K = 3` and then flattens out (`362.45` at `K = 4`), forming a clear elbow at `3`. At the same time, the silhouette score reaches its maximum of `0.7000` at `K = 3`, whereas `K = 4` to `6` drop to `0.5825` or lower, showing that `3` produces the cleanest separation.

### Segment Profile (`K = 3`)

| Segment | Customers | Mean Orders (90d) | Mean AOV (INR) | Mean Tenure (Days) | Order Refund Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| New & Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| Loyal Frequent | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| High-Value Regulars | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

Outputs saved to `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.

## Train/Test Split (`src/train.py`)

Split `orders_model.csv` (`4,000` rows, `36` model features after one-hot encoding `segment`) into `80%` train and `20%` test (`random_state=42`, stratified on `refund_requested`):

| Split | Total Rows | Class 0 (No Refund) | Class 1 (Refund) | Refund Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| Train (80%) | 3200 | 2858 | 342 | 10.688% |
| Test (20%) | 800 | 715 | 85 | 10.625% |

## Baselines

- **Always "no refund" test accuracy:** `0.8938` (`89.38%`, or `715 / 800`). Because only `10.625%` of test orders are refunds, a model that always predicts "no refund" scores nearly `90%` accuracy just by predicting the majority class. That makes accuracy a poor metric here because the model catches zero actual refund requests (`0%` recall), completely failing the task's goal.

### Logistic Regression (Standardised on Train Only, Test Set)

| Actual \ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
| --- | ---: | ---: |
| **Actual 0 (No Refund)** | 713 (TN) | 2 (FP) |
| **Actual 1 (Refund)** | 67 (FN) | 18 (TP) |

| Metric | Value |
| --- | ---: |
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 | 0.3429 |
| ROC AUC | 0.7901 |

## Untuned Models & 5-Fold Stratified Cross-Validation

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | 5-Fold CV ROC AUC (Mean ± Std) | Train ROC AUC | Train − CV Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7901 | 0.7636 ± 0.0245 | 0.7867 | 0.0230 |
| Random Forest (`oob_score=True`) | 0.8889 | 0.1882 | 0.3107 | 0.7494 | 0.7247 ± 0.0259 | 1.0000 | 0.2753 |
| XGBoost | 0.6296 | 0.2000 | 0.3036 | 0.6929 | 0.7169 ± 0.0311 | 1.0000 | 0.2831 |

**Overfitting check:**
- **Logistic Regression:** Small gap of `0.0230` (`0.7867` train vs `0.7636` CV ROC AUC) — **does not overfit** noticeably.
- **Random Forest:** Large gap of `0.2753` (`1.0000` train vs `0.7247` CV ROC AUC) — **overfits strongly** because default trees grow to full depth.
- **XGBoost:** Large gap of `0.2831` (`1.0000` train vs `0.7169` CV ROC AUC) — **overfits strongly** with default depth and learning rate.

## Hyperparameter Tuning (5-Fold Stratified CV)

**Chosen scoring metric (`roc_auc`):** Because only `10.675%` of orders request a refund, accuracy is misleading and F1 at a fixed `0.5` cutoff depends on an uncalibrated threshold; `roc_auc` evaluates how well predicted probabilities separate refund from non-refund orders across all thresholds before threshold tuning.

- **Random Forest (`GridSearchCV`):** Evaluated **`27`** combinations (`max_depth`: `[4, 6, 8]`, `min_samples_leaf`: `[2, 5, 10]`, `n_estimators`: `[100, 200, 300]`).
  - `best_params_`: `{'max_depth': 6, 'min_samples_leaf': 2, 'n_estimators': 200}`
- **XGBoost (`RandomizedSearchCV`):** Evaluated **`15`** combinations (`n_iter=15`, `random_state=42`).
  - `best_params_`: `{'subsample': 0.8, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.02, 'colsample_bytree': 0.8}`

| Tuned Model | Combinations Evaluated | 5-Fold CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned Random Forest | 27 | 0.7648 | 1.0000 | 0.1765 | 0.3000 | 0.7738 |
| Tuned XGBoost | 15 | 0.7738 | 0.9474 | 0.2118 | 0.3462 | 0.7923 |

**Champion selection:** **Tuned XGBoost** is selected as the champion model strictly based on its higher 5-fold cross-validated `roc_auc` (`0.7738` vs `0.7648` for Tuned Random Forest, and `0.7636` for untuned Logistic Regression), not by looking at test metrics.
