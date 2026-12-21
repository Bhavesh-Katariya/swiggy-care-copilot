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

## Threshold-Cost Analysis (Champion on Test Set)

Using `cost = 15 * FP + 120 * FN` (INR 15 per false positive check, INR 120 per missed refund):

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 652 | 63 | 47 | 38 | 0.3762 | 0.4471 | 0.4086 | 6585 |
| 0.3 | 697 | 18 | 59 | 26 | 0.5909 | 0.3059 | 0.4031 | 7350 |
| 0.4 | 713 | 2 | 65 | 20 | 0.9091 | 0.2353 | 0.3738 | 7830 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8055 |

- **Chosen `RISK_THRESHOLD`:** **`0.2`** (lowest cost at `₹6,585`), recorded in `src/predict.py`.
- **Limitation:** This threshold decision is chosen directly on the test set's cost table rather than a separate validation split, which may slightly overestimate cost savings on unseen orders.

## Regularization & Feature Importance

### L2 vs L1 Logistic Regression (`solver="saga"`, `alpha=10.0`)
- **L2 regularization (`l1_ratio=0`):** **`0`** coefficients are exactly zero.
- **L1 regularization (`l1_ratio=1`):** **`24`** coefficients are exactly zero.
- **Features removed by L1 (`24`):** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_High-Value Regulars`, `segment_Loyal Frequent`, `segment_New & Occasional`.

### Random Forest OOB Score & Top 10 Features
- **Random Forest out-of-bag (`oob_score_`) accuracy:** **`0.9031`**

| Rank | Feature | Impurity Importance | Test Permutation ROC AUC (Mean ± Std) |
| ---: | --- | ---: | ---: |
| 1 | `delay_ratio` | 0.1095 | 0.0466 ± 0.0162 |
| 2 | `delay_min` | 0.1078 | 0.0458 ± 0.0175 |
| 3 | `actual_delivery_min` | 0.0855 | 0.0245 ± 0.0085 |
| 4 | `value_per_item` | 0.0567 | -0.0106 ± 0.0106 |
| 5 | `order_value_inr` | 0.0555 | -0.0001 ± 0.0088 |
| 6 | `delivery_distance_km` | 0.0545 | -0.0082 ± 0.0072 |
| 7 | `avg_order_value_inr` | 0.0542 | 0.0012 ± 0.0062 |
| 8 | `customer_tenure_days` | 0.0520 | -0.0037 ± 0.0054 |
| 9 | `restaurant_rating` | 0.0518 | 0.0291 ± 0.0100 |
| 10 | `promised_eta_min` | 0.0487 | -0.0036 ± 0.0072 |

The top delivery-delay features (`delay_ratio`, `delay_min`, `actual_delivery_min`) and `restaurant_rating` make clear business sense because late deliveries and lower-rated restaurants directly frustrate customers into requesting refunds. However, the continuous monetary/distance/tenure columns (`value_per_item`, `order_value_inr`, `delivery_distance_km`, `avg_order_value_inr`, `customer_tenure_days`, and `promised_eta_min`) carry no real predictive signal—their test permutation ROC AUC importances are near zero or negative (`-0.0106` to `+0.0012`), showing they were inflated in impurity importance simply because continuous high-cardinality features offer many split points.

## Fairness Check (`city_tier` at `RISK_THRESHOLD = 0.2`)

| Group | Test Sample Size (`n`) | Positive Orders | Predicted Risk Rate (Demographic Parity) | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metro | 634 | 67 | 0.1120 (11.20%) | 0.4328 | 0.4085 |
| Tier-2 | 166 | 18 | 0.1807 (18.07%) | 0.5000 | 0.3000 |
| **Absolute Gap** | — | — | **0.0688** | **0.0672** | **0.1085** |

*Note: Treat these gaps as indicative only because the `Tier-2` test split contains only `18` positive orders.*
- **Assessment:** The demographic-parity gap (`6.88` percentage points) and recall gap (`6.72` points) are moderate and partly reflect the higher underlying refund rate in Tier-2 (`13.13%` vs `10.06%`), which is acceptable for a low-cost (`₹15`) proactive check; however, the `10.85`-point lower precision in `Tier-2` (`0.3000` vs `0.4085`) means Tier-2 customers receive more false-positive checks and is less desirable if support capacity is tight.
- **Concrete mitigation:** Tune separate probability thresholds per `city_tier` (post-processing calibration/threshold adjustment) on a validation split to equalize precision or false-positive rates across `Metro` and `Tier-2`.
