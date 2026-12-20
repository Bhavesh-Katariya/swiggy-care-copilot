# Data Audit

## Raw Orders Overview

| Metric | Value |
| --- | --- |
| Rows | 4080 |
| Columns | 21 |
| Fully duplicated rows | 80 |

## Column Types and Missing Values

| Column | Data Type | Missing Values |
| --- | --- | --- |
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric Summary (`df.describe()`)

| Column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.00 | 17.28 | 3.78 | 10.00 | 14.00 | 18.00 | 20.00 | 23.00 |
| items_count | 4080.00 | 3.59 | 1.58 | 1.00 | 2.00 | 3.00 | 5.00 | 9.00 |
| order_value_inr | 4080.00 | 397.34 | 370.40 | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 | 4.13 | 2.37 | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| promised_eta_min | 4080.00 | 36.51 | 9.92 | 15.00 | 29.00 | 35.00 | 42.00 | 80.00 |
| actual_delivery_min | 4080.00 | 50.96 | 18.84 | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 3911.00 | 4.08 | 0.49 | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |
| customer_age | 3885.00 | 40.80 | 13.89 | 18.00 | 28.00 | 41.00 | 53.00 | 65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 | 3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d | 4080.00 | 10.91 | 5.78 | 1.00 | 5.00 | 13.00 | 15.00 | 22.00 |
| avg_order_value_inr | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 | 963.00 |
| refund_requested | 4080.00 | 0.11 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

## Cleaning Choices (`clean_orders`)

1. **Duplicate removal:** Removed `80` exact duplicate rows (`keep="first"`), leaving `4,000` unique orders (`4,000` unique `order_id`s).
2. **Date parsing:** Parsed `order_date` with explicit format `"%d-%m-%Y"` (`datetime64`).
3. **Missing `restaurant_rating` (`165` missing after deduplication):** Filled with the **median (`4.1`)**. Because ratings are bounded (`2.5`–`5.0`), slightly left-skewed (`-0.14`), and measured in `0.1` steps, the median avoids being pulled down by low-rating outliers and gives a valid star rating.
4. **Missing `customer_age` (`189` missing after deduplication):** Filled with the **median (`41.0`)**. Median age is robust to boundary/skew effects and avoids introducing non-integer fractional ages.
5. **High-value order outliers (`is_high_value_order`):** Using the `1.5 × IQR` rule on the deduplicated `order_value_inr` column (`Q1 = 245.0`, `Q3 = 429.0`, `IQR = 184.0`, lower fence `-31.0`, upper fence `705.0`), `410` orders (`10.25%`) are flagged `True` and **not deleted**. Deleting them would be wrong because most of these `410` rows are legitimate large or multi-item orders from higher-spending customers, and even the `8` extreme orders (`4,500`–`9,000` INR) represent high-value orders that care operations still need to monitor rather than discard.
6. **Cleaned dataset check:** `data/processed/orders_clean.csv` has `4,000` rows, `22` columns, `0` missing values, and `4,000` unique `order_id` values.

## Feature Engineering Choices (`build_features`)

1. **Distance band (`distance_band`):** Manual bin edges `[0, 3, 6, 10, inf]` (with `include_lowest=True`) and labels `short`, `medium`, `long`, `very_long` cover the full `0.4`–`14.0` km range with `0` missing values (`short`: `1525`, `medium`: `1725`, `long`: `654`, `very_long`: `96`).
2. **Ordinal membership (`membership_level_code`):** Mapped explicitly as `Basic=0`, `Silver=1`, `Gold=2` (`Basic < Silver < Gold`). Alphabetical encoding would order them as `Basic=0`, `Gold=1`, `Silver=2`, which wrongly places `Gold` below `Silver`. Using `0 < 1 < 2` preserves the true tier order for downstream models.
3. **Why scaling is deferred to Part B:** Fitting a scaler here on all `4,000` rows would leak test-set summary statistics (such as mean and standard deviation) into training, so scaling is deferred until after the train/test split in Part B to keep the test set honest. As a known simplification, the cleaning statistics in Part A (medians and IQR fences) and customer segmentation in Part B are computed on all rows by design.
4. **Output check:** `data/processed/orders_features.csv` has `4,000` rows, `40` columns, `0` missing values, and retains `customer_id`, `order_id`, and `refund_requested`.
