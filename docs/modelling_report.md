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
