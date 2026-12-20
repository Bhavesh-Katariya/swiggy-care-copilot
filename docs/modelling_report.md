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
