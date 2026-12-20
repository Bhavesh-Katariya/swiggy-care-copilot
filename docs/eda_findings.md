# Exploratory Data Analysis (EDA) Findings

Computed from `data/raw/orders.csv` (`4,080` rows, `21` columns, before duplicate removal). Missing values in `restaurant_rating` (`169`) and `customer_age` (`195`) are ignored in column-level summary, fence, and correlation calculations (`dropna` / pairwise complete).

## (a) Five-Number Summary and Skewness

| Column | Min | Q1 | Median | Q3 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 | 12.34 |
| `delivery_distance_km` | 0.4 | 2.40 | 3.7 | 5.4 | 14.0 | 1.06 |
| `actual_delivery_min` | 13.0 | 39.00 | 49.0 | 59.0 | 290.0 | 2.63 |
| `restaurant_rating` | 2.5 | 3.70 | 4.1 | 4.4 | 5.0 | -0.14 |

**Most skewed column:** `order_value_inr` is the most skewed (skewness `12.34`), because most orders cluster around ₹245–₹430 (median ₹312) while a few extreme high-value orders up to ₹8,874 create a long right tail.

## (b) Outliers by the 1.5 × IQR Rule

Using `lower_fence = Q1 - 1.5 * IQR` and `upper_fence = Q3 + 1.5 * IQR`:

| Column | IQR | Lower Fence | Upper Fence | Below Lower | Above Upper | Total Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 185.25 | -33.125 | 707.875 | 0 | 421 | 421 |
| `delivery_distance_km` | 3.00 | -2.100 | 9.900 | 0 | 106 | 106 |
| `actual_delivery_min` | 20.00 | 9.000 | 89.000 | 0 | 108 | 108 |
| `restaurant_rating` | 0.70 | 2.650 | 5.450 | 13 | 0 | 13 |

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)

| Rank | Feature | Pearson Correlation |
| ---: | --- | ---: |
| 1 | `actual_delivery_min` | 0.3343 |
| 2 | `restaurant_rating` | -0.1204 |
| 3 | `order_hour` | 0.0769 |
| 4 | `items_count` | 0.0512 |
| 5 | `orders_last_90d` | -0.0337 |
| 6 | `avg_order_value_inr` | 0.0334 |
| 7 | `delivery_distance_km` | 0.0197 |
| 8 | `promised_eta_min` | 0.0170 |
| 9 | `customer_tenure_days` | -0.0154 |
| 10 | `customer_age` | -0.0062 |
| 11 | `order_value_inr` | 0.0004 |

Longer actual delivery times (`+0.3343`) and lower restaurant ratings (`-0.1204`) have the strongest linear relationship with refund requests.

## (d) Refund Rate by Group

### By `city_tier`
| City Tier | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Metro | 3242 | 326 | 10.06% |
| Tier-2 | 838 | 110 | 13.13% |

Tier-2 orders have a higher refund rate (`13.13%`) than Metro orders (`10.06%`).

### By `payment_mode`
| Payment Mode | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Cash on Delivery | 696 | 84 | 12.07% |
| Wallet | 418 | 48 | 11.48% |
| Card | 758 | 83 | 10.95% |
| UPI | 2208 | 221 | 10.01% |

Cash on Delivery (`12.07%`) and Wallet (`11.48%`) show slightly higher refund rates than UPI (`10.01%`).

### By `weather`
| Weather | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Clear | 3299 | 323 | 9.79% |
| Rain | 781 | 113 | 14.47% |

Rainy-weather orders have a noticeably higher refund rate (`14.47%`) than clear-weather orders (`9.79%`).
