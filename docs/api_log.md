# Part F: API Request Log and Batch Benchmark

## 1. Local Server Start Command

```zsh
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. HTTP Request and Response Log

### `GET /health`
- **Status:** `200` | **Response Time:** `1.41 ms`
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

---

### `POST /predict-risk`

**Call 1 (Valid — High Risk Order `ORD000266`):** `200` | **Response Time:** `52.74 ms`
- **Request:**
```json
{"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city": "Bengaluru", "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338, "is_high_value_order": false}
```
- **Response:**
```json
{"risk_probability": 0.7518672347068787, "risk_threshold": 0.2, "is_high_risk": true}
```

**Call 2 (Valid — Low Risk Order `ORD000002`):** `200` | **Response Time:** `6.71 ms`
- **Request:**
```json
{"order_id": "ORD000002", "customer_id": "C0973", "order_date": "2026-06-02", "order_hour": 16, "city": "Hyderabad", "city_tier": "Metro", "cuisine_category": "Fast Food", "membership_level": "Silver", "payment_mode": "UPI", "weather": "Rain", "items_count": 6, "order_value_inr": 688, "delivery_distance_km": 3.5, "promised_eta_min": 29, "actual_delivery_min": 37, "restaurant_rating": 3.2, "customer_age": 26.0, "customer_tenure_days": 347, "orders_last_90d": 8, "avg_order_value_inr": 811, "is_high_value_order": false}
```
- **Response:**
```json
{"risk_probability": 0.08898477256298065, "risk_threshold": 0.2, "is_high_risk": false}
```

**Call 3 (Invalid — Negative `order_value_inr` Rejected):** `422` | **Response Time:** `2.05 ms`
- **Request:**
```json
{"order_id": "ORD000002", "customer_id": "C0973", "order_date": "2026-06-02", "order_hour": 16, "city": "Hyderabad", "city_tier": "Metro", "cuisine_category": "Fast Food", "membership_level": "Silver", "payment_mode": "UPI", "weather": "Rain", "items_count": 6, "order_value_inr": -100, "delivery_distance_km": 3.5, "promised_eta_min": 29, "actual_delivery_min": 37, "restaurant_rating": 3.2, "customer_age": 26.0, "customer_tenure_days": 347, "orders_last_90d": 8, "avg_order_value_inr": 811, "is_high_value_order": false}
```
- **Response:**
```json
{"detail": [{"type": "greater_than", "loc": ["body", "order_value_inr"], "msg": "Input should be greater than 0", "input": -100, "ctx": {"gt": 0.0}}]}
```

---

### `POST /triage`

**Call 1 (Valid — Late Delivery):** `200` | **Response Time:** `54.63 ms`
- **Request:**
```json
{"text": "my order has not arrived and it is late"}
```
- **Response:**
```json
{"category": "late_delivery", "confidence": 0.4716024548636451}
```

**Call 2 (Valid — Payment Failure):** `200` | **Response Time:** `2.36 ms`
- **Request:**
```json
{"text": "money got debited from my UPI account but order was not confirmed"}
```
- **Response:**
```json
{"category": "payment_failure", "confidence": 0.8086637574285089}
```

**Call 3 (Invalid — Whitespace Text Rejected):** `400` | **Response Time:** `1.43 ms`
- **Request:**
```json
{"text": "   "}
```
- **Response:**
```json
{"detail": "Ticket text must not be empty."}
```

---

### `POST /ask`

**Call 1 (Valid — Order Delay with ID):** `200` | **Response Time:** `699.80 ms`
- **Request:**
```json
{"message": "My order ORD000266 was very late.", "session_id": "demo1"}
```
- **Response:**
```json
{"answer": "Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) has compensation INR 100 under policy P01. Refund risk is 0.7519. [P01]", "trace": [{"thought": "Valid order ID ORD000266 found; check order details, P01 delay compensation, and refund risk.", "action": "get_order_details", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "Valid order ID ORD000266 found; check order details, P01 delay compensation, and refund risk.", "action": "check_delay_compensation", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Valid order ID ORD000266 found; check order details, P01 delay compensation, and refund risk.", "action": "predict_refund_risk", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "risk_probability": 0.7518672347068787, "is_high_risk": true, "risk_threshold": 0.2}}]}
```

**Call 2 (Valid — Follow-up Using Session Memory):** `200` | **Response Time:** `186.49 ms`
- **Request:**
```json
{"message": "Will I get any compensation for it?", "session_id": "demo1"}
```
- **Response:**
```json
{"answer": "Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) has compensation INR 100 under policy P01. Refund risk is 0.7519. [P01]", "trace": [{"thought": "Message asks about lateness or compensation; use remembered order ORD000266.", "action": "get_order_details", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "Message asks about lateness or compensation; use remembered order ORD000266.", "action": "check_delay_compensation", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Message asks about lateness or compensation; use remembered order ORD000266.", "action": "predict_refund_risk", "action_input": "ORD000266", "observation": {"order_id": "ORD000266", "risk_probability": 0.7518672347068787, "is_high_risk": true, "risk_threshold": 0.2}}]}
```

**Call 3 (Invalid — Empty Message Rejected):** `400` | **Response Time:** `1.99 ms`
- **Request:**
```json
{"message": "", "session_id": "demo1"}
```
- **Response:**
```json
{"detail": "message and session_id must not be empty."}
```

---

## 3. Batch vs Real-Time Prediction Benchmark (`src/predict.py`)

Measured on `data/processed/orders_clean.csv` (4,000 orders) using `model_v2` (`RISK_THRESHOLD = 0.2`):

| Mode | Scope Measured | Total Time (ms) | Per-Order Time (ms) | Max Diff vs `predict_one` (20 orders) |
|---|---|---|---|---|
| Real-time (`predict_one`) | 100 sequential single-order calls | 904.63 | 9.05 | 0.0 (reference) |
| Batch (`predict_batch`) | 1 batch call over all 4,000 orders | 20.28 | 0.0051 | 0.0 (in-memory and CSV) |

### When to Use Batch vs Real-Time Prediction
Use **real-time (`predict_one` via `/predict-risk` or `/ask`)** during live customer care chat or instant ticket routing, because the agent needs one order's probability immediately (`9.05 ms`) as soon as a customer writes in.
Use **batch (`predict_batch`)** for scheduled jobs such as a nightly proactive outreach list scoring all 4,000 orders in `20.28 ms` (`0.0051 ms` per order) to flag risky deliveries before customers complain.
Batch scoring avoids reloading `model_v2.pkl` and rebuilding single-row DataFrames repeatedly, making it over 1,700x faster per order on full files.
In-memory and re-read CSV probabilities from `predict_batch` matched `predict_one` exactly (`0.0` difference, within `1e-9` and `1e-6`).
