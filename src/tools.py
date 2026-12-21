import re
import pandas as pd
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve


def get_order_details(order_id):
    """Look up a cleaned order by ID (ORD + 6 digits) and return key order details or an error."""
    if not re.fullmatch(r"ORD\d{6}", str(order_id)):
        return {"error": f"Invalid order ID '{order_id}'. Expected ORD followed by 6 digits."}

    df = pd.read_csv("data/processed/orders_clean.csv")
    match = df[df["order_id"] == order_id]
    if match.empty:
        return {"error": f"Order '{order_id}' not found."}

    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id):
    """Apply policy P01 to an order's delay and return delay minutes, INR amount, and policy ID."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = details["delay_min"]
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id):
    """Predict refund probability for a cleaned order using model_v2 and compare with RISK_THRESHOLD."""
    if not re.fullmatch(r"ORD\d{6}", str(order_id)):
        return {"error": f"Invalid order ID '{order_id}'. Expected ORD followed by 6 digits."}

    df = pd.read_csv("data/processed/orders_clean.csv")
    match = df[df["order_id"] == order_id]
    if match.empty:
        return {"error": f"Order '{order_id}' not found."}

    order_dict = match.drop(columns=["refund_requested"]).iloc[0].to_dict()
    prob = predict_one(order_dict)
    return {
        "order_id": order_id,
        "risk_probability": prob,
        "is_high_risk": prob >= RISK_THRESHOLD,
        "risk_threshold": RISK_THRESHOLD,
    }


def search_policy(query):
    """Retrieve the top-3 matching care policy chunks for a query."""
    return {
        "query": query,
        "results": retrieve(query, k=3),
    }
