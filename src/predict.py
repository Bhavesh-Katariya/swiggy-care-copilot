import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    return joblib.load(f"models/model_{version}.pkl")


def _prepare_row(order_dict, model):
    df = pd.DataFrame([order_dict])
    feat = build_features(df)
    segments = pd.read_csv("data/processed/customer_segments.csv")
    seg_map = dict(zip(segments["customer_id"], segments["segment"]))
    cid = order_dict["customer_id"]
    if cid in seg_map:
        feat["segment"] = seg_map[cid]
    else:
        seg = joblib.load("models/segmenter.pkl")
        cols = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
        X_seg = seg["scaler"].transform(df[cols])
        cluster = int(seg["kmeans"].predict(X_seg)[0])
        feat["segment"] = seg["segment_names"][cluster]
    feat = pd.get_dummies(feat, columns=["segment"], dtype=int)
    return feat.reindex(columns=model.feature_names_in_, fill_value=0).astype(float)


def predict_one(order_dict):
    model = load_model("v2")
    X_row = _prepare_row(order_dict, model)
    return float(model.predict_proba(X_row)[0, 1])


def predict_batch(input_csv, output_csv):
    """Score all orders in a CSV file in one batch and write results to output_csv."""
    model = load_model("v2")
    raw = pd.read_csv(input_csv)
    feat = build_features(raw)
    segments = pd.read_csv("data/processed/customer_segments.csv")
    seg_map = dict(zip(segments["customer_id"], segments["segment"]))
    feat["segment"] = raw["customer_id"].map(seg_map)
    if feat["segment"].isna().any():
        seg = joblib.load("models/segmenter.pkl")
        cols = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
        missing_mask = feat["segment"].isna()
        X_seg = seg["scaler"].transform(raw.loc[missing_mask, cols])
        clusters = seg["kmeans"].predict(X_seg)
        names = []
        for c in clusters:
            names.append(seg["segment_names"][int(c)])
        feat.loc[missing_mask, "segment"] = names
    feat = pd.get_dummies(feat, columns=["segment"], dtype=int)
    X_batch = feat.reindex(columns=model.feature_names_in_, fill_value=0).astype(float)
    probs = model.predict_proba(X_batch)[:, 1].astype(float)
    out = raw.copy()
    out["refund_probability"] = probs
    out["high_risk_flag"] = out["refund_probability"] >= RISK_THRESHOLD
    out.to_csv(output_csv, index=False)
    return out
