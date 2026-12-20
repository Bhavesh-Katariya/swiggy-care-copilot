import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

SEGMENT_NAMES = {
    0: "New & Occasional",
    1: "Loyal Frequent",
    2: "High-Value Regulars",
}

orders = pd.read_csv("data/processed/orders_features.csv")
customers = orders.groupby("customer_id", as_index=False)[FEATURE_COLS].first()
print(f"Customers table rows: {len(customers)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(customers[FEATURE_COLS])

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42).fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    print(f"K={k}: inertia={km.inertia_:.2f}, silhouette={sil:.4f}")

kmeans = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
customers["segment"] = pd.Series(kmeans.labels_).map(SEGMENT_NAMES)

orders_model = orders.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")

profile = customers.groupby("segment", as_index=False).agg(
    customers=("customer_id", "count"),
    orders_last_90d=("orders_last_90d", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    customer_tenure_days=("customer_tenure_days", "mean"),
)
refund_rates = (
    orders_model.groupby("segment", as_index=False)["refund_requested"]
    .mean()
    .rename(columns={"refund_requested": "refund_rate"})
)
profile = profile.merge(refund_rates, on="segment")
profile["refund_rate_pct"] = profile["refund_rate"] * 100

print("\nSegment profile (K=3):")
print(profile.round(2).to_string(index=False))

orders_model.to_csv("data/processed/orders_model.csv", index=False)
customers[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
joblib.dump({"scaler": scaler, "kmeans": kmeans, "segment_names": SEGMENT_NAMES}, "models/segmenter.pkl")
