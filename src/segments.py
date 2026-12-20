import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

orders = pd.read_csv("data/processed/orders_features.csv")
customers = orders.groupby("customer_id", as_index=False)[FEATURE_COLS].first()
print(f"Customers table rows: {len(customers)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(customers[FEATURE_COLS])

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42).fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    print(f"K={k}: inertia={km.inertia_:.2f}, silhouette={sil:.4f}")
