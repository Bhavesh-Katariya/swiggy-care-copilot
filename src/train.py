import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/processed/orders_model.csv")
df = pd.get_dummies(df, columns=["segment"], dtype=int)

drop_cols = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "distance_band",
    "refund_requested",
]
X = df.drop(columns=drop_cols).astype(float)
y = df["refund_requested"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train counts:", y_train.value_counts().to_dict())
print("Test counts:", y_test.value_counts().to_dict())

always_no = [0] * len(y_test)
print(f"Always no-refund accuracy: {accuracy_score(y_test, always_no):.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

print("\nLogistic Regression confusion matrix:")
print(confusion_matrix(y_test, lr_pred))
print(f"Precision: {precision_score(y_test, lr_pred):.4f}")
print(f"Recall: {recall_score(y_test, lr_pred):.4f}")
print(f"F1: {f1_score(y_test, lr_pred):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, lr_prob):.4f}")
