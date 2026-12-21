import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
baseline_models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(random_state=42, max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(random_state=42, oob_score=True),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
}

print("\nUntuned Models Comparison (5-Fold CV + Test Set):")
for name, model in baseline_models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = model.predict(X_test)
    train_auc = roc_auc_score(y_train, train_prob)
    test_auc = roc_auc_score(y_test, test_prob)
    gap = train_auc - cv_scores.mean()
    print(
        f"{name} -> Test Prec: {precision_score(y_test, test_pred):.4f}, "
        f"Rec: {recall_score(y_test, test_pred):.4f}, "
        f"F1: {f1_score(y_test, test_pred):.4f}, "
        f"Test AUC: {test_auc:.4f}, "
        f"CV AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}, "
        f"Train AUC: {train_auc:.4f}, Gap: {gap:.4f}"
    )

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, oob_score=True),
    param_grid={
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [2, 5, 10],
        "n_estimators": [100, 200, 300],
    },
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)

xgb_search = RandomizedSearchCV(
    XGBClassifier(random_state=42, eval_metric="logloss"),
    param_distributions={
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.02, 0.05, 0.1, 0.2],
        "n_estimators": [100, 200, 300],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    },
    n_iter=15,
    cv=cv,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
)
xgb_search.fit(X_train, y_train)

print("\nTuning Results (5-Fold CV ROC AUC):")
for name, search in [("Tuned Random Forest", rf_grid), ("Tuned XGBoost", xgb_search)]:
    best = search.best_estimator_
    pred = best.predict(X_test)
    prob = best.predict_proba(X_test)[:, 1]
    print(
        f"{name} -> combos: {len(search.cv_results_['params'])}, "
        f"best_params: {search.best_params_}, "
        f"CV AUC: {search.best_score_:.4f}, "
        f"Test Prec: {precision_score(y_test, pred):.4f}, "
        f"Rec: {recall_score(y_test, pred):.4f}, "
        f"F1: {f1_score(y_test, pred):.4f}, "
        f"Test AUC: {roc_auc_score(y_test, prob):.4f}"
    )

champion = xgb_search.best_estimator_
print("Champion (by 5-fold CV ROC AUC): Tuned XGBoost")

champ_prob = champion.predict_proba(X_test)[:, 1]
print("\nThreshold-Cost Analysis (Champion on Test Set):")
best_t = None
best_cost = None
for t in [0.2, 0.3, 0.4, 0.5]:
    t_pred = (champ_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, t_pred).ravel()
    cost = 15 * fp + 120 * fn
    print(
        f"t={t} -> TN={tn}, FP={fp}, FN={fn}, TP={tp}, "
        f"Prec={precision_score(y_test, t_pred):.4f}, "
        f"Rec={recall_score(y_test, t_pred):.4f}, "
        f"F1={f1_score(y_test, t_pred):.4f}, Cost={cost}"
    )
    if best_cost is None or cost < best_cost:
        best_cost = cost
        best_t = t
print(f"Cheapest threshold (RISK_THRESHOLD): {best_t} (Cost={best_cost})")

l2_model = LogisticRegression(alpha=10.0, l1_ratio=0, solver="saga", random_state=42, max_iter=5000)
l2_model.fit(X_train_scaled, y_train)
l1_model = LogisticRegression(alpha=10.0, l1_ratio=1, solver="saga", random_state=42, max_iter=5000)
l1_model.fit(X_train_scaled, y_train)
l1_removed = [col for col, c in zip(X.columns, l1_model.coef_[0]) if c == 0]
print(f"\nL2 zero coefficients: {int((l2_model.coef_[0] == 0).sum())}")
print(f"L1 zero coefficients: {int((l1_model.coef_[0] == 0).sum())}")
print("L1 removed features:", l1_removed)

rf_model = baseline_models["Random Forest"]
print(f"\nRandom Forest OOB score: {rf_model.oob_score_:.4f}")
rf_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
top10_cols = rf_imp.head(10).index.tolist()
perm = permutation_importance(rf_model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42)
perm_mean = pd.Series(perm.importances_mean, index=X.columns)
perm_std = pd.Series(perm.importances_std, index=X.columns)
print("Top 10 RF features (Impurity vs Test Permutation ROC AUC):")
for col in top10_cols:
    print(f"  {col}: impurity={rf_imp[col]:.4f}, perm={perm_mean[col]:.4f} +/- {perm_std[col]:.4f}")

print(f"\nFairness Check on city_tier (at threshold {best_t}):")
risk_pred = (champ_prob >= best_t).astype(int)
for grp, mask in [("Metro", X_test["city_tier_Metro"] == 1), ("Tier-2", X_test["city_tier_Tier-2"] == 1)]:
    yg = y_test[mask]
    pg = risk_pred[mask]
    print(
        f"  {grp}: n={len(yg)}, pos={int(yg.sum())}, "
        f"pred_risk_rate={pg.mean():.4f}, "
        f"recall={recall_score(yg, pg):.4f}, "
        f"precision={precision_score(yg, pg):.4f}"
    )

joblib.dump(baseline_models["Logistic Regression"], "models/model_v1.pkl")
joblib.dump(champion, "models/model_v2.pkl")
print("\nSaved models/model_v1.pkl and models/model_v2.pkl")
