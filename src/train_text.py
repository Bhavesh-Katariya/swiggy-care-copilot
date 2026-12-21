import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from src.text import preprocess

tickets = pd.read_csv("data/raw/tickets.csv")
X_train, X_test, y_train, y_test = train_test_split(
    tickets["ticket_text"],
    tickets["category"],
    test_size=0.2,
    random_state=42,
    stratify=tickets["category"],
)

X_train_prep = [" ".join(preprocess(t)) for t in X_train]
X_test_prep = [" ".join(preprocess(t)) for t in X_test]

clf1 = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(random_state=42, max_iter=1000),
)
clf1.fit(X_train_prep, y_train)
pred1 = clf1.predict(X_test_prep)

labels = sorted(tickets["category"].unique())
print(f"Classifier 1 Macro-F1: {f1_score(y_test, pred1, average='macro'):.4f}")
print(classification_report(y_test, pred1, labels=labels, digits=4))
print(pd.DataFrame(confusion_matrix(y_test, pred1, labels=labels), index=labels, columns=labels))

joblib.dump(clf1, "models/ticket_tfidf_v1.pkl")
print("Saved models/ticket_tfidf_v1.pkl")
