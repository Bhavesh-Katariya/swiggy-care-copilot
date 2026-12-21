import sys
sys.path.append(".")

import joblib
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from src.text import clean_text, preprocess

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

# Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch MLP
embedder = SentenceTransformer("all-MiniLM-L6-v2")
X_train_clean = [" ".join(clean_text(t)) for t in X_train]
X_test_clean = [" ".join(clean_text(t)) for t in X_test]

X_train_emb = embedder.encode(X_train_clean)
X_test_emb = embedder.encode(X_test_clean)
assert X_train_emb.shape[1] == 384 and X_test_emb.shape[1] == 384

label_to_idx = {label: i for i, label in enumerate(labels)}
X_train_t = torch.tensor(X_train_emb, dtype=torch.float32)
X_test_t = torch.tensor(X_test_emb, dtype=torch.float32)
y_train_t = torch.tensor([label_to_idx[y] for y in y_train], dtype=torch.long)
y_test_t = torch.tensor([label_to_idx[y] for y in y_test], dtype=torch.long)

torch.manual_seed(42)
mlp = nn.Sequential(
    nn.Linear(384, 64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, len(labels)),
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001)

print("\nClassifier 2 Training Loss (every 10 epochs):")
mlp.train()
for epoch in range(1, 101):
    optimizer.zero_grad()
    logits = mlp(X_train_t)
    loss = criterion(logits, y_train_t)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.4f}")

mlp.eval()
with torch.no_grad():
    train_pred2_idx = mlp(X_train_t).argmax(dim=1).numpy()
    test_pred2_idx = mlp(X_test_t).argmax(dim=1).numpy()

train_pred2 = [labels[i] for i in train_pred2_idx]
pred2 = [labels[i] for i in test_pred2_idx]
print(f"\nClassifier 2 Train Macro-F1: {f1_score(y_train, train_pred2, average='macro'):.4f}")
print(f"Classifier 2 Test Macro-F1: {f1_score(y_test, pred2, average='macro'):.4f}")
print(classification_report(y_test, pred2, labels=labels, digits=4))
print(pd.DataFrame(confusion_matrix(y_test, pred2, labels=labels), index=labels, columns=labels))

torch.save(mlp.state_dict(), "models/ticket_mlp_v1.pt")
print("Saved models/ticket_mlp_v1.pt")
