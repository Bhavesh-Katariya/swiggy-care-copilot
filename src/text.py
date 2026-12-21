import math
import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"\border\s*#?ord\d+\b", " ", s)
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return s.split()


def preprocess(s):
    tokens = [w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]
    stemmed = []
    for w in tokens:
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 4 and w.endswith("es"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        stemmed.append(w)
    return stemmed


def tfidf_manual(corpus, doc_index, term):
    doc = corpus[doc_index]
    terms = doc.split() if isinstance(doc, str) else list(doc)
    if not terms:
        return 0.0
    count = terms.count(term)
    if count == 0:
        return 0.0
    tf = count / len(terms)
    doc_freq = sum(1 for d in corpus if term in (d.split() if isinstance(d, str) else d))
    idf = math.log(len(corpus) / doc_freq)
    return tf * idf


def classify_ticket(text):
    model = joblib.load("models/ticket_tfidf_v1.pkl")
    cleaned = " ".join(preprocess(text))
    probs = model.predict_proba([cleaned])[0]
    best_idx = int(probs.argmax())
    return str(model.classes_[best_idx]), float(probs[best_idx])
