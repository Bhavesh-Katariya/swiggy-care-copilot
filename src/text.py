import re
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
