"""Explainable bias classifier (TF-IDF + logistic regression) with per-text explanations and safe persistence."""
from __future__ import annotations

import hashlib
import os
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from . import lexicon

# Keep negations and group words; only drop truly empty words.
_STOP = sorted(set(ENGLISH_STOP_WORDS) - {"not", "no", "never", "all", "every", "only", "more", "most", "than", "don"})


def clean(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text or "")
    return re.sub(r"[^a-z0-9'\s]", " ", text.lower())


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=1, stop_words=_STOP, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


class BiasModel:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline

    # ---------------- training / evaluation ----------------
    def fit(self, texts, labels) -> "BiasModel":
        self.pipeline = build().fit(list(texts), list(labels))
        return self

    @staticmethod
    def cross_validate(texts, labels, folds: int = 5) -> dict:
        """K-fold over UNIQUE texts. Still optimistic on template-generated data (see README)."""
        texts, labels = list(texts), np.asarray(labels)
        pred = cross_val_predict(build(), texts, labels, cv=StratifiedKFold(folds, shuffle=True, random_state=42))
        return {"accuracy": float(accuracy_score(labels, pred)), "f1": float(f1_score(labels, pred)), "n": len(texts)}

    @staticmethod
    def cross_source(train_texts, train_labels, test_texts, test_labels) -> dict:
        """Train on one source, test on another: the honest generalisation check."""
        m = BiasModel().fit(train_texts, train_labels)
        pred = [int(m.score(t)["probability"] >= 0.5) for t in test_texts]
        return {"accuracy": float(accuracy_score(test_labels, pred)), "f1": float(f1_score(test_labels, pred)), "n": len(pred)}

    # ---------------- inference ----------------
    def probability(self, text: str) -> float:
        return float(self.pipeline.predict_proba([text])[0][1])

    def explain(self, text: str, top: int = 6) -> list[dict]:
        """Words in THIS text that pushed the prediction toward biased (+) or unbiased (-)."""
        tfidf, clf = self.pipeline.named_steps["tfidf"], self.pipeline.named_steps["clf"]
        vec = tfidf.transform([text])
        names = tfidf.get_feature_names_out()
        contrib = vec.multiply(clf.coef_[0]).tocoo()
        items = sorted(((names[j], float(v)) for j, v in zip(contrib.col, contrib.data)), key=lambda x: -abs(x[1]))[:top]
        return [{"term": t, "weight": round(w, 3), "direction": "biased" if w > 0 else "unbiased"} for t, w in items]

    def score(self, text: str) -> dict:
        """Combined verdict: classifier probability + rule findings (rules can only raise the flag)."""
        p = self.probability(text)
        findings = lexicon.scan(text)
        biased = p >= 0.5 or bool(findings)
        if findings:
            p = max(p, 0.75)
        return {
            "label": "biased" if biased else "unbiased",
            "probability": round(p, 3),
            "confidence": "high" if abs(p - 0.5) >= 0.3 else "medium" if abs(p - 0.5) >= 0.15 else "low",
            "findings": [f.__dict__ for f in findings],
            "explanation": self.explain(text),
        }

    # ---------------- persistence (integrity-checked) ----------------
    def save(self, path: str) -> None:
        joblib.dump(self.pipeline, path)
        with open(path + ".sha256", "w") as fh:
            fh.write(_sha256(path))

    @classmethod
    def load(cls, path: str) -> "BiasModel":
        """Refuses a model file whose hash does not match the sidecar: loading pickles from untrusted files can run code."""
        side = path + ".sha256"
        if not os.path.exists(side) or open(side).read().strip() != _sha256(path):
            raise ValueError("model file is missing its .sha256 or does not match it; refusing to load")
        return cls(joblib.load(path))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
