"""Baseline ML models (TF-IDF + Linear/Logistic classifiers), bootstrap CIs, and word-level explainability."""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import ASPECTS, MODELS_DIR, SENTIMENTS
from src.preprocessing import preprocess_text

# Negation-safe stopword list: removes function words (the, in, of, you, this, and)
# while preserving negations & contrast cues (not, no, never, but, nahi, na, mat, lekin).
ABSA_STOPWORDS = sorted({
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "so", "than", "too", "very", "just", "also", "even", "still", "if", "while",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "this", "that", "these", "those",
    "it", "its", "itself", "i", "me", "my", "myself", "we", "our", "ours", "you",
    "your", "yours", "yourself", "he", "him", "his", "she", "her", "hers", "they",
    "them", "their", "theirs", "what", "which", "who", "whom", "first", "later",
    "same", "process", "continue", "forever", "going", "got", "get", "getting",
    # Hinglish filler words (preserving negations: nahi, na, mat, lekin, par, magar)
    "hai", "hain", "ho", "hoga", "hogi", "ka", "ki", "ke", "ko", "se", "me",
    "mein", "pe", "bhi", "toh", "hi", "ye", "yeh", "wo", "woh", "kya", "jo",
    "jab", "tab", "ab", "aur", "ya", "kar", "karo", "kiya", "raha", "rahi",
    "gaya", "gayi", "tha", "thi", "the", "ek", "koi",
})


def bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute macro F1-score with 95% bootstrap confidence interval."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    base = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return base, float(lo), float(hi)


class AspectSentimentPipeline:
    """Two-stage TF-IDF + LogisticRegression ABSA pipeline with word-level explanations."""

    def __init__(self, aspects: Optional[List[str]] = None):
        self.aspects = aspects or list(ASPECTS)
        self.mlb = MultiLabelBinarizer(classes=self.aspects)
        self.mlb.fit([self.aspects])

        self.aspect_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            max_df=0.85,
            sublinear_tf=True,
            stop_words=ABSA_STOPWORDS,
        )
        self.aspect_clf = OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced", C=3.0)
        )

        self.sent_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            max_df=0.85,
            sublinear_tf=True,
            stop_words=ABSA_STOPWORDS,
        )
        self.sent_clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=3.0,
        )
        self.is_fitted = False

    def fit(
        self,
        texts: List[str],
        aspect_lists: List[List[str]],
        sent_pairs: List[Tuple[str, str, str]],
    ) -> "AspectSentimentPipeline":
        """Fit aspect extractor and aspect-conditioned sentiment classifier.

        Args:
            texts: Raw or preprocessed review texts.
            aspect_lists: List of aspect-name lists per review.
            sent_pairs: List of (review_text, aspect_name, sentiment_label) triples.
        """
        norm_texts = [preprocess_text(t) for t in texts]
        Y_asp = self.mlb.transform(aspect_lists)
        X_asp = self.aspect_vec.fit_transform(norm_texts)
        self.aspect_clf.fit(X_asp, Y_asp)

        if sent_pairs:
            sent_inputs = [
                f"__aspect_{asp.lower().replace(' ', '_')}__ {preprocess_text(txt)}"
                for txt, asp, _ in sent_pairs
            ]
            y_sent = [lbl for _, _, lbl in sent_pairs]
            X_sent = self.sent_vec.fit_transform(sent_inputs)
            self.sent_clf.fit(X_sent, y_sent)

        self.is_fitted = True
        return self

    def predict_aspects_proba(self, texts: List[str]) -> np.ndarray:
        norm_texts = [preprocess_text(t) for t in texts]
        X = self.aspect_vec.transform(norm_texts)
        return self.aspect_clf.predict_proba(X)

    def predict_aspect_sentiment(self, text: str, aspect: str) -> Tuple[str, Dict[str, float]]:
        norm = preprocess_text(text)
        inp = f"__aspect_{aspect.lower().replace(' ', '_')}__ {norm}"
        X = self.sent_vec.transform([inp])
        probs = self.sent_clf.predict_proba(X)[0]
        classes = list(self.sent_clf.classes_)
        prob_map = {c: float(p) for c, p in zip(classes, probs)}
        pred = classes[int(np.argmax(probs))]
        return pred, prob_map

    def explain_tokens(
        self,
        text: str,
        aspect: str,
        sentiment: str,
        top_k: int = 6,
    ) -> List[Tuple[str, float]]:
        """Return top contributing tokens (token, weight) for the predicted aspect & sentiment."""
        norm = preprocess_text(text)
        # Aspect feature contributions
        X_asp = self.aspect_vec.transform([norm])
        asp_idx = self.aspects.index(aspect)
        asp_est = self.aspect_clf.estimators_[asp_idx]
        asp_feats = self.aspect_vec.get_feature_names_out()

        contribs: Dict[str, float] = {}
        row = X_asp.tocoo()
        for col, val in zip(row.col, row.data):
            tok = asp_feats[col]
            if tok.startswith("__aspect_"):
                continue
            contribs[tok] = contribs.get(tok, 0.0) + float(val * asp_est.coef_[0][col])

        # Sentiment feature contributions for predicted class
        inp = f"__aspect_{aspect.lower().replace(' ', '_')}__ {norm}"
        X_sent = self.sent_vec.transform([inp])
        sent_feats = self.sent_vec.get_feature_names_out()
        sent_classes = list(self.sent_clf.classes_)
        if sentiment in sent_classes:
            s_idx = sent_classes.index(sentiment)
            s_row = X_sent.tocoo()
            for col, val in zip(s_row.col, s_row.data):
                tok = sent_feats[col]
                if tok.startswith("__aspect_"):
                    continue
                contribs[tok] = contribs.get(tok, 0.0) + float(val * self.sent_clf.coef_[s_idx][col])

        ranked = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return ranked[:top_k]

    def predict_single(
        self,
        text: str,
        aspect_threshold: float = 0.45,
        novelty_threshold: float = 0.35,
    ) -> Dict:
        """Predict aspects, sentiments, word-level explanations, and novelty flag for one review."""
        t0 = time.perf_counter()
        probs = self.predict_aspects_proba([text])[0]
        max_prob = float(np.max(probs))

        aspects_out: Dict[str, Dict] = {}
        for asp, p in zip(self.aspects, probs):
            if p >= aspect_threshold:
                sent, sent_probs = self.predict_aspect_sentiment(text, asp)
                explanations = self.explain_tokens(text, asp, sent, top_k=6)
                aspects_out[asp] = {
                    "probability": float(p),
                    "sentiment": sent,
                    "sentiment_probs": sent_probs,
                    "evidence": [tok for tok, _ in explanations],
                    "token_weights": explanations,
                }

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "normalized_text": preprocess_text(text),
            "aspects": aspects_out,
            "max_aspect_prob": max_prob,
            "is_novel_candidate": max_prob < novelty_threshold,
            "latency_ms": round(latency_ms, 2),
        }

    def save(self, path: Optional[Path] = None) -> Path:
        out_dir = Path(path) if path else MODELS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "tfidf_svm_absa.joblib"
        joblib.dump(self, model_path)
        return model_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AspectSentimentPipeline":
        model_path = Path(path) if path else (MODELS_DIR / "tfidf_svm_absa.joblib")
        pipe = joblib.load(model_path)
        # Compatibility patch when loading a model saved with newer scikit-learn
        # (which removed `multi_class`) into an older scikit-learn runtime.
        for est in getattr(pipe.aspect_clf, "estimators_", []):
            if not hasattr(est, "multi_class"):
                est.multi_class = "auto"
        if hasattr(pipe, "sent_clf") and not hasattr(pipe.sent_clf, "multi_class"):
            pipe.sent_clf.multi_class = "auto"
        return pipe
