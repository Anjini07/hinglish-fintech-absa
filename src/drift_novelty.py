"""Chronological concept drift evaluation, mitigation, and held-out novelty detection."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import ASPECTS
from src.models import AspectSentimentPipeline


def _extract_pairs(df: pd.DataFrame) -> Tuple[List[str], List[List[str]], List[Tuple[str, str, str]]]:
    texts = df["review_text"].astype(str).tolist()
    aspect_lists = [a.split("|") if isinstance(a, str) and a else [] for a in df["aspects_str"]]
    sent_pairs: List[Tuple[str, str, str]] = []
    for txt, asp_str, sent_str in zip(texts, df["aspects_str"], df["sentiments_str"]):
        if not isinstance(asp_str, str) or not asp_str:
            continue
        asps = asp_str.split("|")
        sents = sent_str.split("|") if isinstance(sent_str, str) else []
        for a, s in zip(asps, sents):
            sent_pairs.append((txt, a, s))
    return texts, aspect_lists, sent_pairs


def evaluate_pipeline(model: AspectSentimentPipeline, df: pd.DataFrame, threshold: float = 0.45) -> Dict[str, float]:
    """Compute aspect macro F1 and sentiment macro F1 on a labeled DataFrame."""
    texts, aspect_lists, sent_pairs = _extract_pairs(df)
    if not texts:
        return {"aspect_macro_f1": 0.0, "sentiment_macro_f1": 0.0, "n": 0}

    y_true_asp = model.mlb.transform(aspect_lists)
    probs = model.predict_aspects_proba(texts)
    y_pred_asp = (probs >= threshold).astype(int)
    asp_f1 = float(f1_score(y_true_asp, y_pred_asp, average="macro", zero_division=0))

    if sent_pairs:
        y_true_sent = [s for _, _, s in sent_pairs]
        y_pred_sent = [model.predict_aspect_sentiment(t, a)[0] for t, a, _ in sent_pairs]
        sent_f1 = float(f1_score(y_true_sent, y_pred_sent, average="macro", zero_division=0))
    else:
        sent_f1 = 0.0

    return {
        "aspect_macro_f1": round(asp_f1, 4),
        "sentiment_macro_f1": round(sent_f1, 4),
        "n": len(texts),
    }


def run_chronological_drift_study(
    labeled_df: pd.DataFrame,
    n_periods: int = 5,
) -> Dict:
    """Split labeled data into chronological periods and compare:
    1. Static model (trained only on Period 1)
    2. Periodic Retraining (trained on immediately preceding period)
    3. Incremental / Recent-Data Augmentation (trained on Period 1 + preceding period)
    """
    df = labeled_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Quantile-based chronological buckets so every period has balanced volume
    df["period_idx"] = pd.qcut(df.index, q=n_periods, labels=False)

    period_labels = []
    for p in range(n_periods):
        sub = df[df["period_idx"] == p]
        start = sub["date"].min().strftime("%Y-%m")
        end = sub["date"].max().strftime("%Y-%m")
        period_labels.append(f"P{p+1} ({start} to {end})")

    # 1. Static model trained on P1
    p1_df = df[df["period_idx"] == 0]
    static_model = AspectSentimentPipeline()
    static_model.fit(*_extract_pairs(p1_df))

    results = []
    for p in range(1, n_periods):
        test_df = df[df["period_idx"] == p]
        prev_df = df[df["period_idx"] == p - 1]
        aug_df = pd.concat([p1_df, prev_df], ignore_index=True)

        static_scores = evaluate_pipeline(static_model, test_df)

        # 2. Periodic retraining on recent window (P_{t-1})
        retrain_model = AspectSentimentPipeline()
        retrain_model.fit(*_extract_pairs(prev_df))
        retrain_scores = evaluate_pipeline(retrain_model, test_df)

        # 3. Recent-data augmentation (P1 + P_{t-1})
        aug_model = AspectSentimentPipeline()
        aug_model.fit(*_extract_pairs(aug_df))
        aug_scores = evaluate_pipeline(aug_model, test_df)

        results.append({
            "period": period_labels[p],
            "period_num": p + 1,
            "n_test": len(test_df),
            "static_aspect_f1": static_scores["aspect_macro_f1"],
            "retrain_aspect_f1": retrain_scores["aspect_macro_f1"],
            "augmented_aspect_f1": aug_scores["aspect_macro_f1"],
            "static_sentiment_f1": static_scores["sentiment_macro_f1"],
            "retrain_sentiment_f1": retrain_scores["sentiment_macro_f1"],
            "augmented_sentiment_f1": aug_scores["sentiment_macro_f1"],
        })

    # Compute overall decay from P2 to Pn
    decay = 0.0
    mitigated_gain = 0.0
    if len(results) >= 2:
        decay = round(results[0]["static_aspect_f1"] - results[-1]["static_aspect_f1"], 4)
        mitigated_gain = round(results[-1]["augmented_aspect_f1"] - results[-1]["static_aspect_f1"], 4)

    return {
        "periods": period_labels,
        "timeline": results,
        "static_decay_p2_to_last": decay,
        "augmentation_gain_at_last": mitigated_gain,
    }


def evaluate_heldout_novelty_detection(
    labeled_df: pd.DataFrame,
    heldout_aspect: str = "Fraud & Trust",
    novelty_threshold: float = 0.35,
) -> Dict:
    """Hold out one complaint aspect, train on remaining aspects, and measure
    precision/recall of flagging held-out reviews as unfamiliar/novel.
    """
    known_aspects = [a for a in ASPECTS if a != heldout_aspect]

    def has_aspect(asp_str: str, target: str) -> bool:
        return isinstance(asp_str, str) and target in asp_str.split("|")

    is_heldout_only = labeled_df["aspects_str"].map(
        lambda s: isinstance(s, str) and s.split("|") == [heldout_aspect]
    )
    train_pool = labeled_df[~labeled_df["aspects_str"].map(lambda s: has_aspect(s, heldout_aspect))].copy()
    test_known = train_pool.sample(n=min(400, len(train_pool)), random_state=42)
    train_sub = train_pool.drop(test_known.index)

    test_novel = labeled_df[is_heldout_only].head(400)
    if len(test_novel) < 20:
        # Fallback to any review containing the heldout aspect
        test_novel = labeled_df[labeled_df["aspects_str"].map(lambda s: has_aspect(s, heldout_aspect))].head(400)

    model = AspectSentimentPipeline(aspects=known_aspects)
    texts, asp_lists, sent_pairs = _extract_pairs(train_sub)
    # Filter out heldout aspect just in case
    asp_lists = [[a for a in al if a != heldout_aspect] for al in asp_lists]
    sent_pairs = [(t, a, s) for t, a, s in sent_pairs if a != heldout_aspect]
    model.fit(texts, asp_lists, sent_pairs)

    eval_df = pd.concat([test_known, test_novel], ignore_index=True)
    y_true_novel = [0] * len(test_known) + [1] * len(test_novel)
    probs = model.predict_aspects_proba(eval_df["review_text"].astype(str).tolist())
    max_probs = np.max(probs, axis=1)
    y_pred_novel = (max_probs < novelty_threshold).astype(int)

    return {
        "heldout_aspect": heldout_aspect,
        "novelty_threshold": novelty_threshold,
        "n_known": len(test_known),
        "n_novel": len(test_novel),
        "precision": round(float(precision_score(y_true_novel, y_pred_novel, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_novel, y_pred_novel, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_novel, y_pred_novel, zero_division=0)), 4),
    }
