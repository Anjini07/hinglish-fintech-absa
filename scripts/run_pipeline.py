"""End-to-end local pipeline runner for Hinglish Fintech ABSA.

Steps:
1. Load cleaned_reviews.csv, preprocess text, and generate structured ABSA annotations
   (using lexicon_absa for fast local bootstrapping across all 42k+ reviews).
2. Train & evaluate the TF-IDF + LogisticRegression ABSA baseline on a stratified split,
   reporting macro F1 + 95% bootstrap CIs on:
   - Full test set
   - Hinglish-only subset
   - English-only subset
   - Spelling-perturbed Hinglish subset (Month 7 robustness test)
3. Run chronological concept drift & mitigation study (Static vs Periodic Retraining vs Augmented).
4. Run held-out novelty detection evaluation (precision/recall on unseen complaint types).
5. Save processed data, trained model, and JSON benchmark reports for the Streamlit dashboard.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, LABELED_CSV, PROCESSED_CSV, RAW_CLEANED_CSV, RESULTS_DIR
from src.drift_novelty import (
    _extract_pairs,
    evaluate_heldout_novelty_detection,
    run_chronological_drift_study,
)
from src.lexicon_absa import analyze_review_lexicon
from src.models import AspectSentimentPipeline, bootstrap_macro_f1
from src.preprocessing import perturb_hinglish_spelling


def build_processed_dataset(max_rows: int | None = None) -> pd.DataFrame:
    print(f"Loading {RAW_CLEANED_CSV}...")
    df = pd.read_csv(RAW_CLEANED_CSV)
    if max_rows:
        df = df.head(max_rows).copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "review_text"]).copy()

    records = []
    for row in df.itertuples(index=False):
        rating = int(row.rating) if pd.notna(row.rating) else None
        res = analyze_review_lexicon(str(row.review_text), rating=rating)
        asps = list(res["aspects"].keys())
        sents = [res["aspects"][a]["sentiment"] for a in asps]
        evidences = {a: res["aspects"][a]["evidence"] for a in asps}
        records.append({
            "normalized_text": res["normalized_text"],
            "aspects_str": "|".join(asps),
            "sentiments_str": "|".join(sents),
            "evidence_json": json.dumps(evidences),
            "overall_sentiment": res["overall_sentiment"],
            "is_novel_candidate": res["is_novel_candidate"],
            "n_aspects": len(asps),
        })

    ann_df = pd.DataFrame(records)
    out_df = pd.concat([df.reset_index(drop=True), ann_df], axis=1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(PROCESSED_CSV, index=False)
    print(f"Saved processed dataset ({len(out_df)} rows) -> {PROCESSED_CSV}")

    # Labeled subset: reviews with >= 1 detected aspect
    labeled_df = out_df[out_df["n_aspects"] > 0].copy()
    labeled_df.to_csv(LABELED_CSV, index=False)
    print(f"Saved aspect-labeled dataset ({len(labeled_df)} rows) -> {LABELED_CSV}")
    return out_df


def run_experiments(out_df: pd.DataFrame):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    labeled_df = out_df[out_df["n_aspects"] > 0].copy()

    # Sample up to 25,000 labeled reviews for stronger vocabulary & aspect coverage
    if len(labeled_df) > 25000:
        exp_df = labeled_df.sample(n=25000, random_state=42).copy()
    else:
        exp_df = labeled_df.copy()

    train_df, test_df = train_test_split(exp_df, test_size=0.25, random_state=42)

    print(f"Training TF-IDF + LogisticRegression ABSA model on {len(train_df)} reviews...")
    model = AspectSentimentPipeline()
    model.fit(*_extract_pairs(train_df))
    model_path = model.save()
    print(f"Saved trained model -> {model_path}")

    def eval_subset(sub_df: pd.DataFrame, perturb: bool = False):
        texts, asp_lists, sent_pairs = _extract_pairs(sub_df)
        if perturb:
            texts = [perturb_hinglish_spelling(t) for t in texts]
            sent_pairs = [(perturb_hinglish_spelling(t), a, s) for t, a, s in sent_pairs]

        y_true_asp = model.mlb.transform(asp_lists)
        probs = model.predict_aspects_proba(texts)
        y_pred_asp = (probs >= 0.45).astype(int)
        asp_f1, asp_lo, asp_hi = bootstrap_macro_f1(y_true_asp, y_pred_asp, n_boot=200)

        y_true_sent = np.array([s for _, _, s in sent_pairs])
        y_pred_sent = np.array([model.predict_aspect_sentiment(t, a)[0] for t, a, _ in sent_pairs])
        sent_f1, sent_lo, sent_hi = bootstrap_macro_f1(y_true_sent, y_pred_sent, n_boot=200)
        return {
            "n_reviews": len(sub_df),
            "aspect_macro_f1": round(asp_f1, 4),
            "aspect_ci95": [round(asp_lo, 4), round(asp_hi, 4)],
            "sentiment_macro_f1": round(sent_f1, 4),
            "sentiment_ci95": [round(sent_lo, 4), round(sent_hi, 4)],
        }

    hinglish_test = test_df[test_df["likely_hinglish"] == True]
    english_test = test_df[test_df["likely_hinglish"] == False]

    baseline_metrics = {
        "overall": eval_subset(test_df),
        "hinglish_only": eval_subset(hinglish_test),
        "english_only": eval_subset(english_test),
        "hinglish_spelling_perturbed": eval_subset(hinglish_test, perturb=True),
    }

    with open(RESULTS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(baseline_metrics, f, indent=2)
    print("Baseline metrics:", json.dumps(baseline_metrics, indent=2))

    # Chronological drift study
    print("Running chronological concept drift & mitigation study...")
    drift_res = run_chronological_drift_study(labeled_df, n_periods=5)
    with open(RESULTS_DIR / "drift_results.json", "w") as f:
        json.dump(drift_res, f, indent=2)
    print("Drift summary:", {
        "static_decay_p2_to_last": drift_res["static_decay_p2_to_last"],
        "augmentation_gain_at_last": drift_res["augmentation_gain_at_last"],
    })

    # Held-out novelty detection
    print("Running held-out novelty detection evaluation...")
    novelty_res = evaluate_heldout_novelty_detection(labeled_df, heldout_aspect="Fraud & Trust")
    with open(RESULTS_DIR / "novelty_results.json", "w") as f:
        json.dump(novelty_res, f, indent=2)
    print("Novelty detection:", novelty_res)


if __name__ == "__main__":
    df_proc = build_processed_dataset()
    run_experiments(df_proc)
