"""Analyze user-uploaded CSV or Excel review datasets on the fly."""

import json
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.drift_novelty import (
    _extract_pairs,
    evaluate_heldout_novelty_detection,
    run_chronological_drift_study,
)
from src.lexicon_absa import analyze_review_lexicon
from src.models import AspectSentimentPipeline, bootstrap_macro_f1
from src.preprocessing import perturb_hinglish_spelling

HINGLISH_WORDS = [
    "hai", "hain", "nahi", "nahin", "accha", "acha", "achha", "bahut", "bohot",
    "bhai", "kya", "kyu", "kyun", "paisa", "paise", "thik", "theek", "karo",
    "karna", "hua", "hoga", "raha", "rha", "wala", "waala", "bakwas", "bekar",
    "kharab", "ganda", "mast", "badiya", "badhiya", "chalu", "gaya", "diya",
    "liya", "mila", "milta", "chahiye", "zyada", "jyada", "pareshan", "dikkat",
    "sahi", "galat", "abhi", "kuch", "sab", "mera", "meri", "aap", "apka",
    "aapka", "kaise", "jaldi", "bilkul", "ekdum", "rupaye", "rupay",
    "fraud", "scam", "kyunki", "lekin", "fir", "phir", "waqt",
]
_HINGLISH_RE = re.compile(r"\b(" + "|".join(HINGLISH_WORDS) + r")\b", re.IGNORECASE)


def analyze_uploaded_dataframe(
    raw_df: pd.DataFrame,
    text_col: str,
    app_col: Optional[str] = None,
    date_col: Optional[str] = None,
    rating_col: Optional[str] = None,
    default_app_name: str = "Uploaded App",
) -> Tuple[pd.DataFrame, Dict]:
    """Process an uploaded DataFrame and compute ABSA labels + live benchmarks/drift/novelty."""
    df = pd.DataFrame()
    df["review_text"] = raw_df[text_col].fillna("").astype(str)
    df = df[df["review_text"].str.strip().str.len() >= 3].copy()

    if app_col and app_col in raw_df.columns:
        df["app"] = raw_df.loc[df.index, app_col].fillna(default_app_name).astype(str)
    else:
        df["app"] = default_app_name

    if date_col and date_col in raw_df.columns:
        df["date"] = pd.to_datetime(raw_df.loc[df.index, date_col], errors="coerce")
        fallback_dt = pd.Timestamp.today().normalize()
        df["date"] = df["date"].fillna(fallback_dt)
    else:
        df["date"] = pd.Timestamp.today().normalize()

    if rating_col and rating_col in raw_df.columns:
        df["rating"] = pd.to_numeric(raw_df.loc[df.index, rating_col], errors="coerce")
    else:
        df["rating"] = np.nan

    df["likely_hinglish"] = df["review_text"].map(lambda t: bool(_HINGLISH_RE.search(t)))

    records = []
    for row in df.itertuples(index=False):
        rating_val = int(row.rating) if pd.notna(row.rating) else None
        res = analyze_review_lexicon(row.review_text, rating=rating_val)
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

    ann_df = pd.DataFrame(records, index=df.index)
    out_df = pd.concat([df, ann_df], axis=1)
    out_df["month"] = out_df["date"].dt.to_period("M").astype(str)
    out_df["week"] = out_df["date"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")

    # Compute live benchmarks, drift, and novelty if dataset is large enough
    results: Dict[str, Optional[dict]] = {
        "baseline_metrics": None,
        "drift_results": None,
        "novelty_results": None,
        "trained_model": None,
    }

    labeled_df = out_df[out_df["n_aspects"] > 0].copy()
    if len(labeled_df) >= 60:
        exp_df = labeled_df.sample(n=min(5000, len(labeled_df)), random_state=42)
        train_df, test_df = train_test_split(exp_df, test_size=0.25, random_state=42)
        model = AspectSentimentPipeline()
        model.fit(*_extract_pairs(train_df))
        results["trained_model"] = model

        def _eval(sub_df: pd.DataFrame, perturb: bool = False):
            if len(sub_df) < 5:
                return None
            texts, asp_lists, sent_pairs = _extract_pairs(sub_df)
            if perturb:
                texts = [perturb_hinglish_spelling(t) for t in texts]
                sent_pairs = [(perturb_hinglish_spelling(t), a, s) for t, a, s in sent_pairs]
            if not sent_pairs:
                return None
            y_true_asp = model.mlb.transform(asp_lists)
            probs = model.predict_aspects_proba(texts)
            y_pred_asp = (probs >= 0.45).astype(int)
            asp_f1, asp_lo, asp_hi = bootstrap_macro_f1(y_true_asp, y_pred_asp, n_boot=100)

            y_true_sent = np.array([s for _, _, s in sent_pairs])
            y_pred_sent = np.array([model.predict_aspect_sentiment(t, a)[0] for t, a, _ in sent_pairs])
            sent_f1, sent_lo, sent_hi = bootstrap_macro_f1(y_true_sent, y_pred_sent, n_boot=100)
            return {
                "n_reviews": len(sub_df),
                "aspect_macro_f1": round(asp_f1, 4),
                "aspect_ci95": [round(asp_lo, 4), round(asp_hi, 4)],
                "sentiment_macro_f1": round(sent_f1, 4),
                "sentiment_ci95": [round(sent_lo, 4), round(sent_hi, 4)],
            }

        metrics_dict = {}
        ov = _eval(test_df)
        if ov:
            metrics_dict["overall"] = ov
        hing_test = test_df[test_df["likely_hinglish"] == True]
        eng_test = test_df[test_df["likely_hinglish"] == False]
        if _eval(hing_test):
            metrics_dict["hinglish_only"] = _eval(hing_test)
            metrics_dict["hinglish_spelling_perturbed"] = _eval(hing_test, perturb=True)
        if _eval(eng_test):
            metrics_dict["english_only"] = _eval(eng_test)
        if metrics_dict:
            results["baseline_metrics"] = metrics_dict

    if len(labeled_df) >= 80 and labeled_df["date"].nunique() >= 4:
        try:
            n_per = min(5, max(2, labeled_df["date"].nunique()))
            results["drift_results"] = run_chronological_drift_study(labeled_df, n_periods=n_per)
        except Exception:
            results["drift_results"] = None

    if len(labeled_df) >= 80:
        try:
            # Pick an aspect that actually appears in the uploaded dataset
            asp_counts: Dict[str, int] = {}
            for s in labeled_df["aspects_str"]:
                for a in str(s).split("|"):
                    if a:
                        asp_counts[a] = asp_counts.get(a, 0) + 1
            if len(asp_counts) >= 2:
                heldout = sorted(asp_counts.items(), key=lambda kv: kv[1], reverse=True)[min(1, len(asp_counts) - 1)][0]
                results["novelty_results"] = evaluate_heldout_novelty_detection(labeled_df, heldout_aspect=heldout)
        except Exception:
            results["novelty_results"] = None

    return out_df, results
