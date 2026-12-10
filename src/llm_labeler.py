"""Google Gemini API integration for LLM-assisted ABSA labeling and comparison.

Automatically falls back to lexicon_absa when GEMINI_API_KEY is not provided
or when offline mode is selected.
"""

import json
import os
from typing import Dict, List, Optional

from sklearn.metrics import cohen_kappa_score

from src.config import ASPECTS, SENTIMENTS
from src.lexicon_absa import analyze_review_lexicon


def is_gemini_available(api_key: Optional[str] = None) -> bool:
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    return bool(key.strip())


def analyze_review_gemini(
    review_text: str,
    api_key: Optional[str] = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> Dict:
    """Analyze a single Hinglish/English fintech review using Google Gemini API.

    Returns a dict matching analyze_review_lexicon's schema, plus `source: 'gemini'`.
    Falls back gracefully to lexicon_absa if no key or if API call fails.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        res = analyze_review_lexicon(review_text)
        res["source"] = "lexicon_fallback"
        return res

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        prompt = f"""You are an expert annotator for Indian fintech app reviews written in Hinglish (Hindi in Roman script) or English.
Given the review below, identify which of the following aspects are mentioned, the sentiment towards each mentioned aspect ({', '.join(SENTIMENTS)}), and the exact words/phrases from the review that justify each prediction.
Also set "is_novel_candidate": true if the review describes a complaint or topic that does NOT fit any of the 8 known aspects.

Known aspects:
{json.dumps(ASPECTS, indent=2)}

Return ONLY valid JSON with this schema:
{{
  "aspects": {{
    "<Aspect Name>": {{
      "sentiment": "Positive" | "Neutral" | "Negative",
      "evidence": ["word1", "word2"]
    }}
  }},
  "overall_sentiment": "Positive" | "Neutral" | "Negative",
  "is_novel_candidate": false
}}

Review: \"\"\"{review_text}\"\"\"
"""
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        data = json.loads(response.text)
        # Validate aspect names
        clean_aspects = {}
        for asp, info in data.get("aspects", {}).items():
            if asp in ASPECTS and isinstance(info, dict):
                sent = info.get("sentiment", "Neutral")
                if sent not in SENTIMENTS:
                    sent = "Neutral"
                ev = [str(w) for w in info.get("evidence", [])][:8]
                clean_aspects[asp] = {"sentiment": sent, "evidence": ev}

        return {
            "normalized_text": review_text,
            "aspects": clean_aspects,
            "overall_sentiment": data.get("overall_sentiment", "Neutral"),
            "is_novel_candidate": bool(data.get("is_novel_candidate", len(clean_aspects) == 0)),
            "source": f"gemini ({model_name})",
        }
    except Exception as exc:
        res = analyze_review_lexicon(review_text)
        res["source"] = f"lexicon_fallback (error: {exc})"
        return res


def compute_inter_annotator_kappa(
    labels_a: List[str],
    labels_b: List[str],
) -> float:
    """Compute Cohen's kappa between two annotators (e.g. Human vs. Gemini)."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        return 0.0
    return float(cohen_kappa_score(labels_a, labels_b))
