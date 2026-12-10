"""Fast, interpretable Hinglish + English Aspect-Based Sentiment Analysis (ABSA) engine.

Used for:
1. Offline / zero-API-key fallback when Gemini API key is not configured.
2. Silver-label bootstrapping across the 42k+ reviews in cleaned_reviews.csv.
3. Word-level evidence extraction and rule-based novelty flagging.
"""

import re
from typing import Dict, List, Tuple

from src.config import ASPECTS
from src.preprocessing import preprocess_text

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Payments & Transactions": [
        "payment", "pay", "upi", "transaction", "transfer", "money", "paisa",
        "rupaye", "deduct", "deducted", "cut", "debited", "credit", "credited",
        "pending", "failed", "fail", "stuck", "bank", "server", "recharge",
        "bill", "autopay", "mandate", "qr", "scan", "balance", "upi lite",
        "wallet", "send money", "receive", "neft", "imps",
        # Hindi (Devanagari)
        "पेमेंट", "पैसे", "पैसा", "रुपये", "रुपए", "ट्रांजेक्शन", "ट्रांसफर",
        "बैंक", "बैलेंस", "रिचार्ज", "बिल", "ऑटोपे", "यूपीआई", "भुगतान",
        "कट", "कटे", "काटे", "पेंडिंग", "फेल", "अटका", "खाता", "अकाउंट", "वॉलेट",
    ],
    "Fraud & Trust": [
        "fraud", "scam", "cheat", "cheating", "cheater", "dhokha", "fake",
        "loot", "chori", "unauthorized", "unauthorised", "hacked", "hack",
        "phishing", "spam", "rbi", "sebi", "cyber", "police", "stolen",
        "trust", "unsafe", "hidden charge", "hidden charges", "chor",
        "thug", "scammer", "fraudster",
        # Hindi (Devanagari)
        "फ्रॉड", "धोखा", "चोरी", "चोर", "लूट", "फर्जी", "स्कैम", "हैक",
        "ठगी", "भरोसा", "विश्वास", "सुरक्षित", "असुरक्षित", "बेवकूफ", "मूर्ख",
    ],
    "Customer Support": [
        "customer care", "customer service", "support", "helpdesk", "helpline",
        "ticket", "complaint", "complain", "agent", "executive", "bot",
        "chatbot", "reply", "response", "respond", "refund", "resolution",
        "resolve", "toll free", "call center", "care", "team",
        # Hindi (Devanagari)
        "कस्टमर", "केयर", "सपोर्ट", "हेल्प", "मदद", "शिकायत", "रिफंड",
        "वापस", "वापसी", "जवाब", "कॉल", "सहायता", "हेल्पलाइन",
    ],
    "App Speed & Performance": [
        "slow", "fast", "speed", "smooth", "lag", "lagging", "hang",
        "hanging", "freeze", "freezing", "loading", "load", "stuck",
        "responsive", "quick", "instant", "timepass", "wait", "waiting",
        "battery", "heavy", "lightweight",
        # Hindi (Devanagari)
        "धीमा", "स्लो", "तेज", "फास्ट", "स्पीड", "हैंग", "लोडिंग", "रुक",
        "स्मूथ", "तुरंत", "इंतजार", "बैटरी",
    ],
    "UI & Usability": [
        "ui", "interface", "design", "look", "looks", "layout", "theme",
        "boxy", "ugly", "clean", "minimalist", "clutter", "cluster",
        "user friendly", "easy", "simple", "confusing", "complicated",
        "navigation", "dark mode", "screen", "option", "feature", "features",
        # Hindi (Devanagari)
        "डिजाइन", "इंटरफेस", "आसान", "सरल", "मुश्किल", "फीचर", "फीचर्स",
        "विकल्प", "ऑप्शन", "स्क्रीन", "विज्ञापन", "ऐप", "एप्लीकेशन",
    ],
    "Login & KYC": [
        "login", "log in", "signin", "sign in", "otp", "kyc", "aadhaar",
        "aadhar", "pan", "verify", "verification", "pin", "mpin", "password",
        "biometric", "fingerprint", "blocked", "locked", "suspend", "suspended",
        "account", "register", "registration", "sim", "device",
        # Hindi (Devanagari)
        "लॉगिन", "ओटीपी", "केवाईसी", "आधार", "पैन", "पिन", "पासवर्ड",
        "ब्लॉक", "लॉक", "बंद", "वेरिफाई", "रजिस्टर", "सिम",
    ],
    "Rewards & Offers": [
        "cashback", "reward", "rewards", "offer", "offers", "scratch",
        "scratch card", "coin", "coins", "coupon", "voucher", "discount",
        "refer", "referral", "bonus", "points", "prize", "loot", "redeem",
        # Hindi (Devanagari)
        "कैशबैक", "रिवॉर्ड", "ऑफर", "कूपन", "वाउचर", "डिस्काउंट",
        "बोनस", "रेफर", "स्क्रैच", "इनाम",
    ],
    "Bugs & Updates": [
        "bug", "bugs", "crash", "crashing", "crashed", "force close",
        "update", "updated", "version", "glitch", "glitches", "error",
        "issue", "technical issue", "problem", "dikkat", "not working",
        "kaam nahi", "band", "uninstall", "reinstall",
        # Hindi (Devanagari)
        "बग", "क्रैश", "अपडेट", "वर्जन", "एरर", "समस्या", "दिक्कत",
        "परेशानी", "प्रॉब्लम", "खराब", "डिलीट", "अनइंस्टॉल", "काम",
    ],
}

POSITIVE_WORDS = {
    "good", "great", "best", "nice", "awesome", "amazing", "excellent",
    "super", "superb", "love", "loved", "like", "liked", "fast", "smooth",
    "easy", "simple", "clean", "helpful", "quick", "instant", "reliable",
    "safe", "secure", "accha", "badhiya", "mast", "shaandaar", "theek",
    "sahi", "thumbsup_emoji", "heart_emoji", "love_emoji", "happy_emoji",
    "fire_emoji", "hundred_emoji", "star_emoji", "working", "resolved",
    # Hindi (Devanagari)
    "अच्छा", "अच्छी", "अच्छे", "बढ़िया", "बेहतरीन", "मस्त", "शानदार",
    "सही", "ठीक", "तेज", "आसान", "सुरक्षित", "पसंद", "उपयोगी", "शुभ",
}

NEGATIVE_WORDS = {
    "bad", "worst", "terrible", "horrible", "pathetic", "useless", "waste",
    "poor", "slow", "lag", "lagging", "hang", "hanging", "crash", "crashing",
    "fail", "failed", "failure", "pending", "stuck", "deducted", "cut",
    "fraud", "scam", "cheat", "cheating", "fake", "ugly", "boxy", "clutter",
    "annoying", "angry", "frustrating", "disappointed", "bekar", "bakwas",
    "kharab", "ganda", "ghatiya", "faltu", "pareshan", "dikkat", "dhokha",
    "chori", "loot", "band", "blocked", "locked", "error", "problem",
    "issue", "angry_emoji", "thumbsdown_emoji", "heartbreak_emoji",
    "crying_emoji", "sad_emoji", "disgust_emoji", "bad_emoji", "warning_emoji",
    "alert_emoji", "unresponsive", "rude", "never", "dont", "don't",
    "cancelled", "canceled", "cancel", "cheap", "trick", "cheated",
    # Hindi (Devanagari)
    "बेकार", "बकवास", "खराब", "गंदा", "गंदी", "घटिया", "फालतू", "परेशान",
    "परेशानी", "दिक्कत", "धोखा", "चोरी", "लूट", "बंद", "गलत", "फ्रॉड",
    "फर्जी", "धीमा", "फेल", "समस्या", "बेवकूफ", "मूर्ख", "कमीना", "नकली",
}

NEGATIONS = {"not", "no", "never", "nahi", "na", "mat", "dont", "don't", "cant", "can't", "wont", "नहीं", "ना", "मत"}
INTENSIFIERS = {"very", "too", "so", "extremely", "bahut", "ekdum", "bilkul", "zyada", "बहुत", "ज्यादा", "बिल्कुल", "एकदम", "महा"}

_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,\n।]+|\b(?:but|lekin|par|magar|though|although|however|लेकिन|पर|मगर)\b", re.IGNORECASE)


def _score_clause(tokens: List[str]) -> Tuple[str, List[str]]:
    """Compute sentiment polarity and matched cue words for a single clause."""
    score = 0.0
    cues: List[str] = []
    n = len(tokens)
    for i, tok in enumerate(tokens):
        weight = 1.0
        # Check preceding 2 tokens for intensifier or negation
        prev_window = tokens[max(0, i - 2):i]
        if any(p in INTENSIFIERS for p in prev_window):
            weight *= 1.5
        negated = any(p in NEGATIONS for p in prev_window)

        if tok in POSITIVE_WORDS:
            val = -weight if negated else weight
            score += val
            cues.append(tok)
        elif tok in NEGATIVE_WORDS:
            val = weight * 0.5 if negated else -weight
            score += val
            cues.append(tok)

    if score > 0.25:
        return "Positive", cues
    if score < -0.25:
        return "Negative", cues
    return "Neutral", cues


def analyze_review_lexicon(text: str, rating: int | None = None) -> Dict:
    """Extract aspects, aspect-level sentiments, word-level evidence, and novelty flag."""
    norm_text = preprocess_text(text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(norm_text) if c.strip()]
    if not clauses:
        clauses = [norm_text]

    aspect_results: Dict[str, Dict] = {}

    for clause in clauses:
        clause_tokens = re.findall(r"[a-z0-9_']+|[\u0900-\u097F]+", clause.lower())
        clause_str = " " + " ".join(clause_tokens) + " "

        matched_aspects: List[Tuple[str, List[str]]] = []
        for aspect in ASPECTS:
            matched_kws = []
            for kw in ASPECT_KEYWORDS[aspect]:
                if " " in kw:
                    if f" {kw} " in clause_str:
                        matched_kws.append(kw)
                else:
                    if kw in clause_tokens:
                        matched_kws.append(kw)
            if matched_kws:
                matched_aspects.append((aspect, matched_kws))

        if not matched_aspects:
            continue

        sentiment, cues = _score_clause(clause_tokens)
        # Fallback to star rating only if clause has zero sentiment cues
        if sentiment == "Neutral" and not cues and rating is not None:
            if rating <= 2:
                sentiment = "Negative"
            elif rating >= 4:
                sentiment = "Positive"

        for aspect, kws in matched_aspects:
            evidence = list(dict.fromkeys(kws + cues))
            if aspect not in aspect_results:
                aspect_results[aspect] = {
                    "sentiment": sentiment,
                    "evidence": evidence,
                    "clause": clause,
                }
            else:
                # Combine evidence; Negative takes precedence in mixed mentions of same aspect
                prev = aspect_results[aspect]
                prev["evidence"] = list(dict.fromkeys(prev["evidence"] + evidence))
                if sentiment == "Negative" or (prev["sentiment"] == "Neutral" and sentiment == "Positive"):
                    prev["sentiment"] = sentiment

    # Overall sentiment fallback for novelty detection
    all_tokens = re.findall(r"[a-z0-9_']+|[\u0900-\u097F]+", norm_text.lower())
    overall_sent, overall_cues = _score_clause(all_tokens)
    is_novel = len(aspect_results) == 0 and len(all_tokens) >= 6

    return {
        "normalized_text": norm_text,
        "aspects": aspect_results,
        "overall_sentiment": overall_sent,
        "overall_cues": overall_cues,
        "is_novel_candidate": is_novel,
    }
