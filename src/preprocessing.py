"""Hinglish text preprocessing, normalization, PII scrubbing, and spelling perturbation."""

import re
from typing import Dict, List, Tuple

# Canonical Hinglish spelling normalization map (Romanized Hindi variants -> canonical form)
HINGLISH_NORM_MAP: Dict[str, str] = {
    # Positive / quality
    "acha": "accha",
    "achha": "accha",
    "achaa": "accha",
    "acchha": "accha",
    "badiya": "badhiya",
    "badia": "badhiya",
    "bdhiya": "badhiya",
    "mast": "mast",
    "shandar": "shaandaar",
    "sandar": "shaandaar",
    "thik": "theek",
    "thk": "theek",
    "sahi": "sahi",
    # Negative / complaints
    "bekaar": "bekar",
    "bkar": "bekar",
    "bakwas": "bakwas",
    "bakwaas": "bakwas",
    "bkwas": "bakwas",
    "khrab": "kharab",
    "kharaab": "kharab",
    "ganda": "ganda",
    "gandi": "ganda",
    "ghatiya": "ghatiya",
    "ghatia": "ghatiya",
    "faltu": "faltu",
    "faaltu": "faltu",
    "pareshan": "pareshan",
    "pareshaan": "pareshan",
    "dikkt": "dikkat",
    "dikkat": "dikkat",
    "dhoka": "dhokha",
    "dhokha": "dhokha",
    "chori": "chori",
    "lut": "loot",
    "loot": "loot",
    "luta": "loot",
    # Intensifiers & negations
    "bohot": "bahut",
    "bhot": "bahut",
    "bohut": "bahut",
    "bhut": "bahut",
    "jyada": "zyada",
    "jada": "zyada",
    "ekdum": "ekdum",
    "ekdam": "ekdum",
    "bilkul": "bilkul",
    "nahin": "nahi",
    "nhi": "nahi",
    "naa": "na",
    "mat": "mat",
    # Finance / app verbs & nouns
    "paise": "paisa",
    "pese": "paisa",
    "rupay": "rupaye",
    "rupee": "rupaye",
    "rupees": "rupaye",
    "rs": "rupaye",
    "kat": "cut",
    "kata": "cut",
    "kate": "cut",
    "gya": "gaya",
    "gyi": "gayi",
    "ho": "ho",
    "rha": "raha",
    "rhi": "rahi",
    "kr": "kar",
    "kro": "karo",
    "krna": "karna",
    "chalu": "chalu",
    "chaalu": "chalu",
    "band": "band",
    "bnd": "band",
    "jldi": "jaldi",
    "waqt": "waqt",
    "wakt": "waqt",
    "kyu": "kyun",
    "kyuki": "kyunki",
    "kyoki": "kyunki",
    "kyaa": "kya",
    "apka": "aapka",
    "merko": "mujhe",
    "tere": "tumhare",
    "bhai": "bhai",
    "yaar": "yaar",
    "plz": "please",
    "pls": "please",
    "msg": "message",
    "acct": "account",
    "acc": "account",
    "cust": "customer",
    "coustomer": "customer",
    "customr": "customer",
    "suport": "support",
    "servis": "service",
    "paymnt": "payment",
    "paymet": "payment",
    "transction": "transaction",
    "transcation": "transaction",
    "chashback": "cashback",
    "casback": "cashback",
    "scam": "scam",
    "froud": "fraud",
    "frad": "fraud",
    "frod": "fraud",
}

# Emoji to descriptive sentiment/aspect token mapping
EMOJI_MAP: Dict[str, str] = {
    "😡": " angry_emoji ",
    "🤬": " angry_emoji ",
    "😠": " angry_emoji ",
    "👎": " thumbsdown_emoji ",
    "💔": " heartbreak_emoji ",
    "😭": " crying_emoji ",
    "😢": " sad_emoji ",
    "😞": " sad_emoji ",
    "😔": " sad_emoji ",
    "🤮": " disgust_emoji ",
    "💩": " bad_emoji ",
    "⚠️": " warning_emoji ",
    "🚨": " alert_emoji ",
    "👍": " thumbsup_emoji ",
    "❤️": " heart_emoji ",
    "❤": " heart_emoji ",
    "😍": " love_emoji ",
    "🥰": " love_emoji ",
    "😊": " happy_emoji ",
    "😁": " happy_emoji ",
    "🔥": " fire_emoji ",
    "💯": " hundred_emoji ",
    "⭐": " star_emoji ",
    "🌟": " star_emoji ",
    "🙏": " please_emoji ",
}

# PII patterns to scrub (phone numbers, emails, UPI IDs, URLs)
_PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_UPI_RE = re.compile(r"\b[A-Za-z0-9.\-_]{2,}@[a-zA-Z]{2,}\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0900-\u097F]+|[^\w\s]")


def scrub_pii(text: str) -> str:
    """Remove phone numbers, emails, UPI handles, and URLs from review text."""
    text = _URL_RE.sub(" [URL] ", text)
    text = _EMAIL_RE.sub(" [EMAIL] ", text)
    text = _UPI_RE.sub(" [UPI_ID] ", text)
    text = _PHONE_RE.sub(" [PHONE] ", text)
    return text


def replace_emojis(text: str) -> str:
    """Replace common sentiment-bearing emojis with readable tokens."""
    for em, tok in EMOJI_MAP.items():
        if em in text:
            text = text.replace(em, tok)
    return text


def normalize_hinglish_tokens(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Normalize Hinglish spelling variants and collapse elongated characters.

    Returns (normalized_text, list_of_(original, normalized)_changes).
    """
    changes: List[Tuple[str, str]] = []
    tokens = _TOKEN_RE.findall(text)
    out_tokens: List[str] = []

    for tok in tokens:
        low = tok.lower()
        collapsed = _REPEAT_CHAR_RE.sub(r"\1\1", low)
        norm = HINGLISH_NORM_MAP.get(collapsed, HINGLISH_NORM_MAP.get(low, collapsed))
        if norm != low and tok.isalnum():
            changes.append((tok, norm))
        out_tokens.append(norm)

    normalized = " ".join(out_tokens)
    normalized = re.sub(r"\s+([.,!?;:])", r"\1", normalized)
    normalized = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    return normalized, changes


def preprocess_text(text: str) -> str:
    """Full preprocessing pipeline: PII scrub -> emoji map -> Hinglish normalization."""
    if not isinstance(text, str):
        return ""
    cleaned = scrub_pii(text)
    cleaned = replace_emojis(cleaned)
    normalized, _ = normalize_hinglish_tokens(cleaned)
    return normalized


# Reverse map for adversarial spelling perturbation testing (Month 7)
PERTURBATION_VARIANTS: Dict[str, List[str]] = {
    "accha": ["acha", "achha", "achaa", "acchha"],
    "bahut": ["bohot", "bhot", "bohut", "bhut"],
    "nahi": ["nahin", "nhi", "nahee"],
    "paisa": ["paise", "pese", "paisaa"],
    "bekar": ["bekaar", "bkar", "bekarr"],
    "kharab": ["khrab", "kharaab", "kharabb"],
    "bakwas": ["bakwaas", "bkwas", "bakvaas"],
    "theek": ["thik", "thk", "theekk"],
    "payment": ["paymnt", "paymet", "payemnt"],
    "fraud": ["froud", "frad", "frod"],
    "support": ["suport", "suppport"],
    "customer": ["coustomer", "customr", "custmer"],
    "cashback": ["chashback", "casback", "cashbak"],
    "slow": ["slooow", "sloow", "slw"],
}


def perturb_hinglish_spelling(text: str, seed: int = 42) -> str:
    """Introduce realistic Hinglish spelling variations for robustness testing."""
    import random

    rng = random.Random(seed)
    words = text.split()
    out = []
    for w in words:
        low = w.lower().strip(".,!?")
        if low in PERTURBATION_VARIANTS:
            variant = rng.choice(PERTURBATION_VARIANTS[low])
            out.append(variant)
        else:
            out.append(w)
    return " ".join(out)
