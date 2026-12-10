"""
Clean raw_reviews.csv before labeling.

What this does:
1. Drops near-empty reviews (e.g. "ok", "good", "uninstall") -- no aspect
   or sentiment signal to label.
2. Sets aside reviews written mostly in actual Devanagari script (pure
   Hindi, not Hinglish) -- out of scope for this project, saved separately
   in case you want them for a comparison baseline later.
3. Flags each remaining review as likely Hinglish or not, using a keyword
   list of common Hindi-in-Roman-script words. This is a rough heuristic,
   not a perfect classifier -- use it to prioritize which reviews to look
   at first, not as a hard filter.

Usage:
    python clean_reviews.py raw_reviews.csv

Output:
    cleaned_reviews.csv      -- main pool, ready for aspect drafting/labeling
    devanagari_reviews.csv   -- pure-Hindi-script reviews, set aside
    dropped_empty.csv        -- near-empty reviews that were removed
"""

import sys
import re
import pandas as pd

MIN_LENGTH = 15  # characters; shorter reviews rarely carry aspect info

DEVANAGARI_PATTERN = re.compile(r'[\u0900-\u097F]')
DEVANAGARI_RATIO_THRESHOLD = 0.5  # >50% Devanagari chars = treat as pure Hindi

# Starter list of common Hindi words typed in Roman script. Not exhaustive --
# treat the resulting flag as "likely Hinglish", not a certainty either way.
HINGLISH_WORDS = [
    "hai", "hain", "nahi", "nahin", "accha", "acha", "achha", "bahut", "bohot",
    "bhai", "kya", "kyu", "kyun", "paisa", "paise", "thik", "theek", "karo",
    "karna", "hua", "hoga", "raha", "rha", "wala", "waala", "bakwas", "bekar",
    "kharab", "ganda", "mast", "badiya", "badhiya", "chalu", "gaya", "diya",
    "liya", "mila", "milta", "chahiye", "zyada", "jyada", "pareshan", "dikkat",
    "sahi", "galat", "abhi", "kuch", "sab", "mera", "meri", "aap", "apka",
    "aapka", "kaise", "jaldi", "bilkul", "ekdum", "paise", "rupaye", "rupay",
    "fraud", "scam", "kyunki", "lekin", "fir", "phir", "waqt", "problem",
]
HINGLISH_PATTERN = re.compile(r"\b(" + "|".join(HINGLISH_WORDS) + r")\b", re.IGNORECASE)


def devanagari_ratio(text: str) -> float:
    if len(text) == 0:
        return 0.0
    dev_chars = len(DEVANAGARI_PATTERN.findall(text))
    return dev_chars / len(text)


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "raw_reviews.csv"
    df = pd.read_csv(input_file)
    df["review_text"] = df["review_text"].fillna("").astype(str)
    original_count = len(df)

    # Step 1: drop near-empty reviews
    too_short = df["review_text"].str.strip().str.len() < MIN_LENGTH
    dropped_empty = df[too_short]
    df = df[~too_short].copy()
    print(f"Dropped {len(dropped_empty)} near-empty reviews (under {MIN_LENGTH} chars)")

    # Step 2: set aside pure-Devanagari reviews
    df["devanagari_ratio"] = df["review_text"].map(devanagari_ratio)
    is_devanagari = df["devanagari_ratio"] > DEVANAGARI_RATIO_THRESHOLD
    devanagari_df = df[is_devanagari].drop(columns=["devanagari_ratio"])
    df = df[~is_devanagari].copy()
    print(f"Set aside {len(devanagari_df)} pure-Devanagari (Hindi script) reviews")

    # Step 3: flag likely-Hinglish reviews (keyword heuristic, not a filter)
    df["likely_hinglish"] = df["review_text"].map(lambda t: bool(HINGLISH_PATTERN.search(t)))
    df = df.drop(columns=["devanagari_ratio"])

    print(f"\nRemaining reviews: {len(df)} (started with {original_count})")
    print(f"Flagged as likely Hinglish: {df['likely_hinglish'].sum()} "
          f"({df['likely_hinglish'].mean()*100:.1f}%)")

    # Save outputs
    df.to_csv("cleaned_reviews.csv", index=False)
    devanagari_df.to_csv("devanagari_reviews.csv", index=False)
    dropped_empty.to_csv("dropped_empty.csv", index=False)
    print("\nSaved: cleaned_reviews.csv, devanagari_reviews.csv, dropped_empty.csv")


if __name__ == "__main__":
    main()
