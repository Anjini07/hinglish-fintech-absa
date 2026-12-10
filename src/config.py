"""Central configuration for Hinglish Fintech Aspect-Based Sentiment Analysis."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"

RAW_CLEANED_CSV = BASE_DIR / "cleaned_reviews.csv"
PROCESSED_CSV = DATA_DIR / "processed_reviews.csv"
LABELED_CSV = DATA_DIR / "labeled_reviews.csv"

ASPECTS = [
    "Payments & Transactions",
    "Fraud & Trust",
    "Customer Support",
    "App Speed & Performance",
    "UI & Usability",
    "Login & KYC",
    "Rewards & Offers",
    "Bugs & Updates",
]

SENTIMENTS = ["Negative", "Neutral", "Positive"]

APPS = [
    "PhonePe",
    "Paytm",
    "Google Pay",
    "CRED",
    "MobiKwik",
    "Freecharge",
]

ASPECT_DESCRIPTIONS = {
    "Payments & Transactions": "UPI transfers, money deducted, pending/failed payments, bank server issues, bills & recharges.",
    "Fraud & Trust": "Scams, fake customer care, unauthorized debits, cheating, phishing, hidden charges, trust concerns.",
    "Customer Support": "Helpdesk, ticket resolution, chatbots, refund delays, complaint handling, unresponsive agents.",
    "App Speed & Performance": "Slow loading, lag, freezing, hanging, high battery/RAM usage, fast/smooth performance.",
    "UI & Usability": "App design, interface, layout, ease of use, navigation, clutter, dark mode.",
    "Login & KYC": "OTP delays, MPIN/PIN issues, Aadhaar/PAN verification, account blocked/locked, biometric login.",
    "Rewards & Offers": "Cashback, scratch cards, coins, vouchers, referral bonuses, offers.",
    "Bugs & Updates": "App crashes, force close, update breaking features, glitches, Play Store version issues.",
}
