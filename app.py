"""Streamlit + Plotly Interactive Dashboard for Hinglish Fintech ABSA."""

import html
import json
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ASPECT_DESCRIPTIONS,
    ASPECTS,
    BASE_DIR,
    MODELS_DIR,
    PROCESSED_CSV,
    RAW_CLEANED_CSV,
    RESULTS_DIR,
)
from src.custom_analyzer import analyze_uploaded_dataframe
from src.lexicon_absa import analyze_review_lexicon
from src.llm_labeler import analyze_review_gemini
from src.models import AspectSentimentPipeline
from src.preprocessing import normalize_hinglish_tokens, perturb_hinglish_spelling, preprocess_text


def _load_local_env() -> None:
    """Load key=value pairs from .env in project root into os.environ (without external deps)."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


_load_local_env()

st.set_page_config(
    page_title="Hinglish Fintech ABSA & Drift Monitor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS: Light Aesthetic Pastel Background + Light Blue / Pink / Green Boxes
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
    }
    section[data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] * {
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-box {
        background: linear-gradient(135deg, #bfdbfe 0%, #fbcfe8 52%, #bbf7d0 100%);
        color: #0f172a;
        padding: 1.3rem 1.6rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        border: 1px solid #93c5fd;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.12);
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
    }
    .hero-box p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        color: #334155;
    }

    /* Pastel Boxes */
    .pastel-card {
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        color: #0f172a !important;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
    }
    .pastel-card * {
        color: #0f172a;
    }
    .card-blue {
        background-color: #dbeafe;
        border: 1.5px solid #93c5fd;
    }
    .card-pink {
        background-color: #fce7f3;
        border: 1.5px solid #f9a8d4;
    }
    .card-green {
        background-color: #dcfce7;
        border: 1.5px solid #86efac;
    }

    /* KPI Metrics as alternating Light Blue, Light Pink, Light Green */
    div[data-testid="column"]:nth-of-type(4n+1) div[data-testid="stMetric"],
    div[data-testid="stColumn"]:nth-of-type(4n+1) div[data-testid="stMetric"] {
        background-color: #dbeafe;
        border: 1.5px solid #93c5fd;
    }
    div[data-testid="column"]:nth-of-type(4n+2) div[data-testid="stMetric"],
    div[data-testid="stColumn"]:nth-of-type(4n+2) div[data-testid="stMetric"] {
        background-color: #fce7f3;
        border: 1.5px solid #f9a8d4;
    }
    div[data-testid="column"]:nth-of-type(4n+3) div[data-testid="stMetric"],
    div[data-testid="stColumn"]:nth-of-type(4n+3) div[data-testid="stMetric"] {
        background-color: #dcfce7;
        border: 1.5px solid #86efac;
    }
    div[data-testid="column"]:nth-of-type(4n+4) div[data-testid="stMetric"],
    div[data-testid="stColumn"]:nth-of-type(4n+4) div[data-testid="stMetric"] {
        background-color: #dbeafe;
        border: 1.5px solid #93c5fd;
    }
    div[data-testid="stMetric"] {
        background-color: #dbeafe;
        border: 1.5px solid #93c5fd;
        padding: 0.85rem 1rem;
        border-radius: 14px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #0f172a !important;
    }

    /* Styled containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(255, 255, 255, 0.88);
        border: 1.5px solid #bfdbfe !important;
        border-radius: 14px !important;
        padding: 0.45rem !important;
        color: #0f172a !important;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(255, 255, 255, 0.85);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #cbd5e1;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 14px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #dbeafe !important;
        color: #0f172a !important;
    }

    /* Pills */
    .pill {
        display: inline-block;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .pill-pos { background: #16a34a; color: #ffffff !important; }
    .pill-neg { background: #dc2626; color: #ffffff !important; }
    .pill-neu { background: #475569; color: #ffffff !important; }

    /* App logo strip */
    .app-logo-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 10px;
        margin-bottom: 0.9rem;
    }
    .app-logo-card {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 9px 12px;
        border-radius: 12px;
        color: #0f172a;
        font-weight: 600;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    }
    .app-logo-meta {
        font-size: 0.74rem;
        font-weight: 500;
        color: #334155;
    }

    /* Aesthetic Login Form Card */
    div[data-testid="stForm"] {
        background: linear-gradient(145deg, #dbeafe 0%, #fce7f3 55%, #dcfce7 100%);
        border: 2px solid #93c5fd;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
    }
    div[data-testid="stForm"] label,
    div[data-testid="stForm"] p,
    div[data-testid="stForm"] h3,
    div[data-testid="stForm"] span {
        color: #0f172a !important;
    }
    div[data-testid="stForm"] button[kind="secondaryFormSubmit"],
    div[data-testid="stForm"] button[kind="secondary"] {
        background-color: #1e293b !important;
        border: 1.5px solid #475569 !important;
        color: #ffffff !important;
    }
    div[data-testid="stForm"] button[kind="secondaryFormSubmit"] *,
    div[data-testid="stForm"] button[kind="secondary"] * {
        color: #ffffff !important;
    }
    div[data-testid="stForm"] button[kind="secondaryFormSubmit"]:hover,
    div[data-testid="stForm"] button[kind="secondary"]:hover {
        background-color: #334155 !important;
        border-color: #93c5fd !important;
    }
    div[data-testid="stForm"] button[kind="primaryFormSubmit"] *,
    div[data-testid="stForm"] button[kind="primary"] * {
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SENTIMENT_COLORS = {
    "Positive": "#10b981",
    "Neutral": "#64748b",
    "Negative": "#ef4444",
}

ASPECT_ICONS = {
    "Payments & Transactions": "💸",
    "Fraud & Trust": "🛡️",
    "Customer Support": "🎧",
    "App Speed & Performance": "⚡",
    "UI & Usability": "🎨",
    "Login & KYC": "🔐",
    "Rewards & Offers": "🎁",
    "Bugs & Updates": "🐞",
}

# Crisp inline SVG brand emblems for the 6 Indian fintech apps
APP_LOGOS_SVG = {
    "PhonePe": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#5f259f"/>'
        '<text x="50%" y="56%" dominant-baseline="middle" text-anchor="middle" '
        'fill="#ffffff" font-family="sans-serif" font-size="18" font-weight="800">Pe</text></svg>'
    ),
    "Google Pay": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#ffffff" stroke="#cbd5e1"/>'
        '<circle cx="14" cy="20" r="6" fill="#4285F4"/>'
        '<circle cx="20" cy="14" r="4.5" fill="#EA4335"/>'
        '<circle cx="20" cy="26" r="4.5" fill="#34A853"/>'
        '<circle cx="26" cy="20" r="5" fill="#FBBC05"/></svg>'
    ),
    "Paytm": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#002970"/>'
        '<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        'fill="#00baf2" font-family="sans-serif" font-size="11" font-weight="800">Paytm</text></svg>'
    ),
    "CRED": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#111827"/>'
        '<path d="M20 7 L31 12 V21 C31 27 26 32 20 34 C14 32 9 27 9 21 V12 Z" '
        'fill="none" stroke="#f59e0b" stroke-width="2.2"/>'
        '<text x="50%" y="56%" dominant-baseline="middle" text-anchor="middle" '
        'fill="#ffffff" font-family="sans-serif" font-size="9" font-weight="700">CRED</text></svg>'
    ),
    "MobiKwik": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#0073cf"/>'
        '<text x="50%" y="56%" dominant-baseline="middle" text-anchor="middle" '
        'fill="#ffffff" font-family="sans-serif" font-size="16" font-weight="800">MK</text></svg>'
    ),
    "Freecharge": (
        '<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="10" fill="#e25822"/>'
        '<path d="M22 8 L13 22 H20 L18 32 L27 18 H20 Z" fill="#ffffff"/></svg>'
    ),
}


@st.cache_data(show_spinner="Loading fintech reviews dataset...")
def load_dataset() -> pd.DataFrame:
    if PROCESSED_CSV.exists():
        df = pd.read_csv(PROCESSED_CSV)
    elif RAW_CLEANED_CSV.exists():
        df = pd.read_csv(RAW_CLEANED_CSV)
        df["aspects_str"] = ""
        df["sentiments_str"] = ""
        df["overall_sentiment"] = "Neutral"
        df["is_novel_candidate"] = False
        df["n_aspects"] = 0
    else:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["week"] = df["date"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    return df


@st.cache_data(show_spinner="Loading Hindi (Devanagari) reviews...")
def load_hindi_dataset() -> pd.DataFrame:
    hindi_csv = BASE_DIR / "devanagari_reviews.csv"
    if not hindi_csv.exists():
        return pd.DataFrame()
    hdf = pd.read_csv(hindi_csv)
    hdf["date"] = pd.to_datetime(hdf["date"], errors="coerce")
    hdf = hdf.dropna(subset=["date", "review_text"]).copy()
    hdf["month"] = hdf["date"].dt.to_period("M").astype(str)
    hdf["week"] = hdf["date"].dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    hdf["likely_hinglish"] = False

    records = []
    for row in hdf.itertuples(index=False):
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
    return pd.concat([hdf.reset_index(drop=True), ann_df], axis=1)


@st.cache_resource
def load_ml_model() -> AspectSentimentPipeline | None:
    model_path = MODELS_DIR / "tfidf_svm_absa.joblib"
    if model_path.exists():
        return AspectSentimentPipeline.load(model_path)
    return None


@st.cache_data
def load_json_result(filename: str) -> dict | None:
    path = RESULTS_DIR / filename
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return None


@st.cache_data
def explode_aspects_cached(df: pd.DataFrame) -> pd.DataFrame:
    """Expand multi-aspect rows into one row per (review, aspect, sentiment)."""
    rows = []
    for row in df.itertuples(index=False):
        asp_str = getattr(row, "aspects_str", "")
        sent_str = getattr(row, "sentiments_str", "")
        if not isinstance(asp_str, str) or not asp_str:
            continue
        asps = asp_str.split("|")
        sents = sent_str.split("|") if isinstance(sent_str, str) else ["Neutral"] * len(asps)
        for a, s in zip(asps, sents):
            rows.append({
                "app": row.app,
                "date": row.date,
                "month": row.month,
                "week": row.week,
                "rating": row.rating,
                "likely_hinglish": row.likely_hinglish,
                "aspect": a,
                "sentiment": s,
                "review_text": row.review_text,
            })
    return pd.DataFrame(rows)


def sentiment_pill(sentiment: str) -> str:
    cls = "pill-pos" if sentiment == "Positive" else ("pill-neg" if sentiment == "Negative" else "pill-neu")
    return f'<span class="pill {cls}">{sentiment}</span>'


def highlight_evidence_html(text: str, evidence_words: list[str], sentiment: str) -> str:
    """Highlight evidence tokens inside the review text with sentiment-colored badges."""
    escaped = html.escape(text)
    bg = "#bbf7d0" if sentiment == "Positive" else ("#fecdd3" if sentiment == "Negative" else "#bae6fd")
    fg = "#14532d" if sentiment == "Positive" else ("#881337" if sentiment == "Negative" else "#0c4a6e")

    for word in sorted(set(evidence_words), key=len, reverse=True):
        if not word or word.endswith("_emoji"):
            continue
        pattern = re.compile(rf"\b({re.escape(word)})\b", re.IGNORECASE)
        escaped = pattern.sub(
            rf'<mark style="background:{bg};color:{fg};padding:2px 6px;border-radius:5px;font-weight:700;">\1</mark>',
            escaped,
        )
    return (
        f'<div style="padding:12px 15px;border:1px solid #94a3b8;border-radius:10px;'
        f'background:#ffffff;color:#0f172a;line-height:1.7;font-size:0.96rem;">{escaped}</div>'
    )


# ---------------------------------------------------------------------------
# Session State & Aesthetic Home / Corporate Login Gate
# ---------------------------------------------------------------------------
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "user_profile" not in st.session_state:
    st.session_state["user_profile"] = {}
if "data_source_mode" not in st.session_state:
    st.session_state["data_source_mode"] = None
if "custom_df" not in st.session_state:
    st.session_state["custom_df"] = None
if "custom_results" not in st.session_state:
    st.session_state["custom_results"] = None


def render_login_home_page():
    """Render the aesthetic corporate/research onboarding & login home page."""
    _, center_col, _ = st.columns([0.8, 2.6, 0.8])
    with center_col:
        st.markdown(
            """
            <div class="hero-box" style="text-align:center;">
                <h1>💳 Hinglish Fintech ABSA Platform</h1>
                <p>Aspect-Based Sentiment, Fraud Early-Warning &amp; Concept Drift Intelligence for Indian Payment Apps</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Mini app logo showcase
        mini_logos = ['<div style="display:flex;justify-content:center;gap:14px;flex-wrap:wrap;margin-bottom:1.1rem;">']
        for name, svg in APP_LOGOS_SVG.items():
            mini_logos.append(
                f'<div style="display:flex;align-items:center;gap:6px;background:#ffffff;color:#0f172a;'
                f'padding:5px 11px;border-radius:999px;font-size:0.8rem;font-weight:600;border:1px solid #bfdbfe;">'
                f'{svg}<span>{html.escape(name)}</span></div>'
            )
        mini_logos.append("</div>")
        st.markdown("".join(mini_logos), unsafe_allow_html=True)

        with st.form("corporate_login_form"):
            st.markdown("### 🏢 Organization & Access Details")
            st.caption("Enter your corporate or research details to personalize and enter the analytics dashboard.")

            r1_c1, r1_c2 = st.columns(2)
            contact_name = r1_c1.text_input("Full Name *", placeholder="e.g., Ananya Sharma")
            business_name = r1_c2.text_input("Business / Organization Name *", placeholder="e.g., FinTrust Analytics Pvt. Ltd.")

            r2_c1, r2_c2 = st.columns(2)
            account_type = r2_c1.selectbox(
                "Account Type *",
                ["Corporate / Enterprise", "Fintech Product Team", "Academic / Research", "Individual Analyst"],
            )
            purpose = r2_c2.selectbox(
                "Primary Purpose *",
                [
                    "Fraud & Scam Early Detection",
                    "Customer Support & Refund Triage",
                    "App Performance & UX Tracking",
                    "Competitive Benchmarking",
                    "Academic / Research Study",
                ],
            )

            r3_c1, r3_c2 = st.columns(2)
            email = r3_c1.text_input("Work / Contact Email *", placeholder="e.g., ananya@fintrust.in")
            phone = r3_c2.text_input("Phone Number *", placeholder="e.g., +91 98765 43210")

            notes = st.text_input("Team / Project Notes (Optional)", placeholder="e.g., Monitoring UPI & wallet complaints Q4")

            b1, b2 = st.columns([2, 1])
            submitted = b1.form_submit_button("🚀 Sign In & Open Dashboard", type="primary", use_container_width=True)
            demo_btn = b2.form_submit_button("✨ Quick Demo Access", use_container_width=True)

            if submitted:
                clean_digits = re.sub(r"\D", "", phone)
                if not contact_name.strip() or not business_name.strip():
                    st.error("Please enter both your Full Name and Business / Organization Name.")
                elif "@" not in email or "." not in email.split("@")[-1]:
                    st.error("Please enter a valid Email Address.")
                elif len(clean_digits) < 10:
                    st.error("Please enter a valid Phone Number (at least 10 digits).")
                else:
                    st.session_state["user_profile"] = {
                        "contact_name": contact_name.strip(),
                        "business_name": business_name.strip(),
                        "account_type": account_type,
                        "purpose": purpose,
                        "email": email.strip(),
                        "phone": phone.strip(),
                        "notes": notes.strip(),
                    }
                    st.session_state["authenticated"] = True
                    st.rerun()

            if demo_btn:
                st.session_state["user_profile"] = {
                    "contact_name": "Demo User",
                    "business_name": "Fintech Insights Lab",
                    "account_type": "Corporate / Enterprise",
                    "purpose": "Fraud & Scam Early Detection",
                    "email": "demo@fintechinsights.in",
                    "phone": "+91 98765 43210",
                    "notes": "Quick demo session",
                }
                st.session_state["authenticated"] = True
                st.rerun()

        # Feature highlights strip below form
        st.markdown(
            """
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:0.8rem;">
                <div class="pastel-card card-blue" style="text-align:center;padding:0.75rem;">
                    <b>🗣️ Hinglish + English</b><br/><span style="font-size:0.8rem;">42k+ Play Store reviews</span>
                </div>
                <div class="pastel-card card-pink" style="text-align:center;padding:0.75rem;">
                    <b>🛡️ Fraud &amp; Drift Alerts</b><br/><span style="font-size:0.8rem;">Track emerging scams</span>
                </div>
                <div class="pastel-card card-green" style="text-align:center;padding:0.75rem;">
                    <b>🔍 Word Explanations</b><br/><span style="font-size:0.8rem;">Transparent AI highlights</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if not st.session_state["authenticated"]:
    render_login_home_page()
    st.stop()


def render_data_source_page():
    """Ask user whether to upload their own CSV/Excel or explore built-in payment apps."""
    profile = st.session_state.get("user_profile", {})
    name = profile.get("contact_name", "there")
    biz = profile.get("business_name", "")
    biz_txt = f" ({html.escape(biz)})" if biz else ""

    st.markdown(
        f"""
        <div class="hero-box" style="text-align:center;">
            <h1>📂 Choose Your Analysis Data Source</h1>
            <p>Welcome, <b>{html.escape(name)}</b>{biz_txt} — would you like to upload your own review dataset or explore our built-in Indian payment apps?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, col_bi = st.columns(2, gap="large")

    with col_up:
        st.markdown(
            """
            <div class="pastel-card card-pink" style="margin-bottom:0.75rem;">
                <h3 style="margin:0 0 0.35rem 0;">📤 Yes — Upload My Own CSV or Excel File</h3>
                <p style="margin:0;font-size:0.9rem;">Upload your own reviews (.csv or .xlsx) to run full Aspect Extraction, Trends, Live Explainability, Benchmarks, Concept Drift &amp; Novelty Detection.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="File should contain at least a review text column (optional: app, date, rating).",
        )
        if uploaded_file is not None:
            try:
                if uploaded_file.name.lower().endswith(".csv"):
                    raw_df = pd.read_csv(uploaded_file)
                else:
                    raw_df = pd.read_excel(uploaded_file)
                st.success(f"Loaded **{len(raw_df):,}** rows from `{uploaded_file.name}`")

                cols = list(raw_df.columns)
                def _guess(candidates):
                    for c in cols:
                        if c.lower() in candidates:
                            return c
                    return None

                text_guess = _guess({"review_text", "review", "text", "comment", "comments", "feedback", "content"}) or cols[0]
                app_guess = _guess({"app", "app_name", "application", "product", "brand"})
                date_guess = _guess({"date", "created_at", "timestamp", "time", "review_date"})
                rating_guess = _guess({"rating", "score", "stars", "star"})

                with st.container(border=True):
                    st.markdown("**Map Your Columns**")
                    text_col = st.selectbox("Review Text Column *", cols, index=cols.index(text_guess))
                    none_opt = ["(None)"] + cols
                    app_col = st.selectbox("App / Brand Column (optional)", none_opt, index=none_opt.index(app_guess) if app_guess in cols else 0)
                    date_col = st.selectbox("Date Column (optional)", none_opt, index=none_opt.index(date_guess) if date_guess in cols else 0)
                    rating_col = st.selectbox("Rating Column (optional)", none_opt, index=none_opt.index(rating_guess) if rating_guess in cols else 0)
                    default_app = st.text_input("Default App Name (if no App column)", value=uploaded_file.name.rsplit(".", 1)[0])

                    if st.button("🚀 Analyze Uploaded Reviews & Open Dashboard", type="primary", use_container_width=True):
                        with st.spinner("Running Hinglish normalization, ABSA, drift & novelty analysis..."):
                            proc_df, res_dict = analyze_uploaded_dataframe(
                                raw_df,
                                text_col=text_col,
                                app_col=None if app_col == "(None)" else app_col,
                                date_col=None if date_col == "(None)" else date_col,
                                rating_col=None if rating_col == "(None)" else rating_col,
                                default_app_name=default_app or "Uploaded App",
                            )
                        st.session_state["custom_df"] = proc_df
                        st.session_state["custom_results"] = res_dict
                        st.session_state["data_source_mode"] = "custom"
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read uploaded file: {exc}")

    with col_bi:
        st.markdown(
            """
            <div class="pastel-card card-green" style="margin-bottom:0.75rem;">
                <h3 style="margin:0 0 0.35rem 0;">💳 No — Explore All Payment Apps (Research / Comparison)</h3>
                <p style="margin:0;font-size:0.9rem;">Compare 42,647+ Hinglish &amp; English Play Store reviews across 6 major Indian fintech apps to see which app performs best and where complaints occur.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Show 6 payment app logos
        cards = ['<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:1rem;">']
        pastel_classes = ["card-blue", "card-pink", "card-green"]
        for i, (aname, svg) in enumerate(APP_LOGOS_SVG.items()):
            cards.append(
                f'<div class="app-logo-card {pastel_classes[i % 3]}">{svg}<span>{html.escape(aname)}</span></div>'
            )
        cards.append("</div>")
        st.markdown("".join(cards), unsafe_allow_html=True)

        if st.button("📊 Explore All Payment Apps", type="primary", use_container_width=True):
            st.session_state["data_source_mode"] = "builtin"
            st.rerun()


if st.session_state["data_source_mode"] is None:
    render_data_source_page()
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
profile = st.session_state.get("user_profile", {})
st.sidebar.markdown("## 💳 Hinglish Fintech ABSA")
if profile:
    st.sidebar.markdown(
        f"""
        <div class="pastel-card card-blue" style="padding:0.7rem 0.85rem;margin-bottom:0.6rem;">
            <div style="font-weight:700;font-size:0.92rem;">🏢 {html.escape(profile.get('business_name', ''))}</div>
            <div style="font-size:0.78rem;color:#334155;">
                {html.escape(profile.get('contact_name', ''))} • {html.escape(profile.get('account_type', ''))}<br/>
                🎯 {html.escape(profile.get('purpose', ''))}<br/>
                📧 {html.escape(profile.get('email', ''))}<br/>
                📞 {html.escape(profile.get('phone', ''))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_sb1, col_sb2 = st.sidebar.columns(2)
    if col_sb1.button("🔄 Data Source", use_container_width=True):
        st.session_state["data_source_mode"] = None
        st.rerun()
    if col_sb2.button("🚪 Sign Out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state["data_source_mode"] = None
        st.rerun()
st.sidebar.caption("Aspect-Based Sentiment, Concept Drift & Novelty Monitor")

if st.session_state["data_source_mode"] == "custom" and st.session_state["custom_df"] is not None:
    df = st.session_state["custom_df"]
    custom_res = st.session_state.get("custom_results") or {}
    ml_model = custom_res.get("trained_model") or load_ml_model()
    st.sidebar.success("📁 Mode: Uploaded Dataset")
else:
    df = load_dataset()
    ml_model = load_ml_model()
    custom_res = {}
    st.sidebar.info("💳 Mode: Built-in Payment Apps")

if df.empty:
    st.error("No dataset found (`data/processed_reviews.csv` or `cleaned_reviews.csv`). Run `python scripts/run_pipeline.py` first.")
    st.stop()

available_apps = sorted(df["app"].dropna().unique().tolist())

st.sidebar.subheader("Filters")
selected_apps = st.sidebar.multiselect("Fintech Apps", available_apps, default=available_apps)
if not selected_apps:
    st.warning("Please select at least one app in the sidebar.")
    st.stop()

lang_filter = st.sidebar.radio("Language Subset", ["All Reviews", "Hinglish Only", "English Only", "Hindi Only"], index=0)

min_date = df["date"].min().date()
max_date = df["date"].max().date()
date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

st.sidebar.divider()
st.sidebar.subheader("Google Gemini LLM")
_default_gemini_key = os.environ.get("GEMINI_API_KEY", "")
if not _default_gemini_key:
    try:
        _default_gemini_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        _default_gemini_key = ""

gemini_key_input = st.sidebar.text_input(
    "GEMINI_API_KEY (optional)",
    value=_default_gemini_key,
    type="password",
    help="Used in the Live Analyzer tab for LLM comparison. Falls back to offline ABSA if empty.",
)
if gemini_key_input:
    st.sidebar.success("Gemini API key active")
else:
    st.sidebar.info("Offline mode (Hinglish Lexicon fallback)")

# Apply filters
filtered_df = df[df["app"].isin(selected_apps)].copy()
if lang_filter == "Hinglish Only":
    filtered_df = filtered_df[filtered_df["likely_hinglish"] == True]
elif lang_filter == "English Only":
    filtered_df = filtered_df[filtered_df["likely_hinglish"] == False]
elif lang_filter == "Hindi Only":
    deva_mask = filtered_df["review_text"].astype(str).str.contains("[\u0900-\u097F]", regex=True, na=False)
    filtered_df = filtered_df[deva_mask]
    if st.session_state["data_source_mode"] != "custom":
        hindi_df = load_hindi_dataset()
        if not hindi_df.empty:
            hindi_df = hindi_df[hindi_df["app"].isin(selected_apps)]
            filtered_df = pd.concat([filtered_df, hindi_df], ignore_index=True)
            if "reviewId" in filtered_df.columns:
                filtered_df = filtered_df.drop_duplicates(subset="reviewId")

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    filtered_df = filtered_df[(filtered_df["date"] >= start_dt) & (filtered_df["date"] < end_dt)]

exploded_df = explode_aspects_cached(filtered_df)

# ---------------------------------------------------------------------------
# Hero Header + Fintech App Logo Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>💳 Understanding What Indian Users Say About Fintech Apps</h1>
        <p>Aspect-Based Sentiment Analysis, Chronological Concept Drift &amp; Novelty Detection on Hinglish Play Store Reviews</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Render Fintech App Logo Strip with alternating Light Blue, Light Pink, Light Green cards
pastel_classes = ["card-blue", "card-pink", "card-green"]
logo_cards_html = ['<div class="app-logo-grid">']
for idx, app_name in enumerate(selected_apps):
    sub_cnt = int((filtered_df["app"] == app_name).sum())
    hing_pct = (
        filtered_df.loc[filtered_df["app"] == app_name, "likely_hinglish"].mean() * 100
        if sub_cnt > 0
        else 0.0
    )
    svg = APP_LOGOS_SVG.get(
        app_name,
        '<svg width="34" height="34" viewBox="0 0 40 40"><rect width="40" height="40" rx="10" fill="#1e293b"/></svg>',
    )
    cls = pastel_classes[idx % 3]
    logo_cards_html.append(
        f'<div class="app-logo-card {cls}">'
        f'{svg}'
        f'<div><div>{html.escape(app_name)}</div>'
        f'<div class="app-logo-meta">{sub_cnt:,} reviews • {hing_pct:.0f}% Hinglish</div></div>'
        f'</div>'
    )
logo_cards_html.append("</div>")
st.markdown("".join(logo_cards_html), unsafe_allow_html=True)

st.caption(
    f"Showing **{len(filtered_df):,}** reviews across **{len(selected_apps)}** apps ({lang_filter}) • "
    "⚠️ *Disclaimer: Labels (including Fraud & Trust) reflect user-reported opinions in public reviews, not verified facts.*"
)

# Global KPI row visible across ALL tabs/pages
hinglish_pct = (filtered_df["likely_hinglish"].mean() * 100) if len(filtered_df) else 0.0
novel_cnt = int(filtered_df["is_novel_candidate"].sum()) if "is_novel_candidate" in filtered_df else 0
st.markdown(
    f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0.4rem 0 0.9rem 0;">
        <div class="pastel-card card-blue" style="margin-bottom:0;">
            <div style="font-size:0.85rem;font-weight:600;color:#334155;">Filtered Reviews</div>
            <div style="font-size:2rem;font-weight:700;line-height:1.2;">{len(filtered_df):,}</div>
        </div>
        <div class="pastel-card card-pink" style="margin-bottom:0;">
            <div style="font-size:0.85rem;font-weight:600;color:#334155;">Likely Hinglish Share</div>
            <div style="font-size:2rem;font-weight:700;line-height:1.2;">{hinglish_pct:.1f}%</div>
        </div>
        <div class="pastel-card card-green" style="margin-bottom:0;">
            <div style="font-size:0.85rem;font-weight:600;color:#334155;">Aspect Mentions</div>
            <div style="font-size:2rem;font-weight:700;line-height:1.2;">{len(exploded_df):,}</div>
        </div>
        <div class="pastel-card card-blue" style="margin-bottom:0;">
            <div style="font-size:0.85rem;font-weight:600;color:#334155;">Novel / Unfamiliar</div>
            <div style="font-size:2rem;font-weight:700;line-height:1.2;">{novel_cnt:,}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

tabs = st.tabs([
    "📊 Overview & Apps",
    "📈 Trends Over Time",
    "🔍 Live Analyzer",
    "🏆 Model Benchmarks",
    "⏳ Concept Drift",
    "🆕 Novelty & Spelling",
])

# ---------------------------------------------------------------------------
# TAB 1: Overview & Apps
# ---------------------------------------------------------------------------
with tabs[0]:
    if exploded_df.empty:
        st.warning("No aspect-annotated reviews in the current filter. Run `python scripts/run_pipeline.py` to generate annotations.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                asp_sent = exploded_df.groupby(["aspect", "sentiment"]).size().reset_index(name="count")
                fig_asp = px.bar(
                    asp_sent,
                    x="count",
                    y="aspect",
                    color="sentiment",
                    orientation="h",
                    color_discrete_map=SENTIMENT_COLORS,
                    title="Aspect Volume & Sentiment Breakdown",
                    barmode="stack",
                    template="plotly_white",
                )
                fig_asp.update_layout(
                    yaxis={"categoryorder": "total ascending", "title": ""},
                    xaxis_title="Number of Mentions",
                    legend_title="",
                    height=420,
                    margin=dict(l=10, r=10, t=45, b=10),
                )
                st.plotly_chart(fig_asp, use_container_width=True)

        with col_b:
            with st.container(border=True):
                app_asp = exploded_df.groupby(["app", "aspect"]).size().reset_index(name="mentions")
                app_totals = exploded_df.groupby("app").size().rename("total").reset_index()
                app_asp = app_asp.merge(app_totals, on="app")
                app_asp["share_pct"] = (app_asp["mentions"] / app_asp["total"] * 100).round(1)
                pivot = app_asp.pivot(index="aspect", columns="app", values="share_pct").fillna(0)
                fig_heat = px.imshow(
                    pivot,
                    text_auto=".1f",
                    aspect="auto",
                    color_continuous_scale="Teal",
                    title="Aspect Share (%) Across Fintech Apps",
                    template="plotly_white",
                )
                fig_heat.update_layout(
                    xaxis_title="",
                    yaxis_title="",
                    height=420,
                    margin=dict(l=10, r=10, t=45, b=10),
                )
                st.plotly_chart(fig_heat, use_container_width=True)

        # App Health Scorecard
        with st.container(border=True):
            st.markdown("#### App Health & Complaint Scorecard")
            app_stats = []
            for app_name in selected_apps:
                sub_app = exploded_df[exploded_df["app"] == app_name]
                if sub_app.empty:
                    continue
                neg_pct = (sub_app["sentiment"] == "Negative").mean() * 100
                pos_pct = (sub_app["sentiment"] == "Positive").mean() * 100
                fraud_pct = (sub_app["aspect"] == "Fraud & Trust").mean() * 100
                top_complaint = (
                    sub_app[sub_app["sentiment"] == "Negative"]["aspect"].value_counts().idxmax()
                    if (sub_app["sentiment"] == "Negative").any()
                    else "None"
                )
                app_stats.append({
                    "App": app_name,
                    "Aspect Mentions": len(sub_app),
                    "Positive %": round(pos_pct, 1),
                    "Negative %": round(neg_pct, 1),
                    "Fraud & Trust Share %": round(fraud_pct, 1),
                    "Top Negative Aspect": f"{ASPECT_ICONS.get(top_complaint, '')} {top_complaint}",
                })
            if app_stats:
                st.dataframe(pd.DataFrame(app_stats), use_container_width=True, hide_index=True)

        with st.expander("🔎 Browse Real Reviews by Aspect & Sentiment"):
            ex_c1, ex_c2, ex_c3, ex_c4 = st.columns([2, 2, 2, 1])
            ex_asp = ex_c1.selectbox("Aspect", ["All"] + ASPECTS + ["General / Uncategorized"], key="ex_asp")
            ex_sent = ex_c2.selectbox("Sentiment", ["All", "Negative", "Neutral", "Positive"], key="ex_sent")
            show_all_ex = ex_c4.checkbox("Show all", value=False, key="ex_show_all")

            # Combine aspect-matched rows with uncategorized reviews so every filtered review is browsable
            base_cols = ["app", "date", "aspect", "sentiment", "rating", "review_text"]
            ex_base = exploded_df[base_cols].copy() if not exploded_df.empty else pd.DataFrame(columns=base_cols)
            uncat_df = filtered_df[filtered_df["n_aspects"] == 0].copy()
            if not uncat_df.empty:
                uncat_rows = uncat_df[["app", "date", "rating", "review_text"]].copy()
                uncat_rows["aspect"] = "General / Uncategorized"
                uncat_rows["sentiment"] = uncat_df["overall_sentiment"].fillna("Neutral")
                ex_sub = pd.concat([ex_base, uncat_rows[base_cols]], ignore_index=True)
            else:
                ex_sub = ex_base

            if ex_asp != "All":
                ex_sub = ex_sub[ex_sub["aspect"] == ex_asp]
            if ex_sent != "All":
                ex_sub = ex_sub[ex_sub["sentiment"] == ex_sent]

            max_slider = max(50, len(ex_sub))
            ex_n = ex_c3.slider("Max rows", 5, max_slider, min(50, max_slider), key="ex_n", disabled=show_all_ex)
            display_ex = ex_sub if show_all_ex else ex_sub.head(ex_n)
            st.caption(f"Showing {len(display_ex):,} of {len(ex_sub):,} rows")
            st.dataframe(
                display_ex,
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("📘 Aspect Taxonomy Reference (8 Categories)"):
            tax_df = pd.DataFrame(
                [{"Aspect": f"{ASPECT_ICONS.get(k, '')} {k}", "Description": v} for k, v in ASPECT_DESCRIPTIONS.items()]
            )
            st.dataframe(tax_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: Trends Over Time
# ---------------------------------------------------------------------------
with tabs[1]:
    if exploded_df.empty:
        st.warning("No aspect data available for trends.")
    else:
        with st.container(border=True):
            t_col1, t_col2, t_col3 = st.columns([2, 1, 1])
            with t_col1:
                trend_aspect = st.selectbox(
                    "Select Aspect to Track",
                    ASPECTS,
                    index=1,
                    format_func=lambda a: f"{ASPECT_ICONS.get(a, '')} {a}",
                )
            with t_col2:
                granularity = st.radio("Time Granularity", ["Monthly", "Weekly"], horizontal=True)
            with t_col3:
                min_period_n = st.slider("Min Mentions / Period", 1, 50, 5)

        time_col = "month" if granularity == "Monthly" else "week"
        sub = exploded_df[exploded_df["aspect"] == trend_aspect].copy()
        sub["sent_score"] = sub["sentiment"].map({"Positive": 1, "Neutral": 0, "Negative": -1})

        grouped = (
            sub.groupby([time_col, "app"])
            .agg(mentions=("aspect", "count"), net_sentiment=("sent_score", "mean"))
            .reset_index()
        )
        grouped = grouped[grouped["mentions"] >= min_period_n].sort_values(time_col)

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            with st.container(border=True):
                fig_vol = px.line(
                    grouped,
                    x=time_col,
                    y="mentions",
                    color="app",
                    markers=True,
                    title=f"{granularity} Mention Volume: {trend_aspect}",
                    template="plotly_white",
                )
                fig_vol.update_layout(hovermode="x unified", xaxis_title="", yaxis_title="Mentions", legend_title="")
                st.plotly_chart(fig_vol, use_container_width=True)

        with col_t2:
            with st.container(border=True):
                fig_net = px.line(
                    grouped,
                    x=time_col,
                    y="net_sentiment",
                    color="app",
                    markers=True,
                    title=f"Net Sentiment Score (-1 to +1): {trend_aspect}",
                    template="plotly_white",
                )
                fig_net.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
                fig_net.update_layout(
                    hovermode="x unified",
                    xaxis_title="",
                    yaxis_title="Net Sentiment",
                    yaxis_range=[-1.05, 1.05],
                    legend_title="",
                )
                st.plotly_chart(fig_net, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: Live Analyzer & Explainability
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Live Hinglish Review Analyzer & Word-Level Explainability")

    sample_options = {
        "Workplan Example (Mixed)": "App bahut slow hai, payment fail ho gaya but paisa cut ho gaya. Customer care useless. UI accha hai though.",
        "Fraud & Fake Support (Hinglish)": "Yeh app bilkul bakwas aur fraud hai, fake customer care number se mere account se 5000 rupaye chori ho gaye!",
        "Login & KYC Issue": "OTP nahi aa raha aur KYC verify karne mein bahut dikkat ho rahi hai, account blocked dikha raha hai.",
        "Positive Cashback & Speed": "Payment ekdum fast aur smooth hai, cashback bhi turant mila. Bahut badhiya app hai!",
    }

    with st.container(border=True):
        c_s1, c_s2 = st.columns([2, 1])
        with c_s1:
            chosen_sample = st.selectbox("Quick Sample Preset", ["Custom Input"] + list(sample_options.keys()))
        with c_s2:
            aspect_thresh = st.slider("ML Aspect Threshold", 0.25, 0.75, 0.45, 0.05)

        default_txt = sample_options.get(chosen_sample, sample_options["Workplan Example (Mixed)"])
        review_input = st.text_area("Enter or Edit Review Text", value=default_txt, height=100)

        c_b1, c_b2 = st.columns([2, 1])
        with c_b1:
            engine_choice = st.radio(
                "Analysis Engine",
                ["Trained ML Model (TF-IDF + LR)", "Hinglish Lexicon Engine", "Google Gemini LLM (with fallback)"],
                horizontal=True,
            )
        with c_b2:
            run_btn = st.button("✨ Analyze Review", type="primary", use_container_width=True)

    if run_btn and review_input.strip():
        norm_preview, _ = normalize_hinglish_tokens(preprocess_text(review_input))

        if engine_choice == "Trained ML Model (TF-IDF + LR)":
            if ml_model is None:
                st.warning("Trained ML model not found. Falling back to Hinglish Lexicon Engine.")
                res = analyze_review_lexicon(review_input)
            else:
                res = ml_model.predict_single(review_input, aspect_threshold=aspect_thresh)
                st.caption(
                    f"⚡ Inference latency: **{res['latency_ms']} ms** | Max aspect probability: **{res['max_aspect_prob']:.2f}**"
                )
        elif engine_choice == "Google Gemini LLM (with fallback)":
            res = analyze_review_gemini(review_input, api_key=gemini_key_input)
            st.caption(f"🤖 Source: **{res.get('source', 'gemini')}**")
        else:
            res = analyze_review_lexicon(review_input)

        with st.expander("🧹 Preprocessing & Hinglish Normalization Details", expanded=False):
            st.code(res.get("normalized_text", norm_preview), language="text")

        if res.get("is_novel_candidate"):
            st.warning("🚨 **Novel / Unfamiliar Complaint Flagged:** This review does not strongly match any of the 8 known aspects.")

        aspects_found = res.get("aspects", {})
        if not aspects_found:
            st.info("No known aspect detected above the current threshold.")
        else:
            for asp, info in aspects_found.items():
                sent = info["sentiment"]
                ev = info.get("evidence", [])
                icon = ASPECT_ICONS.get(asp, "📌")
                card_cls = "card-green" if sent == "Positive" else ("card-pink" if sent == "Negative" else "card-blue")
                conf_badge = f'<span class="pill" style="background:#0f172a;color:#fff;">Conf: {info["probability"]:.0%}</span>' if "probability" in info else ""

                st.markdown(
                    f'<div class="pastel-card {card_cls}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                    f'<span style="font-size:1.1rem;font-weight:700;">{icon} {asp}</span>'
                    f'<span>{conf_badge}{sentiment_pill(sent)}</span>'
                    f'</div>'
                    f'{highlight_evidence_html(review_input, ev, sent)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if info.get("token_weights"):
                    with st.container(border=True):
                        tw_df = pd.DataFrame(info["token_weights"], columns=["Token", "Weight"])
                        tw_df["Direction"] = tw_df["Weight"].apply(lambda w: "Supporting" if w >= 0 else "Opposing")
                        fig_tw = px.bar(
                            tw_df.sort_values("Weight"),
                            x="Weight",
                            y="Token",
                            color="Direction",
                            orientation="h",
                            color_discrete_map={"Supporting": "#0f766e", "Opposing": "#f59e0b"},
                            height=200,
                            template="plotly_white",
                        )
                        fig_tw.update_layout(
                            margin=dict(l=10, r=10, t=10, b=10),
                            xaxis_title="TF-IDF × Linear Coefficient Contribution",
                            yaxis_title="",
                            showlegend=False,
                        )
                        st.plotly_chart(fig_tw, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Model Benchmarks
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Model Benchmarks & Hinglish vs. English Performance")
    baseline = (
        custom_res.get("baseline_metrics")
        if st.session_state["data_source_mode"] == "custom"
        else load_json_result("baseline_metrics.json")
    )

    if baseline is None:
        msg = (
            "Uploaded dataset needs at least 60 aspect-labeled reviews to train & benchmark a live split."
            if st.session_state["data_source_mode"] == "custom"
            else "Benchmark results not generated yet. Run `python scripts/run_pipeline.py`."
        )
        st.warning(msg)
    else:
        overall_asp = baseline.get("overall", {}).get("aspect_macro_f1", 0.0)
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Aspect Macro F1", f"{overall_asp:.4f}")
        if "hinglish_only" in baseline and "english_only" in baseline:
            gap = baseline["hinglish_only"]["sentiment_macro_f1"] - baseline["english_only"]["sentiment_macro_f1"]
            m2.metric("Hinglish vs. English Sentiment Gap", f"{gap:+.4f}", delta_color="inverse")
        else:
            m2.metric("Splits Evaluated", f"{len(baseline)}")
        if "hinglish_spelling_perturbed" in baseline and "hinglish_only" in baseline:
            perturb_asp = baseline["hinglish_spelling_perturbed"]["aspect_macro_f1"]
            clean_asp = baseline["hinglish_only"]["aspect_macro_f1"]
            m3.metric("Spelling Perturbation Impact (Aspect)", f"{perturb_asp - clean_asp:+.4f}", delta_color="inverse")
        else:
            overall_sent = baseline.get("overall", {}).get("sentiment_macro_f1", 0.0)
            m3.metric("Overall Sentiment Macro F1", f"{overall_sent:.4f}")

        st.write("")
        rows = []
        for split_name, metrics in baseline.items():
            rows.append({
                "Evaluation Split": split_name.replace("_", " ").title(),
                "Test Reviews": metrics["n_reviews"],
                "Aspect Macro F1": metrics["aspect_macro_f1"],
                "Aspect Err+": round(metrics["aspect_ci95"][1] - metrics["aspect_macro_f1"], 4),
                "Aspect Err-": round(metrics["aspect_macro_f1"] - metrics["aspect_ci95"][0], 4),
                "Aspect 95% CI": f"[{metrics['aspect_ci95'][0]:.3f}, {metrics['aspect_ci95'][1]:.3f}]",
                "Sentiment Macro F1": metrics["sentiment_macro_f1"],
                "Sentiment Err+": round(metrics["sentiment_ci95"][1] - metrics["sentiment_macro_f1"], 4),
                "Sentiment Err-": round(metrics["sentiment_macro_f1"] - metrics["sentiment_ci95"][0], 4),
                "Sentiment 95% CI": f"[{metrics['sentiment_ci95'][0]:.3f}, {metrics['sentiment_ci95'][1]:.3f}]",
            })
        bench_df = pd.DataFrame(rows)

        with st.container(border=True):
            fig_b = go.Figure()
            fig_b.add_trace(go.Bar(
                name="Aspect Macro F1 (95% CI)",
                x=bench_df["Evaluation Split"],
                y=bench_df["Aspect Macro F1"],
                error_y=dict(type="data", symmetric=False, array=bench_df["Aspect Err+"], arrayminus=bench_df["Aspect Err-"]),
                marker_color="#0284c7",
            ))
            fig_b.add_trace(go.Bar(
                name="Sentiment Macro F1 (95% CI)",
                x=bench_df["Evaluation Split"],
                y=bench_df["Sentiment Macro F1"],
                error_y=dict(type="data", symmetric=False, array=bench_df["Sentiment Err+"], arrayminus=bench_df["Sentiment Err-"]),
                marker_color="#ec4899",
            ))
            fig_b.update_layout(
                barmode="group",
                yaxis_range=[0, 1.05],
                yaxis_title="Macro F1-Score",
                title="TF-IDF + Logistic Regression Baseline with 95% Bootstrap Confidence Intervals",
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(
            bench_df[["Evaluation Split", "Test Reviews", "Aspect Macro F1", "Aspect 95% CI", "Sentiment Macro F1", "Sentiment 95% CI"]],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("### 🤖 Multilingual Transformers & LoRA Student Benchmarks (mBERT, XLM-R, MuRIL, LoRA)")
    trans_bench = load_json_result("transformer_benchmarks.json")
    if trans_bench:
        t_rows = []
        for run_id, m in trans_bench.items():
            t_rows.append({
                "Model": m.get("display_name", run_id),
                "LoRA": "Yes" if m.get("use_lora") else "No",
                "Aspect Macro F1": m.get("aspect_macro_f1", 0.0),
                "Hinglish F1": m.get("hinglish_aspect_f1") if m.get("hinglish_aspect_f1") is not None else 0.0,
                "English F1": m.get("english_aspect_f1") if m.get("english_aspect_f1") is not None else 0.0,
                "Trainable Params %": f"{m.get('trainable_pct', 100.0)}%",
                "Inference (ms/review)": m.get("inference_ms_per_review", 0.0),
                "Train Samples": m.get("n_train", 0),
                "Device": m.get("device", "cpu").upper(),
            })
        t_df = pd.DataFrame(t_rows)
        with st.container(border=True):
            fig_t = px.bar(
                t_df.melt(
                    id_vars=["Model"],
                    value_vars=["Aspect Macro F1", "Hinglish F1", "English F1"],
                    var_name="Metric",
                    value_name="Macro F1",
                ),
                x="Model",
                y="Macro F1",
                color="Metric",
                barmode="group",
                range_y=[0, 1.05],
                title="mBERT vs. XLM-R vs. MuRIL vs. MuRIL + LoRA",
                template="plotly_white",
            )
            st.plotly_chart(fig_t, use_container_width=True)
        st.dataframe(t_df, use_container_width=True, hide_index=True)
    else:
        st.info("No transformer benchmarks saved yet. Run `python -m src.train_transformers_lora --model all --max_samples 400 --epochs 1 --max_length 64`.")

    with st.expander("🚀 Full GPU / Colab Transformer & LoRA Training Command"):
        st.markdown(
            "For full-dataset training of **mBERT**, **XLM-R**, **MuRIL**, and **LoRA** on GPU (Colab/Kaggle):"
        )
        st.code(
            "pip install -r requirements-gpu.txt\n"
            "python -m src.train_transformers_lora --model all --data data/labeled_reviews.csv --epochs 3",
            language="bash",
        )

# ---------------------------------------------------------------------------
# TAB 5: Concept Drift & Mitigation
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Chronological Concept Drift & Mitigation Strategies")
    drift = (
        custom_res.get("drift_results")
        if st.session_state["data_source_mode"] == "custom"
        else load_json_result("drift_results.json")
    )

    if drift is None:
        msg = (
            "Uploaded dataset needs at least 80 aspect-labeled reviews across 4+ distinct dates to run chronological drift."
            if st.session_state["data_source_mode"] == "custom"
            else "Drift results not generated yet. Run `python scripts/run_pipeline.py`."
        )
        st.warning(msg)
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Chronological Periods", f"{len(drift['periods'])} buckets")
        c2.metric(
            "Static Decay (P2 → Latest)",
            f"{drift['static_decay_p2_to_last']:+.4f} F1",
            delta_color="inverse",
        )
        c3.metric(
            "Augmentation Gain vs. Static",
            f"{drift['augmentation_gain_at_last']:+.4f} F1",
        )

        tl_df = pd.DataFrame(drift["timeline"])
        if not tl_df.empty:
            metric_choice = st.radio(
                "Metric to Plot",
                ["Aspect Extraction Macro F1", "Sentiment Classification Macro F1"],
                horizontal=True,
            )
            if metric_choice == "Aspect Extraction Macro F1":
                cols = ["static_aspect_f1", "retrain_aspect_f1", "augmented_aspect_f1"]
                labels = {
                    "static_aspect_f1": "Static (Trained on P1 only)",
                    "retrain_aspect_f1": "Periodic Retraining (Recent Window)",
                    "augmented_aspect_f1": "Recent-Data Augmentation (P1 + Recent)",
                }
            else:
                cols = ["static_sentiment_f1", "retrain_sentiment_f1", "augmented_sentiment_f1"]
                labels = {
                    "static_sentiment_f1": "Static (Trained on P1 only)",
                    "retrain_sentiment_f1": "Periodic Retraining (Recent Window)",
                    "augmented_sentiment_f1": "Recent-Data Augmentation (P1 + Recent)",
                }

            melt_df = tl_df.melt(id_vars=["period"], value_vars=cols, var_name="Strategy", value_name="Macro F1")
            melt_df["Strategy"] = melt_df["Strategy"].map(labels)

            with st.container(border=True):
                fig_drift = px.line(
                    melt_df,
                    x="period",
                    y="Macro F1",
                    color="Strategy",
                    markers=True,
                    title=f"{metric_choice} Over Chronological Periods",
                    template="plotly_white",
                )
                fig_drift.update_layout(hovermode="x unified", xaxis_title="", legend_title="")
                st.plotly_chart(fig_drift, use_container_width=True)

            st.dataframe(tl_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 6: Novelty & Spelling Robustness
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Unfamiliar Complaint (Novelty) Detection & Spelling Robustness")

    novelty = (
        custom_res.get("novelty_results")
        if st.session_state["data_source_mode"] == "custom"
        else load_json_result("novelty_results.json")
    )
    if novelty:
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Held-out Aspect", novelty["heldout_aspect"])
        n2.metric("Novelty Precision", f"{novelty['precision']:.3f}")
        n3.metric("Novelty Recall", f"{novelty['recall']:.3f}")
        n4.metric("Novelty F1", f"{novelty['f1']:.3f}")

    st.write("")
    if "is_novel_candidate" in filtered_df:
        with st.container(border=True):
            st.markdown("#### Sample Reviews Flagged as Unfamiliar / Novel")
            novel_samples = filtered_df[filtered_df["is_novel_candidate"] == True][
                ["app", "date", "rating", "review_text"]
            ].head(25)
            st.dataframe(novel_samples, use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.markdown("#### Interactive Hinglish Spelling Perturbation & Recovery Tester")
        test_txt = st.text_input(
            "Enter a Hinglish review to perturb:",
            value="App bahut accha hai par payment fail ho gaya aur paisa cut gaya, customer support bekar hai.",
        )
        if test_txt:
            perturbed = perturb_hinglish_spelling(test_txt, seed=42)
            renorm = preprocess_text(perturbed)
            col_p1, col_p2, col_p3 = st.columns(3)
            col_p1.markdown(
                f'<div class="pastel-card card-blue"><b>1. Original</b><br/>{html.escape(test_txt)}</div>',
                unsafe_allow_html=True,
            )
            col_p2.markdown(
                f'<div class="pastel-card card-pink"><b>2. Perturbed Spelling</b><br/>{html.escape(perturbed)}</div>',
                unsafe_allow_html=True,
            )
            col_p3.markdown(
                f'<div class="pastel-card card-green"><b>3. After Hinglish Normalizer</b><br/>{html.escape(renorm)}</div>',
                unsafe_allow_html=True,
            )

            if ml_model is not None:
                pred_orig = ml_model.predict_single(test_txt)["aspects"]
                pred_pert = ml_model.predict_single(perturbed)["aspects"]
                st.caption(
                    f"**Model Stability Check:** Original detected `{list(pred_orig.keys())}` | "
                    f"Perturbed (auto-normalized) detected `{list(pred_pert.keys())}`"
                )
