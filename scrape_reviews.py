"""
Scrape Google Play reviews for a set of Indian fintech apps.

Install first:
    pip install google-play-scraper pandas

Usage:
    python scrape_reviews.py

Output:
    raw_reviews.csv  -- one row per review, with app name, date, rating, text
"""

import time
from pathlib import Path
import pandas as pd
from google_play_scraper import reviews, Sort, app as app_info

# ---------------------------------------------------------------------------
# 1. Apps to scrape, each with its own review-pull target.
#    Find an app's ID from its Play Store URL, e.g.
#    https://play.google.com/store/apps/details?id=com.phonepe.app
#    -> the id is "com.phonepe.app"
#
#    count_per_rating = how many reviews to pull PER STAR RATING (1-5).
#    Busy apps (PhonePe, Paytm) need a much higher number to reach back
#    months in time; small apps reach the same depth with far fewer.
#    Start with the numbers below, check the printed histogram/date-range
#    output, and raise the count for any app still too recent.
# ---------------------------------------------------------------------------
APPS = {
    "PhonePe":    {"id": "com.phonepe.app",                              "count_per_rating": 3000},
    "Paytm":      {"id": "net.one97.paytm",                              "count_per_rating": 3000},
    "Google Pay": {"id": "com.google.android.apps.nbu.paisa.user",       "count_per_rating": 3000},
    "CRED":       {"id": "com.dreamplug.androidapp",                     "count_per_rating": 3000},
    "MobiKwik":   {"id": "com.mobikwik_new",                             "count_per_rating": 3000},
    "Freecharge": {"id": "com.freecharge.android",                       "count_per_rating": 3000},
    "Navi":       {"id": "com.naviapp",                                  "count_per_rating": 3000}
}

# ---------------------------------------------------------------------------
# Candidate replacements for BHIM (which turned out to have too little
# review history). To try one, just move it into APPS above (with a
# count_per_rating, e.g. 400-800 to start) and remove/comment out BHIM.
# Run print_app_volume on a candidate first (see check_candidates() below)
# to see its histogram before committing to a full scrape.
# ---------------------------------------------------------------------------
CANDIDATES = {
    #"CRED":            "com.dreamplug.androidapp",
    #"MobiKwik":        "com.mobikwik_new",
    #"ICICI iMobile":   "com.csam.icici.bank.imobile",
    #"Freecharge":      "com.freecharge.android",
    #"SBI UPI":         "com.sbi.upi",
    "Navi":            "com.naviapp"
}

# Set this to a list of app names (e.g. ["PhonePe"]) to scrape only those
# apps -- useful when testing one app's counts without re-scraping everything.
# Set to None to scrape all apps in APPS (this is now the full, final run).
RUN_ONLY = None

# Set this to True to just print review-volume info for all CANDIDATES
# (no scraping) -- useful for picking BHIM's replacement. Set back to
# False once you've decided and updated APPS above.
CHECK_CANDIDATES = False

# Country and language settings (India, English -- Hinglish reviews are
# typically tagged as English since they're typed in Roman script).
COUNTRY = "in"
LANG = "en"


def print_app_volume(app_name: str, app_id: str):
    """Print total review count and star-rating breakdown for an app,
    so you can judge how high count_per_rating needs to be before
    running a big scrape."""
    try:
        info = app_info(app_id, lang=LANG, country=COUNTRY)
        histogram = info.get("histogram")  # [1-star, 2-star, 3-star, 4-star, 5-star] counts
        total = info.get("reviews")
        print(f"  {app_name}: ~{total:,} total reviews. "
              f"Star breakdown (1-5): {histogram}")
    except Exception as e:
        print(f"  {app_name}: could not fetch app info ({e})")


def scrape_one_rating(app_id: str, score: int, count: int) -> list:
    """Fetch up to `count` newest reviews for one app, filtered to one
    star rating (1-5). Returns a list of review dicts."""
    all_reviews = []
    continuation_token = None
    remaining = count

    while remaining > 0:
        batch_size = min(200, remaining)  # library caps ~200 per call
        result, continuation_token = reviews(
            app_id,
            lang=LANG,
            country=COUNTRY,
            sort=Sort.NEWEST,
            count=batch_size,
            filter_score_with=score,
            continuation_token=continuation_token,
        )
        if not result:
            break  # no more reviews available at this rating

        all_reviews.extend(result)
        remaining -= len(result)

        if continuation_token is None:
            break  # reached the end

        time.sleep(1)  # be polite to the server

    return all_reviews


def scrape_app(app_name: str, app_id: str, count_per_rating: int) -> pd.DataFrame:
    """Fetch reviews for one app across all 5 star ratings, so the
    resulting dates spread further back in time instead of clustering
    on the last day or two."""
    all_reviews = []
    for score in [1, 2, 3, 4, 5]:
        print(f"    rating {score}*...", end=" ")
        batch = scrape_one_rating(app_id, score, count_per_rating)
        print(f"got {len(batch)}")
        all_reviews.extend(batch)

    df = pd.DataFrame(all_reviews)
    df["app"] = app_name
    return df


def check_candidates():
    """Print review volume for every app in CANDIDATES, so you can pick
    a replacement for BHIM before committing to a full scrape."""
    print("Candidate replacement apps -- review volume:")
    for name, app_id in CANDIDATES.items():
        print_app_volume(name, app_id)


def main():
    if CHECK_CANDIDATES:
        check_candidates()
        return

    apps_to_run = {name: cfg for name, cfg in APPS.items()
                    if RUN_ONLY is None or name in RUN_ONLY}

    print("Checking review volume per app (helps judge how high counts need to be)...")
    for app_name, cfg in apps_to_run.items():
        print_app_volume(app_name, cfg["id"])

    print("\nScraping reviews...")
    frames = []
    for app_name, cfg in apps_to_run.items():
        app_id = cfg["id"]
        count_per_rating = cfg["count_per_rating"]
        print(f"Scraping {app_name} ({app_id}), {count_per_rating} per rating...")
        try:
            df = scrape_app(app_name, app_id, count_per_rating)
            print(f"  -> got {len(df)} reviews")
            frames.append(df)
        except Exception as e:
            print(f"  !! failed for {app_name}: {e}")

    if not frames:
        print("No reviews scraped. Check app IDs and your internet connection.")
        return

    combined = pd.concat(frames, ignore_index=True)

    # Safety check: drop any duplicate reviews (shouldn't normally happen
    # since each star rating is fetched separately, but guards against it).
    if "reviewId" in combined.columns:
        before = len(combined)
        combined = combined.drop_duplicates(subset="reviewId")
        if len(combined) < before:
            print(f"Dropped {before - len(combined)} duplicate reviews")

    # Keep only the columns we care about for the pilot check.
    keep_cols = ["app", "reviewId", "userName", "content", "score",
                 "thumbsUpCount", "at"]
    combined = combined[[c for c in keep_cols if c in combined.columns]]
    combined = combined.rename(columns={
        "content": "review_text",
        "score": "rating",
        "at": "date",
    })

    # Drop the username for privacy before sharing/labeling.
    if "userName" in combined.columns:
        combined = combined.drop(columns=["userName"])

    output_file = (
        str(Path(__file__).resolve().parent / "raw_reviews.csv")
        if RUN_ONLY is None
        else str(Path(__file__).resolve().parent / "ceiling_test_reviews.csv")
    )
    combined.to_csv(output_file, index=False)
    print(f"\nSaved {len(combined)} total reviews to {output_file}")

    # Quick sanity check: date spread per app
    combined["date"] = pd.to_datetime(combined["date"])
    print("\nDate range per app:")
    print(combined.groupby("app")["date"].agg(["min", "max", "count"]))


if __name__ == "__main__":
    main()