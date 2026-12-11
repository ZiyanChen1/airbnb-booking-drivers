"""
step2_sentiment.py - Score every English review with VADER and build the modeling dataset.

Input : listings_clean.csv, reviews_clean.csv   (from Step 1)
Output: outputs/model_data.csv                   (one row per listing, with sentiment columns)
        outputs/step2_sentiment_summary.csv
        outputs/fig_sentiment_hist.png

How VADER works (short version):
  VADER has a dictionary of ~7,500 words with a positive/negative strength
  (e.g. "great" = +3.1, "dirty" = -1.9). It also handles "very", "not", "!!!" and CAPS.
  It adds the word scores and squeezes the total into one "compound" score from -1 to +1.
  >= 0.05 = positive, <= -0.05 = negative, in between = neutral.

Run:  python step2_sentiment.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import LISTINGS_CLEAN, REVIEWS_CLEAN, MODEL_DATA, OUT_DIR


def score_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Add a VADER compound score (column 'compound') to each review."""
    sia = SentimentIntensityAnalyzer()
    reviews = reviews.copy()
    reviews["compound"] = reviews["text"].astype(str).map(lambda t: sia.polarity_scores(t)["compound"])
    reviews["is_negative"] = (reviews["compound"] <= -0.05).astype(int)
    reviews["is_neutral"] = reviews["compound"].between(-0.05, 0.05, inclusive="neither").astype(int)
    # VADER scores grow with text length ("Great!" = 0.66, a long happy paragraph = 0.98),
    # so we keep review length to use as a control in a robustness check.
    reviews["n_words"] = reviews["text"].astype(str).str.split().str.len()
    return reviews


def listing_sentiment(reviews: pd.DataFrame) -> pd.DataFrame:
    """Average the review scores up to one row per listing."""
    return (reviews.groupby("listing_id")
            .agg(sentiment=("compound", "mean"),
                 sentiment_median=("compound", "median"),
                 neg_share=("is_negative", "mean"),          # share of reviews that are negative
                 avg_words=("n_words", "mean"),              # average review length
                 n_reviews_scored=("compound", "size"))      # descriptive only - NOT a predictor (leakage)
            .reset_index()
            .rename(columns={"listing_id": "id"}))


def main():
    listings = pd.read_csv(LISTINGS_CLEAN)
    reviews = pd.read_csv(REVIEWS_CLEAN)
    print(f"Listings: {len(listings):,} | English reviews: {len(reviews):,}")

    reviews = score_reviews(reviews)
    sent = listing_sentiment(reviews)

    # Merge. Listings with no English review in the window have no sentiment -> dropped.
    df = listings.merge(sent, on="id", how="inner")
    print(f"Listings with 1+ English review (modeling sample): {len(df):,} "
          f"(dropped {len(listings) - len(df)})")

    # Only 2 shared rooms -> too few for their own category; group with private rooms.
    df["room_type"] = df["room_type"].replace({"Private room": "Private/shared room",
                                               "Shared room": "Private/shared room"})

    # Helpful versions for interpretation
    df["sentiment_x10"] = df["sentiment"] * 10          # coefficient = effect of +0.1 sentiment
    df["log_words"] = np.log(df["avg_words"])
    df["host_group"] = np.where(df["professional"] == 1, "Professional (2+)", "Individual (1)")

    df.to_csv(MODEL_DATA, index=False)

    # ---- Summary table ----
    rev_lvl = reviews["compound"].describe(percentiles=[.1, .25, .5, .75, .9])
    lst_lvl = df["sentiment"].describe(percentiles=[.1, .25, .5, .75, .9])
    summary = pd.DataFrame({"Review level": rev_lvl, "Listing level": lst_lvl}).round(3)
    shares = pd.DataFrame({
        "Review level": [reviews["compound"].ge(0.05).mean(), reviews["is_neutral"].mean(),
                         reviews["is_negative"].mean()],
        "Listing level": [np.nan, np.nan, df["neg_share"].mean()]},
        index=["share positive", "share neutral", "share negative (listing: mean neg_share)"]).round(3)
    summary = pd.concat([summary, shares])
    summary.to_csv(OUT_DIR / "step2_sentiment_summary.csv")
    print(summary)

    by_host = df.groupby("host_group")[["sentiment", "neg_share", "review_scores_rating", "estimated_occupancy_l365d"]].mean().round(3)
    by_host.to_csv(OUT_DIR / "step2_sentiment_by_host.csv")
    print(by_host)

    # ---- Chart ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["sentiment"], bins=40, color="#BFBEF7", edgecolor="white")
    ax.axvline(df["sentiment"].median(), color="#EB9109", ls="--", lw=2)
    ax.text(df["sentiment"].median() - 0.01, ax.get_ylim()[1] * 0.9,
            f"median = {df['sentiment'].median():.2f}", ha="right", color="#EB9109")
    ax.set_title("Average review sentiment per listing (VADER)", color="#0C0A9E", fontweight="bold")
    ax.set_xlabel("Mean compound score (-1 to +1)"); ax.set_ylabel("Listings")
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_sentiment_hist.png", dpi=150); plt.close(fig)
    print(f"Saved {MODEL_DATA}")


if __name__ == "__main__":
    main()
