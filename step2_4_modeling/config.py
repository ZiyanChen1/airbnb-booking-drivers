"""
config.py - shared settings for Steps 2-4.

Every step imports from this file, so you only change paths or variables in ONE place.
The data files (listings_clean.csv, reviews_clean.csv) are found automatically, whether they
sit in this folder or in the folder one level up (286_final_project).
"""
from pathlib import Path

# ---------- Folders ----------
HERE = Path(__file__).resolve().parent            # .../286_final_project/step2_4_modeling
DATA_DIR = HERE if (HERE / "listings_clean.csv").exists() else HERE.parent
OUT_DIR = HERE / "outputs"                         # all tables and charts go here
OUT_DIR.mkdir(exist_ok=True)

LISTINGS_CLEAN = DATA_DIR / "listings_clean.csv"
REVIEWS_CLEAN = DATA_DIR / "reviews_clean.csv"
MODEL_DATA = OUT_DIR / "model_data.csv"          # created by Step 2

# ---------- Variables ----------
Y = "estimated_occupancy_l365d"     # outcome: estimated nights booked, past 12 months (capped at 255)
CAP = 255

# Controls used in every regression (Model A).
# C(...) tells statsmodels the variable is a category (it creates dummy variables).
CONTROLS = [
    "review_scores_rating",          # star rating (the thing we want to go "beyond")
    "log_price",                     # price, log scale
    "C(room_type)",                  # entire home vs private/shared room
    "accommodates",                  # size (guests)
    "bathrooms_num",
    "n_amenities",
    "minimum_nights",
    "C(neighbourhood_cleansed)",     # location fixed effects (36 neighbourhoods)
    "superhost",
    "professional",                  # 1 = host has 2+ listings
]

# NOT used as predictors (and why):
#   number_of_reviews_ltm, number_of_reviews, reviews_per_month -> occupancy is ESTIMATED from review
#       counts, so using them would be "data leakage" (predicting y with a copy of y).
#   review_scores_cleanliness/communication/location/value -> highly correlated with the overall rating.
#   latitude/longitude -> location is already captured by neighbourhood.

SENTIMENT = "sentiment"              # listing-level mean VADER compound score (Step 2)
SEED = 42
