"""
data_removal_check.py - How does removing data affect the results? (feedback on Report 3)

Re-runs Model B and Model C on wider samples, rebuilt with the same Step 1 cleaning rules:
  S0  Main sample (registered, price trimmed)                     -> from model_data.csv
  S1  Keep the 42 listings removed by the 1%/99% price trim
  S2  Also keep active short-term listings that are NOT registered (missing/pending/exempt/other licence)
Input : listings.csv(.gz), reviews.csv(.gz) (raw Inside Airbnb), outputs/model_data.csv
Output: outputs/data_removal_check.csv
Run:   python data_removal_check.py            (raw files in the "final report" folder)
       python data_removal_check.py <folder>   (raw files somewhere else)
"""
import json, re, sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

from config import MODEL_DATA, OUT_DIR, HERE
# Raw Inside Airbnb files: pass a folder, or they are looked for two levels up (the "final report" folder)
RAW = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent.parent)
def raw(name):
    from pathlib import Path
    p = Path(RAW) / name
    return p if p.exists() else Path(RAW) / (name + ".gz")   # listings.csv or listings.csv.gz
SNAP = pd.Timestamp("2026-06-14"); START = SNAP - pd.DateOffset(years=1)

def license_type(x):
    s = str(x).strip().lower() if pd.notna(x) else ""
    if s == "": return "Missing"
    if "exempt" in s or "not needed" in s: return "Exempt"
    if "pending" in s: return "Pending"
    if "str" in s or re.fullmatch(r"[\d\.\-]+", s): return "Registered"
    return "Other"

def parse_baths(x):
    x = str(x).lower()
    if "half" in x: return 0.5
    m = re.search(r"[\d\.]+", x); return float(m.group()) if m else np.nan

L = pd.read_csv(raw("listings.csv"), low_memory=False)
L["license_type"] = L["license"].apply(license_type)
L["price_num"] = pd.to_numeric(L["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
base = L[(L.minimum_nights < 30) & (L.number_of_reviews_ltm >= 1) & L.price_num.notna()].copy()
reg = base[base.license_type == "Registered"]
lo, hi = reg.price_num.quantile([0.01, 0.99])            # same bounds as the main sample

main = pd.read_csv(MODEL_DATA)
s1_ids = set(reg.id) - set(main.id)                         # price-trimmed (and no-English) listings
s2_ids = set(base[(base.license_type != "Registered") & base.price_num.between(lo, hi)].id)
new_ids = s1_ids | s2_ids

# Clean + score reviews for the extra listings with the same rules as Step 1-2
R = pd.read_csv(raw("reviews.csv"), usecols=["listing_id", "id", "date", "comments"])
R = R[R.listing_id.isin(new_ids)].copy(); R["date"] = pd.to_datetime(R["date"])
R = R[(R.date > START) & (R.date <= SNAP)].copy()
R["text"] = (R["comments"].astype(str).str.replace(r"<br\s*/?>", " ", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())
auto = R.text.str.contains("host canceled|host cancelled|automated posting", case=False)
R = R[(R.text.str.len() > 0) & (R.text.str.lower() != "nan") & ~auto].drop_duplicates(["listing_id", "text"])
def lang(t):
    try: return detect(t)
    except Exception: return "unknown"
R = R[R.text.apply(lang) == "en"]
sia = SentimentIntensityAnalyzer()
R["c"] = R.text.map(lambda t: sia.polarity_scores(t)["compound"])
sent = R.groupby("listing_id").c.mean().rename("sentiment")

X = L[L.id.isin(new_ids)].copy()
X["professional"] = (X.calculated_host_listings_count >= 2).astype(int)
X["superhost"] = (X.host_is_superhost == "t").astype(int)
X["bathrooms_num"] = X.bathrooms_text.apply(parse_baths)
X["n_amenities"] = X.amenities.apply(lambda a: len(json.loads(a)) if pd.notna(a) else 0)
X["log_price"] = np.log(X.price_num)
X["room_type"] = X.room_type.replace({"Private room": "Private/shared room", "Shared room": "Private/shared room"})
X = X.merge(sent, left_on="id", right_index=True)
X["sentiment_x10"] = X.sentiment * 10
cols = ["id", "estimated_occupancy_l365d", "review_scores_rating", "log_price", "room_type", "accommodates",
        "bathrooms_num", "n_amenities", "minimum_nights", "neighbourhood_cleansed", "superhost",
        "professional", "sentiment_x10", "license_type"]
main["license_type"] = "Registered"
S0 = main[cols]
S1 = pd.concat([S0, X[X.id.isin(s1_ids)][cols]])
S2 = pd.concat([S1, X[X.id.isin(s2_ids)][cols]])
S2b = pd.concat([S1, X[X.id.isin(s2_ids) & (X.license_type != "Exempt")][cols]])

FORM = ("estimated_occupancy_l365d ~ review_scores_rating + log_price + C(room_type) + accommodates + bathrooms_num"
     " + n_amenities + minimum_nights + C(neighbourhood_cleansed) + superhost + professional")
rows = []
for name, d in [("S0 Main sample (registered, price trimmed)", S0),
                ("S1 + listings removed by the price trim", S1),
                ("S2a + unregistered, excluding exempt (hotel-style)", S2b),
                ("S2 + all unregistered, including exempt", S2)]:
    d = d.dropna()
    a = smf.ols(FORM, d).fit(); b = smf.ols(FORM + " + sentiment_x10", d).fit(cov_type="HC3")
    c = smf.ols(FORM + " + sentiment_x10 + sentiment_x10:professional", d).fit(cov_type="HC3")
    rows.append({"Sample": name, "N": len(d), "R2 Model A": round(a.rsquared, 3), "R2 Model B": round(b.rsquared, 3),
                 "R2 gain": round(b.rsquared - a.rsquared, 4),
                 "Sentiment coef (per +0.1)": round(b.params["sentiment_x10"], 2), "Sentiment p": round(b.pvalues["sentiment_x10"], 3),
                 "Interaction coef": round(c.params["sentiment_x10:professional"], 2),
                 "Interaction p": round(c.pvalues["sentiment_x10:professional"], 3)})
out = pd.DataFrame(rows); out.to_csv(OUT_DIR / "data_removal_check.csv", index=False)
print(out.to_string(index=False))
print(S2[S2.license_type=="Exempt"].professional.mean(), S2[S2.license_type=="Exempt"].room_type.value_counts().to_dict())
print("added:", len(X[X.id.isin(s1_ids)]), "price-trim;", len(X[X.id.isin(s2_ids)]), "unregistered;",
      X[X.id.isin(s2_ids)].license_type.value_counts().to_dict())
