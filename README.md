# Beyond the Stars: Do Guest Reviews Drive Airbnb Bookings for Individual and Professional Hosts?

**Ziyan Chen** · MSBA 286 Capstone Project II · University of the Pacific · December 2026

📄 [Final report (PDF)](docs/MSBA%20286-Report-Ziyan%20Chen.pdf) · 📊 [Slides (PDF)](docs/MSBA%20286-Slides-Ziyan%20Chen.pdf)

## Executive summary
**Business problem.** On Airbnb, almost every listing in San Francisco is rated close to five stars (average 4.87; 97.7% rated 4.5+). If stars no longer separate listings, should hosts invest time in earning *warmer written reviews*, or put their effort elsewhere?

**Answer.** Review tone barely moves bookings once star ratings are known, and this holds for both individual and professional hosts. Bookings follow levers that hosts control directly:

| Lever | Associated change in nights booked per year |
|---|---|
| Superhost status | about **+62 nights** |
| Each extra night of minimum stay | about **−10 nights** |
| 10% higher nightly price | about **−7 nights** |
| +0.1 in average review sentiment | no reliable effect |

**Recommendations**
- **Hosts:** prioritise Superhost status, competitive pricing and a short minimum stay rather than chasing more enthusiastic reviews.
- **Platform (Airbnb):** show specific review topics, such as cleanliness or noise, which may help guests more than one overall score.
- **Analysts:** don't treat Inside Airbnb's occupancy estimate as real demand when testing review effects. It is built from review counts and can create false relationships (see below).

**Skills shown:** business problem framing, data cleaning of 7,000+ listings and 438,000 reviews, NLP sentiment scoring, regression and hypothesis testing, machine learning validation (Random Forest, XGBoost, SHAP), and turning results into recommendations.

## Research questions
- **RQ1:** Does the sentiment of written guest reviews explain bookings beyond the star rating?
- **RQ2:** Is the effect different for individual hosts (1 listing) and professional hosts (2+ listings)?

## Data
[Inside Airbnb](https://insideairbnb.com/get-the-data/), San Francisco snapshot of June 14, 2026.

| Step | Listings |
|---|---|
| All listings | 7,332 |
| Short-term (minimum stay < 30 nights) | 4,377 |
| Active (1+ review in past 12 months) | 2,951 |
| Registered with the city | 2,223 |
| Has a price, top and bottom 1% trimmed | 2,023 |
| At least one English review (modeling sample) | **2,012** |

The sample includes 47,321 English reviews. The outcome is Inside Airbnb's estimate of nights booked in the past 12 months, capped at 255.

## Methods
1. **Sentiment:** VADER compound score per review (−1 to +1), averaged per listing
2. **Regression (main method):** three nested OLS models with HC3 robust standard errors and neighbourhood fixed effects
   - Model A: Occupancy = β0 + β1·Rating + γ·Controls + ε
   - Model B: Model A + β2·Sentiment → RQ1
   - Model C: Model B + β3·(Sentiment × Professional) → RQ2
3. **255-night cap:** Tobit and logit models, plus robustness checks (clustered SE, median sentiment, negative-review share, review length, squared term, 5+/10+ reviews)
4. **Validation:** Random Forest and XGBoost with vs. without sentiment (5-fold CV × 3), SHAP

## Key findings
- **H1 not supported:** sentiment raises R² by only 0.003 (0.348 → 0.351), and its sign is unstable.
- **H2 not supported:** the sentiment × host-type interaction is not significant in any model (OLS p = 0.55).
- **A measurement issue:** occupancy is estimated from review counts, so listings with few reviews have both low occupancy and noisy sentiment averages. With 10+ reviews per listing, the sentiment effect disappears.
- **What does drive bookings:** Superhost status, star rating and price rank highest in SHAP importance.
- These are associations from one city and one snapshot, not causal effects.

![SHAP importance](step2_4_modeling/outputs/fig_shap_summary.png)

## Repository structure
```
├── README.md
├── docs/                      # final report and slides (PDF)
├── listings_clean.csv         # cleaned listings (Step 1 output)
├── reviews_clean.csv          # cleaned English reviews (Step 1 output)
├── sample_funnel.csv          # sample-building steps
└── step2_4_modeling/
    ├── Step1_Data_Cleaning.ipynb
    ├── Step2_4_Modeling.ipynb # runs Steps 2–4 with explanations
    ├── config.py              # paths, outcome, controls
    ├── step2_sentiment.py     # VADER scoring
    ├── step3_regression.py    # OLS A/B/C, Tobit, logit, robustness
    ├── step4_validation.py    # Random Forest, XGBoost, SHAP
    ├── data_removal_check.py  # results on wider samples
    ├── run_all.py
    ├── requirements.txt
    └── outputs/               # tables (.xlsx) and figures (.png)
```

## How to run
```bash
conda create -n msba286 python=3.11 -y
conda activate msba286
cd step2_4_modeling
pip install -r requirements.txt
python run_all.py          # Steps 2–4, about 3 minutes (add --xgb for XGBoost)
```
The cleaned CSVs are included, so Step 1 is optional. To rebuild them, download `listings.csv.gz` and `reviews.csv.gz` from Inside Airbnb, place them two folders above `step2_4_modeling` (or edit `DATA_DIR` in the first cell), and run `Step1_Data_Cleaning.ipynb`.

## Tools
Python · pandas · statsmodels · scikit-learn · XGBoost · SHAP · VADER · langdetect · matplotlib

## Data source and license
Data from [Inside Airbnb](https://insideairbnb.com/), used under the Creative Commons Attribution 4.0 International License.
