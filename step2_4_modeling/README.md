# Steps 2–4: Modeling (MSBA 286 Capstone, Ziyan Chen)

## 1. Set up the environment (once)
Open **Anaconda Prompt** and run:
```
conda create -n msba286 python=3.11 -y
conda activate msba286
cd "C:\Users\60940\Desktop\2025-2026 UOP Study\286\final report\286_final_project\step2_4_modeling"
pip install -r requirements.txt
python -m ipykernel install --user --name msba286 --display-name "Python (msba286)"
```
In Jupyter or VS Code, choose the kernel **Python (msba286)**.

## 2. Run
Step 1 (optional, only to rebuild the clean CSVs): open `Step1_Data_Cleaning.ipynb` and run all cells.
It reads `listings.csv.gz` / `reviews.csv.gz` from the "final report" folder and saves the clean CSVs to 286_final_project.

Steps 2–4:
```
conda activate msba286
cd "C:\Users\60940\Desktop\2025-2026 UOP Study\286\final report\286_final_project\step2_4_modeling"
python run_all.py              # Steps 2-4, about 3 minutes (add --xgb for XGBoost)
python data_removal_check.py   # Section 3.3.6, reads listings.csv.gz / reviews.csv.gz from the "final report" folder
```
Or open `Step2_4_Modeling.ipynb` and run all cells.

The scripts find `listings_clean.csv` and `reviews_clean.csv` in this folder or one level up (286_final_project).
Results go to the `outputs/` folder.

## Files
| File | Role |
|---|---|
| config.py | Paths, outcome, control variables |
| step2_sentiment.py | VADER sentiment → `outputs/model_data.csv` |
| step3_regression.py | Main method: OLS Models A/B/C, RQ1 F-test, RQ2 interaction and split sample, robustness (clustered SE, negative share, median, review length, 5+/10+ reviews, squared term, logit at cap, Tobit) |
| step4_validation.py | Random Forest (+ XGBoost) with vs. without sentiment, 5-fold CV ×3, SHAP |
| data_removal_check.py | Models B and C on wider samples (price-trimmed and unregistered listings added back) |
| run_all.py | Runs Steps 2–4 |
