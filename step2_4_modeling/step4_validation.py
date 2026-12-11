"""
step4_validation.py - VALIDATION: Random Forest + SHAP (and optional XGBoost).

Why this step? Regression assumes straight-line effects. A Random Forest can find curves and
interactions on its own. If sentiment also helps the forest predict occupancy (lower error
on data it has not seen), the regression result is not just an artifact of the straight-line form.

  1. 5-fold cross-validation (repeated 3 times): the model learns on 80% of listings and is
     tested on the other 20%, five times. We compare the test error WITH vs WITHOUT sentiment.
  2. SHAP: for each listing, how many nights each variable pushes the prediction up or down.
     Mean |SHAP| = overall importance. We compare importance for individual vs professional hosts.

Input : outputs/model_data.csv
Output: outputs/step4_validation_results.xlsx, fig_shap_summary.png, fig_shap_by_host.png,
        fig_shap_sentiment_dependence.png

Run:  python step4_validation.py            (Random Forest only)
      python step4_validation.py --xgb      (also XGBoost)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, cross_validate
from scipy import stats

from config import MODEL_DATA, OUT_DIR, Y, SEED

NUMERIC = ["review_scores_rating", "log_price", "accommodates", "bathrooms_num", "n_amenities",
           "minimum_nights", "superhost", "professional"]
NICE = {"review_scores_rating": "Star rating", "log_price": "Price (log)", "accommodates": "Guests",
        "bathrooms_num": "Bathrooms", "n_amenities": "Amenities", "minimum_nights": "Minimum nights",
        "superhost": "Superhost", "professional": "Professional host", "sentiment": "Review sentiment",
        "room_private": "Private/shared room", "neighbourhood": "Neighbourhood (all dummies)"}


def build_X(df, with_sentiment=True):
    X = df[NUMERIC].copy()
    X["room_private"] = (df["room_type"] != "Entire home/apt").astype(int)
    X = pd.concat([X, pd.get_dummies(df["neighbourhood_cleansed"], prefix="nb", dtype=int)], axis=1)
    if with_sentiment:
        X["sentiment"] = df["sentiment"]
    return X


def make_rf():
    # min_samples_leaf=5 keeps trees from memorising single listings (less overfitting)
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5,
                                 n_jobs=-1, random_state=SEED)


def make_xgb():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


def cv_compare(df, make_model, name):
    """Same folds for both versions, so the comparison is fair (paired)."""
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
    res = {}
    for label, ws in [("without sentiment", False), ("with sentiment", True)]:
        r = cross_validate(make_model(), build_X(df, ws), df[Y], cv=cv, scoring=scoring)
        res[label] = {"RMSE": -r["test_rmse"], "MAE": -r["test_mae"], "R2": r["test_r2"]}
    rows = []
    for metric in ["RMSE", "MAE", "R2"]:
        a, b = res["without sentiment"][metric], res["with sentiment"][metric]
        t, p = stats.ttest_rel(b, a)
        rows.append({"Model": name, "Metric": metric, "Without sentiment": a.mean(), "With sentiment": b.mean(),
                     "Change": b.mean() - a.mean(), "Folds better (of 15)": int(((b < a) if metric != "R2" else (b > a)).sum()),
                     "Paired t-test p": p})
    return pd.DataFrame(rows).round(4)


def grouped_shap(sv: pd.DataFrame) -> pd.DataFrame:
    """Add up the 36 neighbourhood dummies into one 'Neighbourhood' column."""
    nb = [c for c in sv.columns if c.startswith("nb_")]
    out = sv.drop(columns=nb).copy()
    out["neighbourhood"] = sv[nb].sum(axis=1)
    return out


def main():
    df = pd.read_csv(MODEL_DATA)
    use_xgb = "--xgb" in sys.argv
    out = {}

    # ---------- 1. Cross-validated comparison ----------
    cv_tbl = [cv_compare(df, make_rf, "Random Forest")]
    # Same test on listings with 10+ reviews: their averages are stable, so the forest cannot
    # use "extreme average = few reviews = low occupancy" as a shortcut.
    stable = df[df["n_reviews_scored"] >= 10].reset_index(drop=True)
    cv_tbl.append(cv_compare(stable, make_rf, "Random Forest, 10+ reviews"))
    if use_xgb:
        cv_tbl.append(cv_compare(df, make_xgb, "XGBoost"))
        cv_tbl.append(cv_compare(stable, make_xgb, "XGBoost, 10+ reviews"))
    out["1 CV with vs without"] = pd.concat(cv_tbl)
    print(out["1 CV with vs without"].to_string(index=False))

    # ---------- 2. SHAP on the full Random Forest ----------
    X = build_X(df, True)
    rf = make_rf().fit(X, df[Y])
    explainer = shap.TreeExplainer(rf)
    sv = pd.DataFrame(explainer.shap_values(X), columns=X.columns, index=df.index)
    g = grouped_shap(sv)

    imp = g.abs().mean().sort_values(ascending=False)
    imp_tbl = pd.DataFrame({"Variable": [NICE.get(k, k) for k in imp.index],
                            "Mean |SHAP| (nights)": imp.values.round(2),
                            "Rank": range(1, len(imp) + 1)})
    out["2 SHAP importance overall"] = imp_tbl
    print(imp_tbl.to_string(index=False))

    by = g.abs().groupby(df["host_group"]).mean().T
    by["Rank individual"] = by["Individual (1)"].rank(ascending=False).astype(int)
    by["Rank professional"] = by["Professional (2+)"].rank(ascending=False).astype(int)
    by = by.sort_values("Individual (1)", ascending=False).round(2)
    by.index = [NICE.get(k, k) for k in by.index]
    out["3 SHAP by host type"] = by.reset_index().rename(columns={"index": "Variable"})
    print(out["3 SHAP by host type"].to_string(index=False))

    # Direction: slope of SHAP(sentiment) on sentiment, by host group (positive = higher sentiment -> more nights)
    dirs = []
    for grp, d in df.groupby("host_group"):
        sl = np.polyfit(d["sentiment"], sv.loc[d.index, "sentiment"], 1)[0] / 10   # per +0.1
        dirs.append({"Host group": grp, "SHAP slope: nights per +0.1 sentiment": round(sl, 2),
                     "Mean |SHAP| sentiment": round(sv.loc[d.index, "sentiment"].abs().mean(), 2)})
    out["4 SHAP sentiment direction"] = pd.DataFrame(dirs)
    print(out["4 SHAP sentiment direction"].to_string(index=False))

    # ---------- 3. Charts ----------
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    Xg = X.drop(columns=[c for c in X.columns if c.startswith("nb_")])
    Xg["neighbourhood"] = 0  # placeholder for colouring (no single value)
    gplot = g[Xg.columns]
    plt.figure()
    shap.summary_plot(gplot.values, Xg, feature_names=[NICE.get(c, c) for c in Xg.columns],
                      show=False, plot_size=(7.5, 4.8))
    plt.title("What drives predicted nights? (RF + SHAP)", color="#0C0A9E", fontweight="bold")
    plt.tight_layout(); plt.savefig(OUT_DIR / "fig_shap_summary.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    top = by.drop(columns=["Rank individual", "Rank professional"]).head(10)[::-1]
    y = np.arange(len(top))
    ax.barh(y + 0.2, top["Individual (1)"], height=0.4, color="#0C0A9E", label="Individual (1 listing)")
    ax.barh(y - 0.2, top["Professional (2+)"], height=0.4, color="#EB9109", label="Professional (2+)")
    ax.set_yticks(y); ax.set_yticklabels(top.index)
    ax.set_xlabel("Mean |SHAP| (nights)"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Variable importance by host type", color="#0C0A9E", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_shap_by_host.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for pro, color, label in [(0, "#0C0A9E", "Individual"), (1, "#EB9109", "Professional")]:
        m = df["professional"] == pro
        ax.scatter(df.loc[m, "sentiment"], sv.loc[m, "sentiment"], s=8, alpha=0.45, color=color, label=label)
    ax.axhline(0, color="grey", lw=1, ls=":")
    ax.set_xlabel("Average review sentiment"); ax.set_ylabel("SHAP value for sentiment (nights)")
    ax.set_title("How sentiment moves the prediction", color="#0C0A9E", fontweight="bold")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_shap_sentiment_dependence.png", dpi=150); plt.close(fig)

    xlsx = OUT_DIR / "step4_validation_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        pd.DataFrame({"Note": [
            "5-fold cross-validation repeated 3 times (15 test folds); identical folds with and without sentiment.",
            "Lower RMSE/MAE and higher R2 = better out-of-sample prediction. Paired t-test compares the 15 folds.",
            "SHAP values are in nights: how much a variable moves one listing's prediction away from the average.",
            "Neighbourhood = sum of the 36 neighbourhood dummies.",
            "Random Forest: 500 trees, min_samples_leaf=5, max_features=0.5, random_state=42."]}).to_excel(xw, sheet_name="README", index=False)
        for sheet, t in out.items():
            t.to_excel(xw, sheet_name=sheet[:31], index=False)
            ws = xw.sheets[sheet[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(12, max(len(str(c.value or "")) for c in col) + 2))
        xw.sheets["README"].column_dimensions["A"].width = 110
    print(f"Saved {xlsx} and charts")


if __name__ == "__main__":
    main()
