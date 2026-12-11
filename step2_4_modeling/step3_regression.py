"""
step3_regression.py - MAIN METHOD: regression models for RQ1 and RQ2.

Input : outputs/model_data.csv (from Step 2)
Output: outputs/step3_regression_results.xlsx  (all tables)
        outputs/fig_rq2_slopes.png              (predicted nights vs sentiment, by host type)
        outputs/fig_rq2_coef.png                (sentiment effect by host type, with 95% CI)

The logic in one sentence per model:
  Model A  occupancy ~ star rating + controls                  -> how much do stars + controls explain?
  Model B  Model A + sentiment                                 -> RQ1: does sentiment add anything BEYOND stars?
  Model C  Model B + sentiment x professional                  -> RQ2: is the sentiment effect different for pro hosts?

Sentiment enters as sentiment_x10 (= sentiment * 10), so its coefficient reads as
"extra nights booked per year when average sentiment is 0.1 higher" (0.1 is about 1 SD).

Standard errors: HC3 (robust to unequal variance). Robustness: clustered by host,
logistic model for hitting the 255-night cap, Tobit (censored at 255), negative-review share.

Run:  python step3_regression.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MODEL_DATA, OUT_DIR, Y, CAP, CONTROLS

S = "sentiment_x10"
FORMULA_A = f"{Y} ~ " + " + ".join(CONTROLS)
FORMULA_B = FORMULA_A + f" + {S}"
FORMULA_C = FORMULA_B + f" + {S}:professional"
KEY = ["review_scores_rating", S, f"{S}:professional", "professional", "superhost",
       "log_price", "accommodates", "bathrooms_num", "n_amenities", "minimum_nights",
       "C(room_type)[T.Private/shared room]"]


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def coef_table(models: dict, keep=KEY) -> pd.DataFrame:
    """Side-by-side table: coefficient + stars, (SE) underneath - the usual paper format."""
    rows = []
    for v in keep:
        c_row, se_row = {"Variable": v}, {"Variable": ""}
        for name, m in models.items():
            if v in m.params:
                c_row[name] = f"{m.params[v]:.2f}{stars(m.pvalues[v])}"
                se_row[name] = f"({m.bse[v]:.2f})"
            else:
                c_row[name] = se_row[name] = ""
        rows += [c_row, se_row]
    for label, f in [("Neighbourhood FE", lambda m: "Yes"),
                     ("N", lambda m: f"{int(m.nobs):,}"),
                     ("R-squared", lambda m: f"{m.rsquared:.3f}" if hasattr(m, "rsquared") else ""),
                     ("Adj. R-squared", lambda m: f"{m.rsquared_adj:.3f}" if hasattr(m, "rsquared_adj") else "")]:
        rows.append({"Variable": label, **{n: f(m) for n, m in models.items()}})
    return pd.DataFrame(rows)


def pre_checks(df):
    """(1) Is sentiment just a copy of stars? (2) Multicollinearity (VIF)."""
    corr = df[["sentiment", "neg_share", "review_scores_rating", Y]].corr().round(3)
    num = ["review_scores_rating", "sentiment", "log_price", "accommodates", "bathrooms_num",
           "n_amenities", "minimum_nights", "superhost", "professional"]
    X = sm.add_constant(df[num])
    vif = pd.DataFrame({"Variable": num,
                        "VIF": [round(variance_inflation_factor(X.values, i + 1), 2) for i in range(len(num))]})
    vif["Rule of thumb"] = np.where(vif["VIF"] > 5, "Check (>5)", "OK (<5)")
    return corr, vif


def tobit_right_censored(df, formula, cap=CAP):
    """Tobit model: treats 255 as 'at least 255' instead of 'exactly 255'.
    Written by hand because statsmodels has no built-in Tobit."""
    y, X = smf.ols(formula, df).data.endog, smf.ols(formula, df).data.exog
    names = smf.ols(formula, df).data.xnames
    cens = y >= cap
    ols = sm.OLS(y, X).fit()
    start = np.append(ols.params, np.log(np.std(ols.resid)))

    def nll(theta):
        b, sigma = theta[:-1], np.exp(theta[-1])
        xb = X @ b
        ll_unc = stats.norm.logpdf(y[~cens], xb[~cens], sigma)
        ll_cen = stats.norm.logsf(cap, xb[cens], sigma)          # P(y* >= cap)
        return -(ll_unc.sum() + ll_cen.sum())

    from scipy.optimize import minimize
    from statsmodels.tools.numdiff import approx_hess
    res = minimize(nll, start, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 200000})
    cov = np.linalg.inv(approx_hess(res.x, nll))     # SE from the curvature of the likelihood
    se = np.sqrt(np.diag(cov))
    out = pd.DataFrame({"coef": res.x, "se": se}, index=names + ["log_sigma"])
    out["z"] = out["coef"] / out["se"]
    out["p"] = 2 * stats.norm.sf(np.abs(out["z"]))
    return out, res.success


def main():
    df = pd.read_csv(MODEL_DATA)
    print(f"Modeling sample: {len(df):,} listings")
    out = {}

    # ---------- 0. Pre-checks ----------
    corr, vif = pre_checks(df)
    out["0a Correlations"] = corr.reset_index().rename(columns={"index": "Variable"})
    out["0b VIF"] = vif
    # Reliability check: averages of 1-2 reviews swing to the extremes, and listings with few reviews
    # automatically have low estimated occupancy (occupancy is built from review counts).
    bins = pd.cut(df["n_reviews_scored"], [0, 2, 4, 9, 24, 10_000], labels=["1-2", "3-4", "5-9", "10-24", "25+"])
    rel = (df.groupby(bins, observed=True)
           .agg(Listings=("id", "size"), Sentiment_mean=("sentiment", "mean"), Sentiment_SD=("sentiment", "std"),
                Star_rating_mean=("review_scores_rating", "mean"), Occupancy_mean=(Y, "mean"))
           .round(3).reset_index().rename(columns={"n_reviews_scored": "English reviews in window"}))
    out["0c Reliability by n reviews"] = rel
    print(rel.to_string(index=False))
    print("\nCorrelation sentiment vs star rating:", corr.loc["sentiment", "review_scores_rating"])
    print(vif.to_string(index=False))

    # ---------- 1. Models A, B, C (HC3 robust SE) ----------
    mA = smf.ols(FORMULA_A, df).fit(cov_type="HC3")
    mB = smf.ols(FORMULA_B, df).fit(cov_type="HC3")
    mC = smf.ols(FORMULA_C, df).fit(cov_type="HC3")
    out["1 Main models A-B-C"] = coef_table({"Model A (stars)": mA, "Model B (+sentiment)": mB,
                                             "Model C (+interaction)": mC})

    # ---------- 2. RQ1: does sentiment add explanatory power? ----------
    fA = smf.ols(FORMULA_A, df).fit()     # plain fits for the classic nested F-test
    fB = smf.ols(FORMULA_B, df).fit()
    F, pF, ddf = fB.compare_f_test(fA)
    wald = mB.wald_test(f"{S} = 0", scalar=True)   # robust version of the same question
    b, se = mB.params[S], mB.bse[S]
    rq1 = pd.DataFrame({
        "Statistic": ["R-squared Model A", "R-squared Model B", "R-squared gain",
                      "Adj. R-squared Model A", "Adj. R-squared Model B",
                      "Nested F-test (A vs B): F", "Nested F-test: p-value",
                      "Robust Wald test (HC3): p-value",
                      "Sentiment coef. (nights per +0.1 sentiment)", "95% CI low", "95% CI high",
                      "Star rating coef. in Model A", "Star rating coef. in Model B"],
        "Value": [mA.rsquared, mB.rsquared, mB.rsquared - mA.rsquared,
                  mA.rsquared_adj, mB.rsquared_adj, F, pF, float(wald.pvalue),
                  b, b - 1.96 * se, b + 1.96 * se,
                  mA.params["review_scores_rating"], mB.params["review_scores_rating"]]})
    rq1["Value"] = rq1["Value"].round(4)
    out["2 RQ1 test"] = rq1
    print("\nRQ1\n", rq1.to_string(index=False))

    # ---------- 3. RQ2: individual vs professional ----------
    split = {}
    for g, d in df.groupby("host_group"):
        f = FORMULA_B.replace(" + professional", "")     # constant inside each group
        split[g] = smf.ols(f, d).fit(cov_type="HC3")
    out["3a RQ2 split sample"] = coef_table({f"Model B: {g}": m for g, m in split.items()},
                                            keep=[k for k in KEY if k not in (f"{S}:professional", "professional")])
    inter = mC.params[f"{S}:professional"]
    rq2 = pd.DataFrame({
        "Statistic": ["Sentiment effect, individual hosts (Model C)",
                      "Sentiment effect, professional hosts (Model C) = main + interaction",
                      "Interaction coef. (difference)", "Interaction p-value (HC3)",
                      "Split sample: individual coef.", "Split sample: individual p-value",
                      "Split sample: professional coef.", "Split sample: professional p-value"],
        "Value": [mC.params[S], mC.params[S] + inter, inter, mC.pvalues[f"{S}:professional"],
                  split["Individual (1)"].params[S], split["Individual (1)"].pvalues[S],
                  split["Professional (2+)"].params[S], split["Professional (2+)"].pvalues[S]]})
    rq2["Value"] = rq2["Value"].round(4)
    out["3b RQ2 test"] = rq2
    print("\nRQ2\n", rq2.to_string(index=False))

    # ---------- 4. Robustness checks ----------
    rob = {}
    # (a) SE clustered by host: listings of the same pro host are not independent
    rob["B, clustered SE by host"] = smf.ols(FORMULA_B, df).fit(cov_type="cluster", cov_kwds={"groups": df["host_id"]})
    rob["C, clustered SE by host"] = smf.ols(FORMULA_C, df).fit(cov_type="cluster", cov_kwds={"groups": df["host_id"]})
    # (b) negative-review share instead of mean sentiment (negatives may matter more)
    df["neg_share_x10"] = df["neg_share"] * 10     # coef = per +10 percentage points of negative reviews
    rob["B with neg. share"] = smf.ols(FORMULA_A + " + neg_share_x10", df).fit(cov_type="HC3")
    # (c) median instead of mean sentiment (less sensitive to one extreme review)
    df["sent_median_x10"] = df["sentiment_median"] * 10
    rob["B with median sentiment"] = smf.ols(FORMULA_A + " + sent_median_x10", df).fit(cov_type="HC3")
    # (d) control for review length (VADER gives longer reviews higher scores)
    rob["B + review length"] = smf.ols(FORMULA_B + " + log_words", df).fit(cov_type="HC3")
    # (e) only listings with enough reviews for a stable average (a mean of 2 reviews is noisy)
    rob["B, 5+ reviews"] = smf.ols(FORMULA_B, df[df["n_reviews_scored"] >= 5]).fit(cov_type="HC3")
    rob["B, 10+ reviews"] = smf.ols(FORMULA_B, df[df["n_reviews_scored"] >= 10]).fit(cov_type="HC3")
    rob["C, 10+ reviews"] = smf.ols(FORMULA_C, df[df["n_reviews_scored"] >= 10]).fit(cov_type="HC3")
    # (f) curved (inverted-U) effect: add sentiment squared (centred so the linear term = effect at the mean)
    df["sentiment_sq"] = (df[S] - df[S].mean()) ** 2
    rob["B + squared"] = smf.ols(FORMULA_B + " + sentiment_sq", df).fit(cov_type="HC3")
    rob["B + squared, 10+ reviews"] = smf.ols(FORMULA_B + " + sentiment_sq", df[df["n_reviews_scored"] >= 10]).fit(cov_type="HC3")
    rob_tbl = coef_table(rob, keep=["review_scores_rating", S, f"{S}:professional", "sentiment_sq", "neg_share_x10",
                                    "sent_median_x10", "log_words"])
    out["4a Robustness OLS"] = rob_tbl

    # (g) Logistic: probability of hitting the 255-night cap (fully booked by the estimate)
    logitB = smf.logit(FORMULA_B.replace(Y, "at_cap"), df).fit(disp=0, cov_type="HC3")
    logitC = smf.logit(FORMULA_C.replace(Y, "at_cap"), df).fit(disp=0, cov_type="HC3")
    ame = logitB.get_margeff(at="overall").summary_frame()
    lg = pd.DataFrame({
        "Statistic": ["Logit B: sentiment coef. (log-odds)", "Logit B: p-value",
                      "Odds ratio per +0.1 sentiment",
                      "Avg. marginal effect: change in P(at cap) per +0.1 sentiment",
                      "Logit C: interaction coef.", "Logit C: interaction p-value",
                      "Pseudo R-squared B"],
        "Value": [logitB.params[S], logitB.pvalues[S], np.exp(logitB.params[S]),
                  ame.loc[S, "dy/dx"], logitC.params[f"{S}:professional"],
                  logitC.pvalues[f"{S}:professional"], logitB.prsquared]}).round(4)
    out["4b Robustness logit at_cap"] = lg

    # (h) Tobit: right-censored at 255
    tob_rows = []
    for name, f in [("Tobit B", FORMULA_B), ("Tobit C", FORMULA_C)]:
        t, ok = tobit_right_censored(df, f)
        for v in [S, f"{S}:professional", "review_scores_rating"]:
            if v in t.index:
                tob_rows.append({"Model": name, "Variable": v, "coef": round(t.loc[v, "coef"], 3),
                                 "se": round(t.loc[v, "se"], 3), "p": round(t.loc[v, "p"], 4),
                                 "converged": ok})
    out["4c Robustness Tobit"] = pd.DataFrame(tob_rows)
    print("\nRobustness\n", rob_tbl.to_string(index=False)); print(lg.to_string(index=False))
    print(out["4c Robustness Tobit"].to_string(index=False))

    # ---------- 5. Full model output (for the appendix) ----------
    full = []
    for name, m in [("Model A", mA), ("Model B", mB), ("Model C", mC)]:
        t = pd.DataFrame({"Model": name, "Variable": m.params.index, "coef": m.params.values,
                          "se_HC3": m.bse.values, "p": m.pvalues.values})
        full.append(t)
    out["5 Full coefficients"] = pd.concat(full).round(4)

    # ---------- 6. Save tables ----------
    xlsx = OUT_DIR / "step3_regression_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        notes = pd.DataFrame({"Note": [
            "Outcome: estimated_occupancy_l365d (estimated nights booked in the 12 months before 14 Jun 2026, capped at 255).",
            "sentiment_x10 = mean VADER compound score x 10, so the coefficient = extra nights per +0.1 sentiment (about 1 SD).",
            "All OLS models include 36 neighbourhood fixed effects. Standard errors: HC3 robust unless stated.",
            "Significance: *** p<0.01, ** p<0.05, * p<0.1. Standard errors in parentheses.",
            "Review counts are excluded as predictors because occupancy is estimated from them (leakage).",
            f"Sample: {len(df):,} registered San Francisco listings with at least one English review in the window."]})
        notes.to_excel(xw, sheet_name="README", index=False)
        for sheet, t in out.items():
            t.to_excel(xw, sheet_name=sheet[:31], index=False)
            ws = xw.sheets[sheet[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(70, max(12, max(len(str(c.value or "")) for c in col) + 2))
        ws = xw.sheets["README"]; ws.column_dimensions["A"].width = 120

    # ---------- 7. Charts ----------
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    # (a) Predicted nights across the sentiment range, by host type (Model C, others at their means/modes)
    grid = np.linspace(df["sentiment"].quantile(0.05), df["sentiment"].quantile(0.95), 50)
    base = {c: df[c].mean() for c in ["review_scores_rating", "log_price", "accommodates", "bathrooms_num",
                                      "n_amenities", "minimum_nights", "superhost"]}
    base["room_type"] = df["room_type"].mode()[0]
    base["neighbourhood_cleansed"] = df["neighbourhood_cleansed"].mode()[0]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for pro, color, label in [(0, "#0C0A9E", "Individual host (1 listing)"), (1, "#EB9109", "Professional host (2+)")]:
        nd = pd.DataFrame([{**base, "professional": pro, S: g * 10} for g in grid])
        pr = mC.get_prediction(nd).summary_frame()
        ax.plot(grid, pr["mean"], color=color, lw=2.2, label=label)
        ax.fill_between(grid, pr["mean_ci_lower"], pr["mean_ci_upper"], color=color, alpha=0.15)
    ax.set_title("Predicted nights booked vs. review sentiment (Model C)", color="#0C0A9E", fontweight="bold")
    ax.set_xlabel("Average review sentiment (5th to 95th percentile)")
    ax.set_ylabel("Predicted nights booked / year")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_rq2_slopes.png", dpi=150); plt.close(fig)

    # (b) Coefficient plot
    labels = ["All listings (Model B)", "Individual hosts", "Professional hosts"]
    ms = [mB, split["Individual (1)"], split["Professional (2+)"]]
    est = [m.params[S] for m in ms]; err = [1.96 * m.bse[S] for m in ms]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.errorbar(est, range(3), xerr=err, fmt="o", color="#0C0A9E", ecolor="#BFBEF7", elinewidth=6, capsize=0)
    ax.axvline(0, color="grey", lw=1, ls=":")
    ax.set_yticks(range(3)); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Extra nights booked per +0.1 sentiment (95% CI)")
    ax.set_title("Sentiment effect by host type", color="#0C0A9E", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_DIR / "fig_rq2_coef.png", dpi=150); plt.close(fig)
    print(f"\nSaved {xlsx} and charts")


if __name__ == "__main__":
    main()
