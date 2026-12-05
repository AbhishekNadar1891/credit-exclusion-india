"""Population-level findings (survey-weighted), separate from the predictive model.

    python -m credit_exclusion.insights

1. Where is informal-credit dependence concentrated?  (by state, sector, household type)
2. The "informality premium": how much more interest do households pay informal lenders
   than banks, for comparable loans? Weighted least squares on loan-level data with
   controls and state fixed effects; standard errors clustered by FSU (village/block).

Writes reports/insights/*.csv and reports/insights/headline.json (read by the dashboard).
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .config import PROJECT_ROOT, load_params, load_survey_config

log = logging.getLogger(__name__)


def weighted_rate(d: pd.DataFrame, col: str, w: str = "weight") -> float:
    s = d[[col, w]].dropna()
    return float(np.average(s[col], weights=s[w])) if len(s) else np.nan


def exclusion_by(df: pd.DataFrame, by: str, target: str) -> pd.DataFrame:
    rows = []
    for level, g in df.groupby(by):
        ind = g[g["is_indebted"] == 1]
        rows.append(
            {
                by: level,
                "households_sampled": len(g),
                "indebted_sampled": len(ind),
                "share_indebted": weighted_rate(g, "is_indebted"),
                "share_informal_dependent": weighted_rate(ind, target),
                "est_informal_dependent_households": float(ind.loc[ind[target] == 1, "weight"].sum()),
            }
        )
    out = pd.DataFrame(rows)
    # don't publish estimates from tiny samples
    out.loc[out["indebted_sampled"] < 50, ["share_informal_dependent"]] = np.nan
    return out.sort_values("share_informal_dependent", ascending=False).round(4)


def interest_by_lender(loans: pd.DataFrame) -> pd.DataFrame:
    d = loans[loans["rate_valid"] == 1]
    rows = []
    for grp, g in d.groupby("lender_group"):
        bearing = g[g["interest_rate"] > 0]
        rows.append(
            {
                "lender_group": grp,
                "loans_sampled": len(g),
                "share_interest_free": weighted_rate(
                    g.assign(f=(g["interest_rate"] == 0).astype(float)), "f"
                ),
                "mean_rate_interest_bearing": weighted_rate(bearing, "interest_rate"),
                "median_rate_interest_bearing": float(bearing["interest_rate"].median())
                if len(bearing)
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_rate_interest_bearing").round(3)


def informality_premium(loans: pd.DataFrame) -> pd.DataFrame:
    """Rate premium (percentage points) of each lender group vs banks, interest-bearing loans."""
    # "Nature of interest" is only asked for institutional loans in Schedule 18.2, so
    # interest-bearing is defined by the reported rate: rate > 0. (Loans from relatives /
    # friends are all recorded at 0% in AIDIS 2019, so they drop out of this regression and
    # are reported separately as interest-free.)
    d = loans[(loans["rate_valid"] == 1) & (loans["interest_rate"] > 0)].copy()
    d = d.dropna(
        subset=["interest_rate", "amount_borrowed", "purpose", "tenure", "weight", "mpce_per_capita"]
    )
    hi = d["interest_rate"].quantile(0.99)
    d["interest_rate"] = d["interest_rate"].clip(upper=hi)  # winsorise reporting errors
    d["log_amount"] = np.log1p(d["amount_borrowed"])
    d["mpce_q"] = pd.qcut(d["mpce_per_capita"], 5, labels=False, duplicates="drop")
    formula = (
        "interest_rate ~ C(lender_group, Treatment('bank')) + C(purpose) + C(tenure) + secured"
        " + log_amount + C(mpce_q) + C(sector) + C(state)"
    )
    fit = smf.wls(formula, data=d, weights=d["weight"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["fsu"])[0]}
    )
    rows = []
    for name in fit.params.index:
        if name.startswith("C(lender_group"):
            grp = name.split("[T.")[1].rstrip("]")
            lo, hi_ = fit.conf_int().loc[name]
            rows.append(
                {
                    "lender_group": grp,
                    "premium_pp_vs_bank": fit.params[name],
                    "ci_low": lo,
                    "ci_high": hi_,
                    "p_value": fit.pvalues[name],
                }
            )
    out = pd.DataFrame(rows).round(3)
    out.attrs["n_loans"] = int(fit.nobs)
    out.attrs["r2"] = float(fit.rsquared)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    params = load_params(args.params)
    target = load_survey_config(params["data"]["config"]).target["name"]
    proc = PROJECT_ROOT / params["data"]["processed_dir"]
    df = pd.read_parquet(proc / f"households{args.suffix}.parquet")
    loans = pd.read_parquet(proc / f"loans{args.suffix}.parquet")
    out = PROJECT_ROOT / "reports/insights"
    out.mkdir(parents=True, exist_ok=True)

    by_state = exclusion_by(df, "state", target)
    by_sector = exclusion_by(df, "sector", target)
    by_type = exclusion_by(df, "hh_type", target)
    rates = interest_by_lender(loans)
    premium = informality_premium(loans)
    for name, t in [
        ("by_state", by_state),
        ("by_sector", by_sector),
        ("by_hh_type", by_type),
        ("interest_by_lender", rates),
        ("informality_premium", premium),
    ]:
        t.to_csv(out / f"{name}.csv", index=False)

    ind = df[df["is_indebted"] == 1]
    ml = premium.set_index("lender_group").get("premium_pp_vs_bank", pd.Series(dtype=float))
    headline = {
        "households_sampled": int(len(df)),
        "share_indebted": weighted_rate(df, "is_indebted"),
        "share_informal_dependent_among_indebted": weighted_rate(ind, target),
        "est_informal_dependent_households": float(ind.loc[ind[target] == 1, "weight"].sum()),
        "moneylender_premium_pp": float(ml.get("moneylender", np.nan)),
        "premium_model_n_loans": premium.attrs.get("n_loans"),
        "premium_model_r2": premium.attrs.get("r2"),
    }
    (out / "headline.json").write_text(json.dumps(headline, indent=2))

    print(f"Indebted households: {headline['share_indebted']:.1%} (weighted)")
    print(f"Informal-dependent among indebted: {headline['share_informal_dependent_among_indebted']:.1%}")
    print("\nInterest-rate premium vs banks (pp, comparable loans):")
    print(premium.to_string(index=False))
    print("\nMost informal-dependent states:")
    print(by_state.head(5)[["state", "share_informal_dependent", "indebted_sampled"]].to_string(index=False))


if __name__ == "__main__":
    main()
