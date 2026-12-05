"""Evaluate the serving model on the held-out (FSU-grouped) test set.

    python -m credit_exclusion.evaluate

Writes to reports/:
  feature_importance.csv / .png   mean |SHAP| per feature
  fairness.csv                    performance by social group, religion, sector, head gender
  calibration.csv                 predicted vs observed rate by decile
"""

from __future__ import annotations

import argparse
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .config import PROJECT_ROOT  # noqa: E402
from .explain import global_importance  # noqa: E402
from .features import to_features  # noqa: E402

log = logging.getLogger(__name__)
AUDIT_GROUPS = ["social_group", "religion", "sector", "head_female"]


def group_audit(df: pd.DataFrame, p: np.ndarray, target: str, thr: float) -> pd.DataFrame:
    """Equal-opportunity style audit. Protected attributes are NOT model inputs, but the
    model can still treat groups differently through correlated features (proxies)."""
    d = df.assign(p=p, yhat=(p >= thr).astype(int))
    rows = []
    for g in AUDIT_GROUPS:
        for level, s in d.groupby(g, dropna=True):
            if len(s) < 30:
                continue
            y = s[target].astype(int)
            pos, neg = y == 1, y == 0
            rows.append(
                {
                    "attribute": g,
                    "group": level,
                    "n": len(s),
                    "observed_rate": y.mean(),
                    "mean_predicted": s["p"].mean(),
                    "flag_rate": s["yhat"].mean(),
                    "tpr": s.loc[pos, "yhat"].mean() if pos.any() else np.nan,
                    "fpr": s.loc[neg, "yhat"].mean() if neg.any() else np.nan,
                    "roc_auc": roc_auc_score(y, s["p"]) if y.nunique() == 2 else np.nan,
                }
            )
    return pd.DataFrame(rows).round(4)


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop")
    return (
        pd.DataFrame({"y": y, "p": p, "bin": q})
        .groupby("bin", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index(drop=True)
        .round(4)
    )


def plot_importance(imp: pd.Series, path) -> None:
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#2a6f97")
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("What drives informal-credit dependence")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/households.parquet")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    meta = json.loads((PROJECT_ROOT / "models/metadata.json").read_text())
    pipe = joblib.load(PROJECT_ROOT / "models/model.joblib")
    target, thr = meta["target"], meta["threshold"]
    df = pd.read_parquet(PROJECT_ROOT / args.data)
    df["hhid"] = df["hhid"].astype(str)
    test_ids = pd.read_csv(PROJECT_ROOT / "reports/test_hhids.csv", dtype=str)["hhid"]
    test = df[df["hhid"].isin(test_ids) & (df["is_indebted"] == 1)].reset_index(drop=True)
    X = to_features(test)
    p = pipe.predict_proba(X)[:, 1]

    reports = PROJECT_ROOT / "reports"
    imp = global_importance(pipe, X)
    imp.rename("mean_abs_shap").to_csv(reports / "feature_importance.csv")
    plot_importance(imp, reports / "feature_importance.png")
    audit = group_audit(test, p, target, thr)
    audit.to_csv(reports / "fairness.csv", index=False)
    calibration(test[target].to_numpy().astype(int), p).to_csv(reports / "calibration.csv", index=False)

    print("Top drivers:\n" + imp.head(10).round(3).to_string())
    print("\nFairness audit (largest TPR gap within each attribute):")
    for attr, s in audit.groupby("attribute"):
        print(
            f"  {attr:13s} TPR {s['tpr'].min():.2f}-{s['tpr'].max():.2f} | "
            f"FPR {s['fpr'].min():.2f}-{s['fpr'].max():.2f}"
        )


if __name__ == "__main__":
    main()
