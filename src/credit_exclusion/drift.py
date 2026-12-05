"""Data drift and model decay between two survey rounds (or any two household tables).

    python -m credit_exclusion.drift --reference data/processed/households_reference.parquet \
                                     --current   data/processed/households.parquet

The story this supports: a model trained on AIDIS 2013 is used to score 2019 households.
How much has the population shifted (feature drift) and how much did accuracy drop
(performance decay)? If drift crosses the alert threshold -> retrain on the new round.

Drift metric: Population Stability Index (PSI) per feature.
  PSI < 0.10 stable | 0.10-0.25 moderate shift | > 0.25 major shift
Numeric features use reference-quantile bins; categoricals use their levels.
Writes reports/drift/drift_report.json and drift_report.html.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import PROJECT_ROOT, load_params, load_survey_config
from .features import CATEGORICAL_FEATURES, FEATURES, to_features

log = logging.getLogger(__name__)
EPS = 1e-4


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna(), cur.dropna()
    if ref.nunique() <= 1 or cur.empty:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # mostly-constant (e.g. mostly zeros): fall back to value shares
        return psi_categorical(ref.round(6).astype(str), cur.round(6).astype(str))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    levels = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    return _psi(r, c)


def _psi(r: np.ndarray, c: np.ndarray) -> float:
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, warn: float, alert: float) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        if f in CATEGORICAL_FEATURES:
            psi = psi_categorical(ref[f], cur[f])
            r_stat, c_stat = ref[f].mode().iat[0], cur[f].mode().iat[0]
        else:
            psi = psi_numeric(ref[f], cur[f])
            r_stat, c_stat = round(float(ref[f].median()), 3), round(float(cur[f].median()), 3)
        status = "alert" if psi > alert else "warn" if psi > warn else "ok"
        rows.append(
            {
                "feature": f,
                "psi": round(psi, 4),
                "status": status,
                "reference_typical": r_stat,
                "current_typical": c_stat,
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def performance(pipe, X: pd.DataFrame, y: pd.Series) -> dict:
    p = pipe.predict_proba(X)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "base_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "n": int(len(y)),
    }


def to_html(report: dict, table: pd.DataFrame) -> str:
    colors = {"alert": "#f8d7da", "warn": "#fff3cd", "ok": "#ffffff"}
    rows = "".join(
        f"<tr style='background:{colors[r.status]}'><td>{r.feature}</td><td>{r.psi:.3f}</td>"
        f"<td>{r.status}</td><td>{r.reference_typical}</td><td>{r.current_typical}</td></tr>"
        for r in table.itertuples()
    )
    perf = report.get("performance", {})
    perf_html = "".join(
        f"<li><b>{k}</b>: ROC-AUC {v['roc_auc']:.3f}, PR-AUC {v['pr_auc']:.3f}, "
        f"base rate {v['base_rate']:.1%}, mean predicted {v['mean_predicted']:.1%}</li>"
        for k, v in perf.items()
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Drift report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:6px;font-size:14px}}
th{{background:#f3f3f3;text-align:left}}</style></head><body>
<h1>Data drift report</h1>
<p>Reference: <code>{report["reference"]}</code><br>Current: <code>{report["current"]}</code></p>
<h2>Verdict: {report["verdict"]}</h2>
<p>{report["n_alert"]} features with major shift (PSI &gt; {report["psi_alert"]}),
{report["n_warn"]} with moderate shift (PSI &gt; {report["psi_warn"]}).</p>
<h3>Model performance</h3><ul>{perf_html}</ul>
<h3>Feature drift (PSI)</h3>
<table><tr><th>feature</th><th>PSI</th><th>status</th><th>reference (median/mode)</th>
<th>current (median/mode)</th></tr>{rows}</table></body></html>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--reference")
    ap.add_argument("--current")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit 1 if retraining is needed (for CI)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    params = load_params(args.params)
    p = params["drift"]
    t = load_survey_config(params["data"]["config"]).target["name"]
    ref_path = args.reference or p["reference"]
    cur_path = args.current or p["current"]
    ref = pd.read_parquet(PROJECT_ROOT / ref_path)
    cur = pd.read_parquet(PROJECT_ROOT / cur_path)
    ref_i, cur_i = ref[ref["is_indebted"] == 1], cur[cur["is_indebted"] == 1]
    Xr, Xc = to_features(ref_i), to_features(cur_i)

    table = feature_drift(Xr, Xc, p["psi_warn"], p["psi_alert"])
    report = {
        "reference": ref_path,
        "current": cur_path,
        "psi_warn": p["psi_warn"],
        "psi_alert": p["psi_alert"],
        "n_alert": int((table["status"] == "alert").sum()),
        "n_warn": int((table["status"] == "warn").sum()),
        "target_drift": {"reference_rate": float(ref_i[t].mean()), "current_rate": float(cur_i[t].mean())},
    }
    model_path = PROJECT_ROOT / "models/model.joblib"
    if model_path.exists():
        pipe = joblib.load(model_path)
        report["performance"] = {
            "reference": performance(pipe, Xr, ref_i[t].astype(int)),
            "current": performance(pipe, Xc, cur_i[t].astype(int)),
        }
    report["verdict"] = "RETRAIN RECOMMENDED" if report["n_alert"] > 0 else "stable"
    report["features"] = table.to_dict(orient="records")

    out = PROJECT_ROOT / "reports/drift"
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "drift_report.html").write_text(to_html(report, table))
    print(f"Verdict: {report['verdict']} ({report['n_alert']} alert, {report['n_warn']} warn)")
    print(table.head(10).to_string(index=False))
    if "performance" in report:
        for k, v in report["performance"].items():
            print(
                f"{k:9s} ROC-AUC {v['roc_auc']:.3f} | PR-AUC {v['pr_auc']:.3f} | base rate {v['base_rate']:.1%}"
            )
    return 1 if (args.fail_on_alert and report["n_alert"]) else 0


if __name__ == "__main__":
    sys.exit(main())
