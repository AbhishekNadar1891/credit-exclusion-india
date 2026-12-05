"""Train and compare models; log everything to MLflow; export the serving model.

    python -m credit_exclusion.train

Split: households in the same first-stage unit (village / urban block) share a local
credit market, so a random split would leak — we split by FSU (GroupShuffleSplit).
Metrics are reported both unweighted (model quality) and survey-weighted (what it means
for the population).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from .config import PROJECT_ROOT, load_params, load_survey_config
from .features import FEATURES, make_preprocessor, model_frame

log = logging.getLogger(__name__)


def group_split(n: int, groups: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(np.zeros(n), groups=groups))


def metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None, threshold: float = 0.5) -> dict:
    yhat = (p >= threshold).astype(int)
    out = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "base_rate": float(np.mean(y)),
    }
    if w is not None:
        out["roc_auc_weighted"] = roc_auc_score(y, p, sample_weight=w)
        out["pr_auc_weighted"] = average_precision_score(y, p, sample_weight=w)
    return {k: float(v) for k, v in out.items()}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 2)


def build_model(name: str, params: dict) -> Pipeline:
    if name == "dummy":
        return Pipeline([("prep", make_preprocessor()), ("clf", DummyClassifier(strategy="prior"))])
    if name == "logistic":
        return Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000, C=0.5))])
    if name == "lightgbm":
        lp = params["train"]["lightgbm"]
        clf = lgb.LGBMClassifier(**lp, random_state=params["split"]["seed"], verbose=-1)
        return Pipeline([("prep", make_preprocessor(scale=False)), ("clf", clf)])
    raise ValueError(name)


def fit_model(name: str, pipe: Pipeline, X_tr, y_tr, w_tr, X_va, y_va, params: dict) -> Pipeline:
    fit_kw = {}
    if params["train"]["use_sample_weight"]:
        fit_kw["clf__sample_weight"] = w_tr
    if name == "lightgbm":
        # early stopping on a group-held-out validation set
        prep = pipe.named_steps["prep"].fit(X_tr)
        X_va_t = prep.transform(X_va)
        if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:  # lightgbm >= 4.6
            fit_kw.update({"clf__eval_X": (X_va_t,), "clf__eval_y": (y_va,)})
        else:
            fit_kw["clf__eval_set"] = [(X_va_t, y_va)]
        fit_kw["clf__callbacks"] = [
            lgb.early_stopping(params["train"]["early_stopping_rounds"], verbose=False)
        ]
    pipe.fit(X_tr, y_tr, **fit_kw)
    # baseline for linear SHAP values (see explain.py)
    pipe.background_mean_ = np.asarray(pipe.named_steps["prep"].transform(X_tr)).mean(axis=0)
    return pipe


def data_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _mlflow():
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"))
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "credit-exclusion"))
        return mlflow
    except ImportError:
        log.warning("mlflow not installed — skipping experiment tracking")
        return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--data", default="data/processed/households.parquet")
    ap.add_argument("--register", action="store_true", help="register the serving model in MLflow")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    params = load_params(args.params)
    cfg = load_survey_config(params["data"]["config"])
    target = cfg.target["name"]
    data_path = PROJECT_ROOT / args.data
    df = pd.read_parquet(data_path)
    X, y = model_frame(df, target)
    ind = df[df["is_indebted"] == 1]
    groups, w = ind["fsu"].to_numpy(), ind["weight"].to_numpy()
    y = y.to_numpy()

    seed, ts = params["split"]["seed"], params["split"]["test_size"]
    tr_idx, te_idx = group_split(len(X), groups, ts, seed)
    tr2, va = group_split(len(tr_idx), groups[tr_idx], 0.2, seed + 1)
    fit_idx, val_idx = tr_idx[tr2], tr_idx[va]
    log.info("train %d / val %d / test %d households (split by FSU)", len(fit_idx), len(val_idx), len(te_idx))

    reports = PROJECT_ROOT / "reports"
    models_dir = PROJECT_ROOT / "models"
    reports.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    pd.DataFrame({"hhid": ind["hhid"].to_numpy()[te_idx]}).to_csv(reports / "test_hhids.csv", index=False)

    mlflow = _mlflow()
    fingerprint = data_fingerprint(data_path)
    results, fitted = {}, {}
    for name in params["train"]["models"]:
        pipe = fit_model(
            name,
            build_model(name, params),
            X.iloc[fit_idx],
            y[fit_idx],
            w[fit_idx],
            X.iloc[val_idx],
            y[val_idx],
            params,
        )
        p_val = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        thr = best_f1_threshold(y[val_idx], p_val) if name != "dummy" else 0.5
        p_te = pipe.predict_proba(X.iloc[te_idx])[:, 1]
        m = metrics(y[te_idx], p_te, w[te_idx], thr)
        m["threshold"] = thr
        results[name], fitted[name] = m, pipe
        log.info(
            "%-9s ROC-AUC %.3f | PR-AUC %.3f | Brier %.3f | F1@%.2f %.3f",
            name,
            m["roc_auc"],
            m["pr_auc"],
            m["brier"],
            thr,
            m["f1"],
        )

        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.set_tags(
                    {
                        "model": name,
                        "data_fingerprint": fingerprint,
                        "target": target,
                        "survey_round": str(cfg.round),
                    }
                )
                mlflow.log_params(
                    {
                        "model": name,
                        "n_train": len(fit_idx),
                        "n_test": len(te_idx),
                        "use_sample_weight": params["train"]["use_sample_weight"],
                        **(
                            {f"lgb_{k}": v for k, v in params["train"]["lightgbm"].items()}
                            if name == "lightgbm"
                            else {}
                        ),
                    }
                )
                mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
                if name == params["train"]["serve_model"]:
                    sample = X.iloc[te_idx[:50]]
                    info = mlflow.sklearn.log_model(
                        pipe,
                        name="model",
                        signature=mlflow.models.infer_signature(sample, pipe.predict_proba(sample)[:, 1]),
                        pyfunc_predict_fn="predict_proba",
                        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                        registered_model_name="credit-exclusion" if args.register else None,
                    )
                    results[name]["mlflow_model_uri"] = info.model_uri

    serve = params["train"]["serve_model"]
    if results[serve]["pr_auc"] < results["logistic"]["pr_auc"]:
        log.warning("%s did not beat logistic regression on PR-AUC — serving logistic instead", serve)
        serve = "logistic"
    joblib.dump(fitted[serve], models_dir / "model.joblib")
    meta = {
        "model": serve,
        "target": target,
        "threshold": results[serve]["threshold"],
        "features": FEATURES,
        "test_metrics": {k: v for k, v in results[serve].items() if k != "mlflow_model_uri"},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_fingerprint": fingerprint,
        "survey_round": cfg.round,
        "n_train": int(len(fit_idx)),
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))
    print(pd.DataFrame(results).T[["roc_auc", "pr_auc", "brier", "f1", "threshold"]].round(3).to_string())
    print(f"\nserving model: {serve} -> models/model.joblib")


if __name__ == "__main__":
    main()
