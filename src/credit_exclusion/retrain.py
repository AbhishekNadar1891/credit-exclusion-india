"""Monitor -> retrain -> compare -> promote (or roll back).

    python -m credit_exclusion.retrain --current data/processed/households.parquet

1. Run the drift check of the production model against the new data.
2. If no feature crosses the PSI alert threshold: keep the current model, stop.
3. Otherwise archive the production model, retrain on the new data (same FSU-grouped
   split), and score BOTH models on the new held-out test set.
4. Promote the challenger only if it has a lower Brier score on the new test set; else
   roll back. Brier (not PR-AUC) because a model can still *rank* households well after
   drift while its probabilities are badly off (e.g. predicting 50% informal dependence
   when the true rate fell to 20%) — and calibrated probabilities are what a lender or
   policymaker actually uses.
The decision is written to reports/retrain_decision.json (and the runs are in MLflow).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from . import drift, train
from .config import PROJECT_ROOT, load_params, load_survey_config
from .features import to_features

log = logging.getLogger(__name__)


def score_on_test(pipe, data_path: str, target: str) -> dict:
    df = pd.read_parquet(PROJECT_ROOT / data_path)
    df["hhid"] = df["hhid"].astype(str)
    ids = pd.read_csv(PROJECT_ROOT / "reports/test_hhids.csv", dtype=str)["hhid"]
    test = df[df["hhid"].isin(ids) & (df["is_indebted"] == 1)]
    y = test[target].astype(int)
    p = pipe.predict_proba(to_features(test))[:, 1]
    return {
        "brier": float(brier_score_loss(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--current", default="data/processed/households.parquet")
    ap.add_argument("--force", action="store_true", help="retrain even if no drift alert")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    target = load_survey_config(params["data"]["config"]).target["name"]
    models = PROJECT_ROOT / "models"

    drift.main(["--params", args.params, "--current", args.current])
    report = json.loads((PROJECT_ROOT / "reports/drift/drift_report.json").read_text())
    decision = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "drift_verdict": report["verdict"],
        "n_alert_features": report["n_alert"],
    }

    if report["n_alert"] == 0 and not args.force:
        decision["action"] = "kept current model (no drift alert)"
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        archive = models / "archive" / stamp
        archive.mkdir(parents=True)
        for f in ("model.joblib", "metadata.json"):
            shutil.copy2(models / f, archive / f)
        champion = joblib.load(archive / "model.joblib")

        train.main(["--params", args.params, "--data", args.current])  # writes new models/ + test ids
        challenger = joblib.load(models / "model.joblib")
        champ = score_on_test(champion, args.current, target)
        chall = score_on_test(challenger, args.current, target)
        decision.update(
            {
                "champion_on_new_data": champ,
                "challenger_on_new_data": chall,
                "archived_to": str(archive.relative_to(PROJECT_ROOT)),
            }
        )
        if chall["brier"] < champ["brier"]:
            decision["action"] = "promoted retrained model"
        else:
            for f in ("model.joblib", "metadata.json"):
                shutil.copy2(archive / f, models / f)
            decision["action"] = "rolled back: retrained model was not better"

    (PROJECT_ROOT / "reports/retrain_decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
