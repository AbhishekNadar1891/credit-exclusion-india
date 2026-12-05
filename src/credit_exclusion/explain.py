"""Per-household explanations (SHAP values) for the serving pipeline.

- LightGBM: exact TreeSHAP via the booster's own `pred_contrib=True` (no `shap` package
  needed at serving time, which keeps the Docker image small).
- Logistic regression: for a linear model (independent features), the SHAP value of a
  feature is coef * (x - training mean of x), computed on the transformed columns.
  train.py stores that training mean on the pipeline as `background_mean_`.

Contributions are in log-odds and summed back to the original feature (so the one-hot
columns 'state_Bihar', 'state_Assam'... become one 'state' contribution).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .features import original_feature


def contributions(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if hasattr(clf, "booster_"):
        contrib = clf.booster_.predict(Xt, pred_contrib=True)[:, :-1]  # last col = bias
    elif hasattr(clf, "coef_"):
        background = getattr(pipe, "background_mean_", np.zeros(Xt.shape[1]))
        contrib = (Xt - background) * clf.coef_[0]
    else:  # dummy model: no explanation
        contrib = np.zeros_like(Xt, dtype=float)
    c = pd.DataFrame(contrib, columns=names, index=X.index)
    return c.T.groupby([original_feature(n) for n in names]).sum().T


def top_reasons(pipe: Pipeline, X: pd.DataFrame, k: int = 5) -> list[list[dict]]:
    c = contributions(pipe, X)
    out = []
    for idx, row in c.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index[:k])
        out.append(
            [
                {
                    "feature": f,
                    "value": _jsonable(X.at[idx, f]),
                    "contribution": round(float(v), 4),
                    "direction": "raises risk" if v > 0 else "lowers risk",
                }
                for f, v in top.items()
            ]
        )
    return out


def global_importance(pipe: Pipeline, X: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per original feature."""
    return contributions(pipe, X).abs().mean().sort_values(ascending=False)


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v
