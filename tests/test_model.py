import joblib
import numpy as np
import pandas as pd

from credit_exclusion.drift import psi_categorical, psi_numeric
from credit_exclusion.explain import contributions
from credit_exclusion.features import FEATURES, PROTECTED, model_frame, to_features
from credit_exclusion.train import group_split


def test_no_leakage_or_protected_features():
    banned = {
        "total_outstanding",
        "informal_outstanding",
        "informal_share",
        "n_active_loans",
        "informal_dependent",
        "is_indebted",
    } | set(PROTECTED)
    assert not banned & set(FEATURES)


def test_group_split_keeps_villages_together(built):
    df, _, _ = built
    groups = df["fsu"].to_numpy()
    tr, te = group_split(len(df), groups, 0.2, 0)
    assert not set(groups[tr]) & set(groups[te])


def test_model_frame_types(built, cfg):
    df, _, _ = built
    X, y = model_frame(df, cfg.target["name"])
    assert list(X.columns) == FEATURES
    assert set(y.unique()) <= {0, 1}
    assert X["state"].map(type).eq(str).all()


def test_shap_values_add_up(built, model_dir):
    """TreeSHAP contributions + bias must equal the model's raw log-odds."""
    df, _, _ = built
    pipe = joblib.load(model_dir / "model.joblib")
    X = to_features(df[df["is_indebted"] == 1].head(50))
    c = contributions(pipe, X)
    raw = pipe.named_steps["clf"].booster_.predict(pipe.named_steps["prep"].transform(X), raw_score=True)
    bias = pipe.named_steps["clf"].booster_.predict(pipe.named_steps["prep"].transform(X), pred_contrib=True)[
        :, -1
    ]
    np.testing.assert_allclose(c.sum(axis=1).to_numpy() + bias, raw, rtol=1e-5, atol=1e-6)
    assert "state" in c.columns and not any(col.startswith("state_") for col in c.columns)


def test_psi():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi_numeric(a, pd.Series(rng.normal(1, 1, 5000))) > 0.25
    assert psi_categorical(pd.Series(list("aab") * 100), pd.Series(list("aab") * 100)) < 1e-6
