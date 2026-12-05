from __future__ import annotations

import json

import joblib
import numpy as np
import pytest

from credit_exclusion.config import load_params, load_survey_config
from credit_exclusion.synthetic import generate, write

CONFIG = "configs/aidis_2019.yaml"


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    write(generate(n_households=800, seed=1), raw)
    c = load_survey_config(CONFIG)
    c.raw["raw_dir"] = str(raw)
    return c


@pytest.fixture(scope="session")
def built(cfg):
    from credit_exclusion.build_dataset import assemble
    from credit_exclusion.io import load_blocks
    from credit_exclusion.schemas import validate_households, validate_loans

    blocks = load_blocks(cfg)
    df, loans = assemble(cfg, blocks)
    return validate_households(df, cfg.target["name"]), validate_loans(loans), blocks


@pytest.fixture(scope="session")
def model_dir(built, cfg, tmp_path_factory):
    """Train a small LightGBM pipeline and save it like train.py does."""
    from credit_exclusion.features import FEATURES, model_frame
    from credit_exclusion.train import build_model, fit_model, group_split

    df, _, _ = built
    params = load_params()
    params["train"]["lightgbm"]["n_estimators"] = 50
    X, y = model_frame(df, cfg.target["name"])
    groups = df.loc[df["is_indebted"] == 1, "fsu"].to_numpy()
    tr, va = group_split(len(X), groups, 0.25, 0)
    pipe = fit_model(
        "lightgbm",
        build_model("lightgbm", params),
        X.iloc[tr],
        y.iloc[tr],
        np.ones(len(tr)),
        X.iloc[va],
        y.iloc[va],
        params,
    )
    d = tmp_path_factory.mktemp("models")
    joblib.dump(pipe, d / "model.joblib")
    meta = {
        "model": "lightgbm",
        "target": cfg.target["name"],
        "threshold": 0.3,
        "features": FEATURES,
        "test_metrics": {},
        "trained_at": "test",
        "data_fingerprint": "test",
        "survey_round": 77,
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d
