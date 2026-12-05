"""Feature lists and the preprocessing pipeline shared by training and serving.

Leakage rule: nothing derived from the household's loans (amounts, lenders, interest,
purposes) is a feature — those describe the outcome. Protected attributes (religion,
social group) are excluded from the model and only used in the fairness audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MONEY_FEATURES = [
    "mpce_per_capita",
    "durables_365d",
    "physical_assets",
    "financial_assets",
    "formal_savings",
    "cash",
    "bank_deposits",
    "post_office_small_savings",
    "coop_shg_deposits",
    "other_savings",
    "pf_pension",
    "life_sum_assured",
    "receivables",
    "gold",
    "land_rural_value",
    "land_urban_value",
    "building_value",
    "transport_value",
    "agri_machinery_value",
    "nonfarm_equip_value",
]

NUMERIC_FEATURES = [
    "size",
    "n_adults",
    "n_children",
    "n_elderly",
    "head_age",
    "head_edu",
    "head_female",
    "max_edu",
    "share_adults_banked",
    "share_adults_female",
    "any_bank_account",
    "uses_bank_mitra",
    "any_post_office_account",
    "any_nbfc_account",
    "any_shg_member",
    "any_noninst_deposit",
    "any_card",
    "any_card_used",
    "any_ewallet",
    "any_ewallet_used",
    "n_land_owners",
    "land_possessed",
    "area_operated",
    "operated_land",
    "homestead_area",
    "govt_insurance_pension_members",
    "life_policies_count",
]

CATEGORICAL_FEATURES = ["state", "sector", "hh_type"]

FEATURES = MONEY_FEATURES + NUMERIC_FEATURES + CATEGORICAL_FEATURES
PROTECTED = ["religion", "social_group"]


def model_frame(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Indebted households only; X with the model features and y as int."""
    d = df[df["is_indebted"] == 1]
    return to_features(d), d[target].astype(int)


def to_features(d: pd.DataFrame) -> pd.DataFrame:
    """Select model columns with stable dtypes (floats for numbers, str for categories).
    Used identically in training and in the API, so serving can't drift from training."""
    X = d.reindex(columns=FEATURES).copy()
    num = MONEY_FEATURES + NUMERIC_FEATURES
    X[num] = X[num].apply(pd.to_numeric, errors="coerce").astype(float)
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    return X


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    money = [
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
    ]
    num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        money.append(("scale", StandardScaler()))
        num.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("money", Pipeline(money), MONEY_FEATURES),
            ("num", Pipeline(num), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def original_feature(transformed_name: str) -> str:
    """Map a transformed column (e.g. 'state_Bihar') back to its source feature."""
    for c in CATEGORICAL_FEATURES:
        if transformed_name.startswith(c + "_"):
            return c
    return transformed_name
