"""Data contracts (Pandera) checked after the joins, before anything is saved.

If MoSPI changes a column or a join silently duplicates households, the pipeline fails
here instead of training on garbage.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column


def household_schema(target: str) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "hhid": Column(str, unique=True, coerce=True),
            "fsu": Column(nullable=False, coerce=False),
            "sector": Column(str, Check.isin(["rural", "urban"])),
            "state": Column(str),
            "weight": Column(float, Check.gt(0)),
            "size": Column(float, Check.in_range(1, 60), nullable=True),
            "mpce_per_capita": Column(float, Check.ge(0), nullable=True),
            "total_outstanding": Column(float, Check.ge(0)),
            "informal_outstanding": Column(float, Check.ge(0)),
            "informal_share": Column(float, Check.in_range(0, 1), nullable=True),
            "is_indebted": Column(int, Check.isin([0, 1])),
            target: Column(float, Check.isin([0.0, 1.0]), nullable=True),
            "physical_assets": Column(float, Check.ge(0)),
            "financial_assets": Column(float, Check.ge(0)),
            "head_age": Column(float, Check.in_range(0, 120), nullable=True),
        },
        checks=[
            # target is defined exactly for indebted households
            Check(
                lambda d: d[target].notna().eq(d["is_indebted"].eq(1)).all(),
                error="target must be set iff household is indebted",
            ),
            Check(
                lambda d: (d["informal_outstanding"] <= d["total_outstanding"] + 1e-6).all(),
                error="informal debt cannot exceed total debt",
            ),
        ],
        strict=False,
        coerce=True,
    )


LOAN_SCHEMA = pa.DataFrameSchema(
    {
        "hhid": Column(str, coerce=True),
        "agency": Column(int, Check.isin(list(range(1, 21)))),
        "is_informal": Column(int, Check.isin([0, 1])),
        "outstanding": Column(float, Check.gt(0)),
        "interest_rate": Column(float, nullable=True),
        "weight": Column(float, Check.gt(0), nullable=True),
    },
    strict=False,
    coerce=True,
)


def validate_households(df: pd.DataFrame, target: str) -> pd.DataFrame:
    df["hhid"] = df["hhid"].astype(str)
    return household_schema(target).validate(df, lazy=True)


def validate_loans(df: pd.DataFrame) -> pd.DataFrame:
    df["hhid"] = df["hhid"].astype(str)
    return LOAN_SCHEMA.validate(df, lazy=True)
