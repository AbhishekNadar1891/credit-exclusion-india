import numpy as np
import pandas as pd
import pytest

from credit_exclusion.io import normalize_id


def test_visit2_rows_are_dropped(built):
    _, _, blocks = built
    for name, df in blocks.items():
        assert (pd.to_numeric(df["visitno"]) == 1).all(), name


def test_one_row_per_household(built):
    df, _, blocks = built
    assert df["hhid"].is_unique
    assert len(df) == blocks["ids"]["hhid"].nunique()


def test_target_only_for_indebted(built, cfg):
    df, _, _ = built
    t = cfg.target["name"]
    assert df.loc[df["is_indebted"] == 0, t].isna().all()
    assert df.loc[df["is_indebted"] == 1, t].isin([0, 1]).all()


def test_target_matches_loan_table(built, cfg):
    """Recompute the informal share from the loan table and compare."""
    df, loans, _ = built
    g = loans.groupby("hhid")
    share = (loans["outstanding"] * loans["is_informal"]).groupby(loans["hhid"]).sum() / g[
        "outstanding"
    ].sum()
    merged = df.set_index("hhid").loc[share.index, "informal_share"]
    np.testing.assert_allclose(merged.to_numpy(), share.to_numpy())
    thr = cfg.target["informal_share_threshold"]
    expected = (share > thr).astype(float)
    np.testing.assert_array_equal(df.set_index("hhid").loc[share.index, cfg.target["name"]], expected)


def test_agency_split_follows_schedule(cfg):
    # Schedule 18.2 Block 12: scheme-of-lending is asked only for codes 01-08, 10-13 (institutional)
    assert cfg.formal_codes == {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}
    assert cfg.informal_codes == {9, 14, 15, 16, 17, 18, 19, 20}
    assert not cfg.formal_codes & cfg.informal_codes


def test_only_outstanding_loans_kept(built):
    _, loans, _ = built
    assert (loans["outstanding"] > 0).all()


def test_assets_non_negative_and_filled(built):
    df, _, _ = built
    for c in ["physical_assets", "financial_assets", "bank_deposits", "building_value"]:
        assert df[c].notna().all() and (df[c] >= 0).all(), c


def test_hh_type_is_sector_aware(built):
    df, _, _ = built
    assert df.loc[df["sector"] == "rural", "hh_type"].str.startswith("rural:").all()
    assert df.loc[df["sector"] == "urban", "hh_type"].str.startswith("urban:").all()


@pytest.mark.parametrize("raw, expected", [(7730211011.0, "7730211011"), ("0773 ", "0773"), (42, "42")])
def test_normalize_id(raw, expected):
    assert normalize_id(pd.Series([raw])).iat[0] == expected


def test_schema_rejects_duplicate_households(built, cfg):
    import pandera.errors

    from credit_exclusion.schemas import validate_households

    df, _, _ = built
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_households(pd.concat([df, df.head(1)]), cfg.target["name"])
