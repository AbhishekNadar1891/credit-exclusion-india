"""Raw AIDIS blocks -> one row per household (features + target) and a clean loan table.

Run:  python -m credit_exclusion.build_dataset --config configs/aidis_2019.yaml

Outputs (data/processed/):
  households{suffix}.parquet  one row per surveyed household
  loans{suffix}.parquet       one row per cash loan outstanding on the survey date
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, SurveyConfig, load_survey_config
from .io import load_blocks

log = logging.getLogger(__name__)

EDU_ORDINAL = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 8: 6, 10: 7, 11: 7, 12: 8}

# Coarser lender groups for the interest-rate ("informality premium") analysis.
LENDER_GROUP = {
    1: "bank",
    2: "bank",
    4: "bank",  # SCB, RRB, co-op bank
    3: "other formal",
    5: "other formal",
    6: "other formal",
    7: "other formal",
    8: "other formal",
    13: "other formal",
    10: "SHG/MFI/NBFC",
    11: "SHG/MFI/NBFC",
    12: "SHG/MFI/NBFC",
    15: "moneylender",
    16: "moneylender",
    18: "relatives/friends",
    # landlord (14), input supplier (17), chit fund (19), traders (20), other (9)
}


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# --------------------------------------------------------------------------- blocks


def build_ids(cfg: SurveyConfig, ids: pd.DataFrame) -> pd.DataFrame:
    k = cfg.keys
    cols = [k["household"], k["cluster"], k["sector"], k["state"], k["sub_round"], k["multiplier"]]
    cols = [c for c in cols if c in ids.columns]
    out = ids[cols].drop_duplicates(k["household"]).copy()
    out = _num(out, [k["sector"], k["state"], k["sub_round"], k["multiplier"]])
    out["weight"] = out[k["multiplier"]] / float(cfg.weight_divisor)
    bad = ~(out["weight"] > 0)
    if bad.any():  # e.g. 5 households in AIDIS 2019 carry MLT = 0: they represent nobody
        log.warning("dropping %d households with zero/missing multiplier", int(bad.sum()))
        out = out[~bad]
    out = out.rename(
        columns={
            k["cluster"]: "fsu",
            k["sector"]: "sector_code",
            k["state"]: "state_code",
            k["sub_round"]: "sub_round",
        }
    )
    out["sector"] = out["sector_code"].map({1: "rural", 2: "urban"})
    names = {int(c): n for c, n in cfg.state_names.items()}
    out["state"] = out["state_code"].map(names).fillna("state_" + out["state_code"].astype(str))
    return out.drop(columns=[k["multiplier"]])


def build_household(cfg: SurveyConfig, a: pd.DataFrame, b: pd.DataFrame, sector: pd.Series) -> pd.DataFrame:
    hh = cfg.keys["household"]
    m = cfg.household
    a = _num(a.copy(), [v for v in m.values() if v in a.columns])
    b = _num(b.copy(), [v for v in m.values() if v in b.columns])
    cols_a = [hh] + [
        m[x]
        for x in [
            "size",
            "religion",
            "social_group",
            "hh_type",
            "homestead_area",
            "land_owned",
            "land_leased_in",
            "land_otherwise",
            "land_leased_out",
            "operated_land",
            "area_operated",
            "pmjjby",
            "pmsby",
            "apy",
        ]
    ]
    cols_b = [hh, m["mpce_total"], m["durables_365d"]]
    df = a[cols_a].drop_duplicates(hh).merge(b[cols_b].drop_duplicates(hh), on=hh, how="left")
    df = df.rename(columns={v: k for k, v in m.items()})

    df = df.merge(sector.rename("sector").reset_index(), on=hh, how="left")
    rural = {int(k): v for k, v in cfg.hh_type_codes["rural"].items()}
    urban = {int(k): v for k, v in cfg.hh_type_codes["urban"].items()}
    df["hh_type"] = np.where(
        df["sector"] == "rural",
        "rural: " + df["hh_type"].map(rural).fillna("unknown"),
        "urban: " + df["hh_type"].map(urban).fillna("unknown"),
    )
    df = df.drop(columns=["sector"])

    land = [
        "land_owned",
        "land_leased_in",
        "land_otherwise",
        "land_leased_out",
        "homestead_area",
        "area_operated",
    ]
    df[land] = df[land].fillna(0).clip(lower=0)
    df["land_possessed"] = (
        df["land_owned"] + df["land_leased_in"] + df["land_otherwise"] - df["land_leased_out"]
    ).clip(lower=0)
    df["operated_land"] = (df["operated_land"] == 1).astype(int)
    for c in ["pmjjby", "pmsby", "apy"]:
        df[c] = df[c].fillna(0).clip(lower=0)
    df["govt_insurance_pension_members"] = df[["pmjjby", "pmsby", "apy"]].sum(axis=1)
    df["size"] = df["size"].where(df["size"] > 0)
    df["mpce_per_capita"] = df["mpce_total"] / df["size"]
    p = cfg.protected_attributes
    df["religion"] = df["religion"].map({int(k): v for k, v in p["religion"].items()})
    df["social_group"] = df["social_group"].map({int(k): v for k, v in p["social_group"].items()})
    return df


def build_members(cfg: SurveyConfig, members: pd.DataFrame) -> pd.DataFrame:
    hh = cfg.keys["household"]
    m = cfg.members
    d = _num(members.copy(), list(m.values()))
    d = d.rename(columns={v: k for k, v in m.items()})
    d["edu"] = d["education"].map(EDU_ORDINAL)
    d["adult"] = d["age"] >= 18
    d["has_bank"] = d["bank_account"].isin([1, 2, 3])
    d["uses_bank_mitra"] = d["bank_account"].isin([2, 3])
    for col in [
        "post_office",
        "nbfc_account",
        "shg_member",
        "noninst_deposit",
        "card",
        "card_used",
        "ewallet",
        "ewallet_used",
        "owns_land",
    ]:
        d[f"is_{col}"] = d[col] == 1

    g = d.groupby(hh)
    out = pd.DataFrame(
        {
            "n_members": g.size(),
            "n_adults": g["adult"].sum(),
            "n_children": g["age"].apply(lambda s: (s < 15).sum()),
            "n_elderly": g["age"].apply(lambda s: (s >= 60).sum()),
            "max_edu": g["edu"].max(),
            "any_bank_account": g["has_bank"].any().astype(int),
            "uses_bank_mitra": g["uses_bank_mitra"].any().astype(int),
            "any_post_office_account": g["is_post_office"].any().astype(int),
            "any_nbfc_account": g["is_nbfc_account"].any().astype(int),
            "any_shg_member": g["is_shg_member"].any().astype(int),
            "any_noninst_deposit": g["is_noninst_deposit"].any().astype(int),
            "any_card": g["is_card"].any().astype(int),
            "any_card_used": g["is_card_used"].any().astype(int),
            "any_ewallet": g["is_ewallet"].any().astype(int),
            "any_ewallet_used": g["is_ewallet_used"].any().astype(int),
            "n_land_owners": g["is_owns_land"].sum(),
        }
    )
    adults = d[d["adult"]]
    out["share_adults_banked"] = adults.groupby(hh)["has_bank"].mean()
    out["share_adults_female"] = adults.groupby(hh)["gender"].apply(lambda s: (s == 2).mean())

    head = d[d["relation"] == 1].drop_duplicates(hh).set_index(hh)
    out["head_female"] = (head["gender"] == 2).astype(int)
    out["head_age"] = head["age"]
    out["head_edu"] = head["edu"]
    return out


def _asset_total(df: pd.DataFrame, hh: str, spec: dict, name: str) -> pd.Series:
    """Household value of one asset block, read from the schedule's own total row.

    Households without a total row (shouldn't happen, but survey data...) fall back to the
    sum of their item rows, excluding any sub-total rows (serial >= the total code is
    ignored, and land sub-totals 96-98 are skipped)."""
    d = _num(df[[hh, spec["serial"], spec["value"]]].copy(), [spec["serial"], spec["value"]])
    d[spec["value"]] = d[spec["value"]].clip(lower=0)
    is_total = d[spec["serial"]] == spec["total"]
    totals = d[is_total].groupby(hh)[spec["value"]].sum(min_count=1)
    item_cap = 96 if spec["total"] == 99 else spec["total"]
    items = d[(d[spec["serial"]] < item_cap) & ~d[hh].isin(totals.index)]
    fallback = items.groupby(hh)[spec["value"]].sum(min_count=1)
    if len(fallback):
        log.info("%s: %d households without a total row, summed their items", name, len(fallback))
    return pd.concat([totals, fallback]).rename(name)


def build_assets(cfg: SurveyConfig, blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    hh = cfg.keys["household"]
    parts = [_asset_total(blocks[spec["block"]], hh, spec, name) for name, spec in cfg.assets.items()]
    f = cfg.fin_assets
    fin = _num(blocks["fin_assets"][[hh, f["item"], f["value"]]].copy(), [f["item"], f["value"]])
    fin[f["value"]] = fin[f["value"]].clip(lower=0)
    for name, items in f["items"].items():
        s = fin[fin[f["item"]].isin(items)].groupby(hh)[f["value"]].sum(min_count=1)
        parts.append(s.rename(name))
    return pd.concat(parts, axis=1)


def build_loans(cfg: SurveyConfig, loans: pd.DataFrame) -> pd.DataFrame:
    """Clean loan-level table (cash loans outstanding on the survey date)."""
    hh = cfg.keys["household"]
    c = cfg.loans
    d = _num(loans.copy(), list(c.values()))
    d = d.rename(columns={v: k for k, v in c.items()})
    keep = [hh] + list(c.keys())
    d = d[[col for col in keep if col in d.columns]]

    n0 = len(d)
    d = d[d["serial"] != cfg.loan_total_serial]  # drop the per-household TOTAL row
    log.info("loans: dropped %d total rows", n0 - len(d))
    n0 = len(d)
    d = d[d["outstanding"] > 0]
    log.info("loans: %d rows, %d with outstanding > 0", n0, len(d))

    known = cfg.formal_codes | cfg.informal_codes
    bad = ~d["agency"].isin(known)
    if bad.any():
        log.warning("loans: dropping %d rows with unknown agency code", int(bad.sum()))
    d = d[~bad].copy()

    d["agency"] = d["agency"].astype(int)
    # consistency: serials 51-98 are the non-institutional section of Block 12
    section_informal = d["serial"].between(51, 98)
    mismatch = (section_informal.astype(int) != d["agency"].isin(cfg.informal_codes).astype(int)).sum()
    log.info("loans: %d rows whose serial section disagrees with agency code", mismatch)
    d["agency_name"] = d["agency"].map({int(k): v for k, v in cfg.agency_codes.items()})
    d["is_informal"] = d["agency"].isin(cfg.informal_codes).astype(int)
    d["lender_group"] = d["agency"].map(LENDER_GROUP).fillna("other informal")
    d["purpose_name"] = d["purpose"].map({int(k): v for k, v in cfg.purpose_codes.items()})
    d["secured"] = (d["secured"] == 1).astype(int)
    # Interest: keep raw, flag implausible values for the premium analysis
    d["rate_valid"] = d["interest_rate"].between(0, 150).astype(int)
    return d.reset_index(drop=True)


def household_debt(cfg: SurveyConfig, loans: pd.DataFrame) -> pd.DataFrame:
    hh = cfg.keys["household"]
    g = loans.groupby(hh)
    out = pd.DataFrame(
        {
            "total_outstanding": g["outstanding"].sum(),
            "informal_outstanding": loans[loans["is_informal"] == 1].groupby(hh)["outstanding"].sum(),
            "n_active_loans": g.size(),
        }
    )
    out["informal_outstanding"] = out["informal_outstanding"].fillna(0)
    out["informal_share"] = out["informal_outstanding"] / out["total_outstanding"]
    return out


# --------------------------------------------------------------------------- assemble


def assemble(cfg: SurveyConfig, blocks: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    hh = cfg.keys["household"]
    ids = build_ids(cfg, blocks["ids"]).set_index(hh)
    household = build_household(cfg, blocks["hh_a"], blocks["hh_b"], ids["sector"]).set_index(hh)
    members = build_members(cfg, blocks["members"])
    assets = build_assets(cfg, blocks)
    loans = build_loans(cfg, blocks["loans"])
    debt = household_debt(cfg, loans)

    df = ids.join(household, how="left").join(members, how="left").join(assets, how="left")
    df = df.join(debt, how="left")

    # No row in an asset block means the household reported none of that asset.
    asset_cols = list(assets.columns)
    df[asset_cols] = df[asset_cols].fillna(0)
    df["physical_assets"] = df[[c for c in asset_cols if c.endswith("_value")]].sum(axis=1)
    fin_cols = [c for c in cfg.fin_assets["items"] if c not in ("life_policies_count", "life_sum_assured")]
    df["financial_assets"] = df[fin_cols].sum(axis=1)
    df["formal_savings"] = df[["bank_deposits", "post_office_small_savings", "pf_pension"]].sum(axis=1)
    df["total_assets"] = df["physical_assets"] + df["financial_assets"]

    df[["total_outstanding", "informal_outstanding", "n_active_loans"]] = df[
        ["total_outstanding", "informal_outstanding", "n_active_loans"]
    ].fillna(0)
    df["is_indebted"] = (df["total_outstanding"] > 0).astype(int)
    thr = cfg.target["informal_share_threshold"]
    df[cfg.target["name"]] = np.where(
        df["is_indebted"] == 1, (df["informal_share"] > thr).astype(float), np.nan
    )

    df = df.reset_index().rename(columns={hh: "hhid"})
    loans = loans.rename(columns={hh: "hhid"})
    loans = loans[loans["hhid"].isin(df["hhid"])].merge(
        df[["hhid", "state", "sector", "weight", "mpce_per_capita", "fsu"]], on="hhid", how="left"
    )
    return df, loans


def summarize(df: pd.DataFrame, loans: pd.DataFrame, target: str) -> str:
    ind = df[df["is_indebted"] == 1]
    w = ind["weight"]
    lines = [
        f"households surveyed: {len(df):,}",
        f"weighted household total: {df['weight'].sum():,.0f}  (sanity check: India ~26-30 crore)",
        f"indebted (cash loan outstanding): {len(ind):,} "
        f"({np.average(df['is_indebted'], weights=df['weight']):.1%} weighted)",
        f"{target} among indebted: {ind[target].mean():.1%} unweighted, "
        f"{np.average(ind[target], weights=w):.1%} weighted",
        f"active loans: {len(loans):,}  (informal: {loans['is_informal'].mean():.1%})",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/aidis_2019.yaml")
    ap.add_argument("--raw-dir", help="override raw_dir from the config")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--suffix", default="", help="e.g. _reference for the drift baseline")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_survey_config(args.config)
    if args.raw_dir:
        cfg.raw["raw_dir"] = args.raw_dir
    blocks = load_blocks(cfg)
    df, loans = assemble(cfg, blocks)

    from .schemas import validate_households, validate_loans

    df = validate_households(df, cfg.target["name"])
    loans = validate_loans(loans)

    out = Path(args.out_dir)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"households{args.suffix}.parquet", index=False)
    loans.to_parquet(out / f"loans{args.suffix}.parquet", index=False)
    print(summarize(df, loans, cfg.target["name"]))


if __name__ == "__main__":
    main()
