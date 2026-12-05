"""Synthetic raw files with the exact AIDIS 2019 layout (column names, codes, one file per
block, Visit-1 and Visit-2 rows mixed in).

Used for: unit tests, CI, and running the whole pipeline before the real data arrives.
The numbers are made up — relationships are planted so the model has something to find,
but nothing here should be read as a finding about India.

    python -m credit_exclusion.synthetic --out data/raw/synthetic_2019
    python -m credit_exclusion.synthetic --out data/raw/synthetic_2013 --shift 1.0 --seed 13
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STATES = [3, 6, 8, 9, 10, 18, 19, 20, 21, 22, 23, 24, 27, 28, 29, 32, 33, 36]


def _common(ids: pd.DataFrame, visit: int = 1) -> pd.DataFrame:
    c = ids[["HHID", "FSU_Slno", "Sector", "State", "SubRound", "NSC", "MLT"]].copy()
    c.insert(3, "Round", 77)
    c["visitNo"] = visit
    return c


def generate(n_households: int = 6000, seed: int = 7, shift: float = 0.0) -> dict[str, pd.DataFrame]:
    """shift=0 -> '2019-like'; shift=1 -> '2013-like' (less banked, more informal credit)."""
    rng = np.random.default_rng(seed)
    n_fsu = n_households // 8
    fsu_state = rng.choice(STATES, n_fsu)
    fsu_sector = rng.choice([1, 2], n_fsu, p=[0.62, 0.38])
    state_effect = {s: rng.normal(0, 0.6) for s in STATES}
    fsu_effect = rng.normal(0, 0.4, n_fsu)

    fsu = rng.integers(0, n_fsu, n_households)
    hh = pd.DataFrame(
        {
            "HHID": [f"77{fsu_state[f]:02d}{f:05d}{i:04d}" for i, f in enumerate(fsu)],
            "FSU_Slno": 10000 + fsu,
            "Sector": fsu_sector[fsu],
            "State": fsu_state[fsu],
            "SubRound": rng.integers(1, 5, n_households),
            "NSC": 2,
            "MLT": rng.lognormal(np.log(450_000), 0.5, n_households).round(),
        }
    )
    rural = hh["Sector"].to_numpy() == 1
    st = hh["State"].map(state_effect).to_numpy() + fsu_effect[fsu]

    # latent wealth & household structure
    wealth = rng.normal(0, 1, n_households) + 0.5 * (~rural) + 0.3 * st - 0.3 * shift
    size = np.clip(rng.poisson(4.3, n_households), 1, 15)
    hh_type_r = rng.choice([1, 2, 3, 4, 5, 9], n_households, p=[0.36, 0.15, 0.12, 0.13, 0.14, 0.10])
    hh_type_u = rng.choice([1, 2, 3, 9], n_households, p=[0.33, 0.42, 0.12, 0.13])
    hh_type = np.where(rural, hh_type_r, hh_type_u)
    casual = np.where(rural, np.isin(hh_type, [4, 5]), hh_type == 3)
    wealth -= 0.6 * casual
    social = rng.choice([1, 2, 3, 9], n_households, p=[0.1, 0.2, 0.43, 0.27])
    religion = rng.choice([1, 2, 3, 4, 9], n_households, p=[0.8, 0.13, 0.03, 0.02, 0.02])

    blocks: dict[str, pd.DataFrame] = {}

    # Level 01 ids (+ Visit 2 duplicate rows to test the visit filter)
    l01 = _common(hh)
    l01["Informant_Slno"] = 1
    l01["Resp_Code"] = rng.choice([1, 2, 3], n_households, p=[0.7, 0.25, 0.05])
    l01_v2 = l01.sample(frac=0.9, random_state=seed).assign(visitNo=2)
    blocks["Visit1  Level - 01 (Blocks 1 and 2) - Identification"] = l01
    blocks["Visit2 _Level_01_Blocks_1_and_2"] = l01_v2

    # Level 02 members
    rows = []
    edu_p = np.array([0.22, 0.1, 0.14, 0.15, 0.13, 0.11, 0.02, 0.02, 0.01, 0.07, 0.03])
    edu_codes = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]
    for i in range(n_households):
        bank_p = 1 / (1 + np.exp(-(0.4 + 1.3 * wealth[i] - 1.6 * shift)))
        card_p = 1 / (1 + np.exp(-(-1.5 + 1.2 * wealth[i] - 1.5 * shift)))
        for j in range(size[i]):
            age = int(rng.integers(30, 75)) if j == 0 else int(rng.integers(0, 80))
            gender = (1 if rng.random() < 0.88 else 2) if j == 0 else int(rng.choice([1, 2]))
            e_shift = np.clip(np.round(wealth[i] * 1.5), -3, 3).astype(int)
            edu = edu_codes[int(np.clip(rng.choice(len(edu_codes), p=edu_p) + e_shift, 0, 10))]
            adult = age >= 18
            banked = rng.random() < bank_p
            rows.append(
                {
                    "HHID": hh["HHID"].iat[i],
                    "b3q1": j + 1,
                    "b3q3": 1 if j == 0 else int(rng.choice([2, 3, 5, 6, 7, 8])),
                    "b3q4": gender,
                    "b3q5": age,
                    "b3q6": edu if age >= 6 else np.nan,
                    "b3q7": int(rng.choice([1, 2, 3])) if banked else 4,
                    "b3q8": 1 if rng.random() < 0.12 else 2,
                    "b3q9": 1 if rng.random() < 0.02 else 2,
                    "b3q10": 1 if (adult and rng.random() < 0.08 + 0.1 * rural[i]) else 2,
                    "b3q11": 1 if rng.random() < 0.03 else 2,
                    "b3q12": 1 if (j == 0 and rng.random() < 0.6) else 2,
                    "b3q13": 2,
                    "b3q14": (1 if rng.random() < card_p else 2) if adult else np.nan,
                    "b3q15": np.nan,
                    "b3q16": (1 if rng.random() < card_p * 0.8 else 2) if adult else np.nan,
                    "b3q17": np.nan,
                }
            )
    mem = pd.DataFrame(rows)
    mem["b3q15"] = np.where(mem["b3q14"] == 1, rng.choice([1, 2], len(mem), p=[0.8, 0.2]), np.nan)
    mem["b3q17"] = np.where(mem["b3q16"] == 1, rng.choice([1, 2], len(mem), p=[0.7, 0.3]), np.nan)
    blocks["Visit1  Level - 02 (Block 3) - Demographic"] = _common(hh).merge(mem, on="HHID")

    # Level 03 / 04 household characteristics
    land = np.where(
        rural, rng.gamma(1.2, 1.1, n_households) * np.exp(0.3 * wealth), rng.gamma(0.3, 0.2, n_households)
    )
    l03 = _common(hh).assign(
        b4q1=size,
        b4q2=religion,
        b4q3=social,
        b4q4=hh_type,
        b4q5=np.round(rng.gamma(1, 0.05, n_households), 2),
        b4q6dot1=np.round(land, 2),
        b4q6dot2=np.round(rng.gamma(0.3, 0.5, n_households) * rural, 2),
        b4q6dot3=0.0,
        b4q6dot4=np.round(rng.gamma(0.2, 0.3, n_households) * rural, 2),
        b4q7=np.where(rural & (land > 0.2), 1, 2),
        b4q8dot1=np.round(land * rural, 2),
        b4q8dot2=0.0,
        b4q9dot1=rng.binomial(2, 0.15, n_households),
        b4q9dot2=rng.binomial(2, 0.2, n_households),
        b4q9dot3=rng.binomial(1, 0.05, n_households),
    )
    mpce = np.exp(np.log(2400) + 0.35 * wealth + 0.25 * (~rural) + rng.normal(0, 0.25, n_households)) * (
        1 - 0.35 * shift
    )
    total = np.round(mpce * size)
    l04 = _common(hh).assign(
        b4q10dot1=np.round(total * 0.85),
        b4q10dot2=np.round(total * 0.1 * rural),
        b4q10dot3=np.round(total * 0.02),
        b4q10dot4=np.round(total * 1.2),
        b4q10dot5=total,
    )
    blocks["Visit1  Level - 03 (Block 4) - Household characteristics"] = l03
    blocks["Visit1  Level - 04 (Block 4) - Household characteristics"] = l04

    # Asset blocks: one row per item, only for households that own it
    def item_block(prob, value_scale, value_col, extra_cols, name, serial_col, total_code):
        own = rng.random(n_households) < prob
        idx = np.where(own)[0]
        k = rng.integers(1, 3, len(idx))
        rep = np.repeat(idx, k)
        df = _common(hh).iloc[rep].reset_index(drop=True)
        df[serial_col] = np.concatenate([np.arange(1, x + 1) for x in k]) if len(k) else []
        for c, v in extra_cols.items():
            df[c] = v(len(df))
        df[value_col] = np.round(
            np.exp(np.log(value_scale) + 0.8 * wealth[rep] + rng.normal(0, 0.6, len(rep)))
        )
        # like the real files: one extra TOTAL row per household (serial = total code)
        tot = df.groupby("HHID", as_index=False)[value_col].sum()
        tot = _common(hh).merge(tot, on="HHID")
        tot[serial_col] = total_code
        blocks[name] = pd.concat([df, tot], ignore_index=True)

    item_block(
        0.55 * rural.mean() + 0.1,
        400_000,
        "b5pt1q5",
        {"b5pt1q3": lambda n: rng.integers(1, 4, n), "b5pt1q4": lambda n: np.round(rng.gamma(1, 1, n), 2)},
        "Visit1  Level - 05 (Block 5pt1) - RURAL LAND",
        "b5pt1q1",
        99,
    )
    item_block(
        0.2,
        900_000,
        "b5pt2q5",
        {
            "b5pt2q3": lambda n: rng.integers(1, 4, n),
            "b5pt2q4": lambda n: np.round(rng.gamma(0.5, 0.1, n), 2),
        },
        "Visit1  Level - 06 (Block 5_2) -URBAN LAND",
        "b5pt2q1",
        99,
    )
    item_block(
        0.9,
        600_000,
        "b6q5",
        {"b6q4": lambda n: np.round(rng.gamma(2, 30, n), 2)},
        "Visit1  Level - 07 (Block 6) - Buildings",
        "b6q3",
        10,
    )
    item_block(
        0.6,
        40_000,
        "b8q4",
        {"b8q3": lambda n: rng.integers(1, 3, n), "b8q5": lambda n: rng.integers(1, 3, n)},
        "Visit1  Level - 09 (Block 8) - Transport equipment",
        "b8q2",
        8,
    )
    item_block(
        0.35,
        15_000,
        "b9q4",
        {"b9q3": lambda n: rng.integers(1, 4, n)},
        "Visit1  Level - 10 (Block 9) - Agricultural machinery",
        "b9q2",
        13,
    )
    item_block(
        0.12, 50_000, "b10q3", {}, "Visit1  Level - 11 (Block 10) - Non-farm business equipment", "b10q2", 20
    )

    # Block 11a financial assets: items 1..21
    fa = []
    banked_hh = mem.groupby("HHID")["b3q7"].apply(lambda s: (s < 4).any()).reindex(hh["HHID"]).to_numpy()
    for i in range(n_households):
        items = {1: 3000 * np.exp(0.5 * wealth[i])}
        if banked_hh[i]:
            items[3] = 20_000 * np.exp(wealth[i] + rng.normal(0, 0.8))
            if rng.random() < 0.2 + 0.2 * (wealth[i] > 0.5):
                items[4] = 80_000 * np.exp(wealth[i])
        if rng.random() < 0.1:
            items[5] = 15_000
        if rng.random() < 0.15 + 0.2 * (hh_type[i] == (3 if rural[i] else 2)):
            items[10] = 120_000 * np.exp(0.5 * wealth[i])
        if rng.random() < 0.3:
            items[12] = rng.integers(1, 4)
            items[13] = 200_000
        if rng.random() < 0.8:
            items[20] = 60_000 * np.exp(0.7 * wealth[i])
        items[19] = sum(v for k, v in items.items() if k <= 18 and k not in (12, 13))
        for k, v in items.items():
            fa.append(
                {
                    "HHID": hh["HHID"].iat[i],
                    "b11aq1": k,
                    "b11aq3": round(float(v)),
                    "b11aq4": 0,
                    "b11aq5": 0,
                    "b11aq6": round(float(v)),
                }
            )
    blocks["Visit1  Level - 12 (Block 11a) - Financial assets"] = _common(hh).merge(
        pd.DataFrame(fa), on="HHID"
    )

    # Block 12 cash loans (planted relationships)
    any_card = mem.groupby("HHID")["b3q14"].apply(lambda s: (s == 1).any()).reindex(hh["HHID"]).to_numpy()
    shg = mem.groupby("HHID")["b3q10"].apply(lambda s: (s == 1).any()).reindex(hh["HHID"]).to_numpy()
    indebted = rng.random(n_households) < np.clip(0.30 + 0.12 * rural + 0.1 * casual + 0.05 * shift, 0, 0.9)
    logit_inf = (
        -0.6
        - 0.9 * wealth
        - 1.1 * banked_hh
        - 0.5 * any_card
        - 0.7 * shg
        + 0.7 * casual
        + 0.3 * rural
        - 0.5 * st
        + 1.2 * shift
    )
    p_inf = 1 / (1 + np.exp(-logit_inf))
    loans = []
    for i in np.where(indebted)[0]:
        for s in range(int(rng.integers(1, 4))):
            informal = rng.random() < p_inf[i]
            if informal:
                agency = int(
                    rng.choice(
                        [18, 16, 15, 14, 17, 19, 20, 9], p=[0.45, 0.2, 0.15, 0.05, 0.05, 0.04, 0.04, 0.02]
                    )
                )
            else:
                agency = int(
                    rng.choice(
                        [1, 2, 4, 3, 10, 11, 12, 7, 8],
                        p=[0.45, 0.12, 0.1, 0.08, 0.12, 0.07, 0.02, 0.02, 0.02],
                    )
                )
            base = {
                1: 10,
                2: 11,
                4: 11,
                3: 12,
                7: 6,
                8: 12,
                10: 22,
                11: 18,
                12: 24,
                14: 30,
                15: 36,
                16: 40,
                17: 24,
                19: 18,
                20: 28,
                9: 20,
                18: 12,
            }[agency]
            free = agency == 18 and rng.random() < 0.6
            rate = 0.0 if free else max(0.0, base + rng.normal(0, 4) - 1.5 * wealth[i])
            amount = round(
                float(
                    np.exp(np.log(60_000) + 0.7 * wealth[i] + rng.normal(0, 0.8))
                    * (2.0 if agency in (1, 2, 4) else 1.0)
                )
            )
            repaid_all = rng.random() < 0.12
            out = 0 if repaid_all else round(amount * rng.uniform(0.2, 1.1))
            loans.append(
                {
                    "HHID": hh["HHID"].iat[i],
                    "b12q1": (s + 1) if not informal else 51 + s,
                    "b12q2": int(rng.integers(2010, 2020)),
                    "b12q3": int(rng.choice([1, 2])),
                    "b12q4": amount,
                    "b12q5": f"{agency:02d}",
                    "b12q6": int(rng.choice([1, 7, 8, 9])) if not informal else np.nan,
                    "b12q7": int(rng.choice([1, 2, 3])),
                    "b12q8": 1 if free else int(rng.choice([2, 3], p=[0.7, 0.3])),
                    "b12q9": round(rate, 2),
                    "b12q10": int(rng.choice([1, 2, 3, 4, 6, 8, 10, 11, 12, 9])),
                    "b12q11": 1 if (agency in (1, 2, 4) and rng.random() < 0.7) else 2,
                    "b12q12": round(amount * rng.uniform(0, 0.3)),
                    "b12q13": 0,
                    "b12q14": out,
                    "b12q15": out,
                }
            )
    ln = pd.DataFrame(loans)
    # like the real files: a serial-99 TOTAL row per indebted household
    tot = ln.groupby("HHID", as_index=False)[["b12q4", "b12q12", "b12q13", "b12q14", "b12q15"]].sum()
    tot["b12q1"] = 99
    ln = _common(hh).merge(pd.concat([ln, tot], ignore_index=True), on="HHID")
    blocks["Visit1_Level_14_Block_12"] = ln
    blocks["Visit2  Level - 14 (Block 12)"] = ln.sample(frac=0.5, random_state=seed).assign(visitNo=2)
    return blocks


def write(blocks: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in blocks.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/raw/synthetic_2019")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shift", type=float, default=0.0)
    a = ap.parse_args(argv)
    write(generate(a.n, a.seed, a.shift), Path(a.out))
    print(f"wrote synthetic AIDIS-layout files to {a.out}")


if __name__ == "__main__":
    main()
