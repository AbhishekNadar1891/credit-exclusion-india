# Walkthrough: how to read this project (and defend it in interviews)

Read the files in this order. Each step says what to look for and what you should be able
to explain without notes.

## 1. `configs/aidis_2019.yaml` — the codebook (15 min)

Everything survey-specific lives here: which column means what, the credit agency codes,
the target rule. The code reads names from here, so supporting the 2013 round means adding
a second YAML, not rewriting code.

Know cold:
- Institutional = codes 01–08, 10–13; non-institutional = 09, 14–20. Source: Schedule 18.2,
  Block 12 is printed in two sections ("A. institutional", "B. non-institutional").
- Target: indebted household with > 50% of outstanding cash debt from non-institutional lenders.
- Why the target is defined only for indebted households: a household with no debt isn't
  "formally served" or "informally served" — it's a different question (credit demand).

## 2. `io.py` + `build_dataset.py` — the messy part (45 min)

Run it and watch the log: `make synthetic && python -m credit_exclusion.build_dataset --raw-dir data/raw/synthetic_2019`

Things to understand:
- **Signature columns:** each raw file is identified by a column only its block has
  (`b12q5` → loans). Visit-2 copies of the same blocks are dropped by `visitno == 1`.
- **Granularity:** members (one row per person), land/buildings/vehicles (one row per item),
  loans (one row per loan) are all aggregated to one row per household, then joined on `hhid`.
- **Missing ≠ unknown for assets:** no row in the buildings block means "owns no building",
  so asset NaNs become 0. For things like head age, NaN stays NaN and is imputed later.
- **Household type is coded differently in rural vs urban** (rural code 3 = regular wage,
  urban code 2 = regular wage) — decoded with the sector, not one mapping.
- **Ids:** `hhid` can arrive as int, float or string depending on file format;
  `normalize_id` makes the join safe.
- **Loans kept:** only those with outstanding > 0 on the survey date.

## 3. `schemas.py` — data contracts (10 min)

Pandera checks after the joins: unique households, positive weights, shares within 0–1,
"target exists iff indebted", "informal debt ≤ total debt". A bad join (duplicated
households) fails the pipeline loudly — there's a test proving it.

## 4. `features.py` + `train.py` — modelling (45 min)

- **Leakage:** no loan-derived feature. There's a test listing banned columns.
- **Protected attributes** (religion, social group) are excluded from X; used only in the audit.
- **Grouped split by FSU** (village/urban block): the single most important modelling
  decision. Be ready to explain *why* random splitting inflates scores here.
- **Three models:** dummy (the floor), logistic regression (the honest baseline), LightGBM.
  The serving model must beat logistic on PR-AUC or logistic is served. On synthetic data
  logistic wins — that's fine and a good interview story ("I didn't assume boosting wins").
- **Threshold** is chosen on the validation set (max F1), never on test.
- **Metrics:** PR-AUC (class imbalance), Brier (calibration), plus survey-weighted versions.

## 5. `explain.py` + `evaluate.py` — trust (20 min)

- SHAP values: LightGBM's `pred_contrib` (exact TreeSHAP); for logistic, coef × (x − training mean).
  One-hot columns are summed back to the original feature ("state", not "state_Bihar").
- Fairness audit: TPR / FPR by social group, religion, sector, female head.
- Calibration by decile.

## 6. `insights.py` — the business answer (20 min)

- Weighted shares by state / sector / household type (cells with < 50 indebted households hidden).
- **Informality premium:** WLS of interest rate on lender group (bank = reference), controlling
  for purpose, tenure, security, loan size, consumption quintile, sector and state; standard
  errors clustered by FSU; interest-free loans excluded; rates winsorised at the 99th pct.
- Why lender *groups* and not just formal vs informal: relatives often lend interest-free and
  moneylenders charge a lot — lumping them together hides both.

## 7. `drift.py` + `retrain.py` — MLOps loop (20 min)

`make drift-demo` trains on "2013", checks drift against "2019", retrains, compares, promotes.
- PSI per feature: < 0.1 stable, 0.1–0.25 moderate, > 0.25 alert.
- Promotion uses **Brier**, because in the demo the old model still ranks well (PR-AUC 0.65 vs
  0.64) but predicts 38% when the true rate is 21%. That's the clearest example of why
  calibration matters after drift.
- The old model is archived; if the challenger loses it's restored (rollback).

## 8. `api/`, `dashboard/`, `docker/`, `.github/` — shipping (20 min)

- API request schema is generated from the training feature list, unknown fields are
  rejected (typo → 422), missing fields are imputed exactly as in training.
- Dashboard only reads `reports/` (aggregates) → safe to host publicly.
- CI: lint → tests → full pipeline on synthetic data → Docker build → container smoke test
  → push to GHCR on `main`.

## Likely interview questions

1. *Why not a random train/test split?* → FSU clustering, shared local credit markets.
2. *How did you handle survey weights?* → MLT/100 as household weight; all population
   numbers weighted; models trained unweighted by default, weighted training as an experiment.
3. *How do you know the target is right?* → Codes from the questionnaire; test recomputes the
   informal share from the loan table and checks it matches.
4. *What's the difference between your classifier and your regression?* → Classifier predicts
   who is informal-dependent (targeting); regression estimates the price gap (cost of exclusion).
   The regression is descriptive, not causal — selection into lenders isn't random.
5. *What would you do with 2023 data?* → New config, `retrain.py` decides whether to promote.
6. *Why is logistic regression competitive?* → Relationships are mostly monotone (more assets,
   bank access → less informal); boosting adds most when interactions matter.

## Things to fill in once the real data is in

- Weighted household total check (`weight_divisor`).
- State codes vs the README that comes with the data.
- Real results in the main README (headline numbers, top drivers, premium table, fairness).
- 2013 config for the real drift story.
