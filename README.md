# Who gets left out of formal credit in India?

A credit-exclusion model on **NSS All India Debt & Investment Survey (AIDIS) 2019** household
microdata (NSS 77th round, ~116K households), built as a production-style ML system:
versioned data pipeline, validated joins, tracked experiments, explainable scoring API,
drift monitoring with automated retraining, CI/CD and a public dashboard.

> **Status:** the pipeline, tests and MLOps loop run end-to-end on *synthetic* files that
> copy the exact AIDIS 2019 layout (column names, codes, one file per block). Results on
> the real survey go here once the microdata is processed — see [Getting the data](#getting-the-data).

## The questions

1. **Who depends on informal credit?** Among indebted households, which ones owe most of
   their debt to moneylenders, landlords, traders or relatives instead of banks, SHGs or
   other institutions — and what drives it? *(classifier + SHAP explanations)*
2. **What does informality cost?** How many percentage points more interest do households
   pay informal lenders than banks for comparable loans? *(survey-weighted regression)*
3. **Where should a lender look?** Which states / household types hold the most
   underserved borrowers? *(weighted population estimates)*

**Target:** `informal_dependent = 1` if more than 50% of a household's outstanding cash debt
is owed to non-institutional agencies (Schedule 18.2, Block 12 codes 09, 14–20).

## Architecture

```mermaid
flowchart LR
    A[AIDIS raw files<br/>15+ blocks, Visit 1/2] -->|io.py: detect block<br/>by signature column| B[build_dataset.py<br/>joins, aggregation, target]
    B -->|schemas.py<br/>Pandera contracts| C[(households.parquet<br/>loans.parquet)]
    C --> D[train.py<br/>dummy / logistic / LightGBM<br/>FSU-grouped split]
    D -->|params, metrics, model| M[(MLflow<br/>local or DagsHub)]
    D --> E[models/model.joblib]
    C --> I[insights.py<br/>weighted rates,<br/>informality premium]
    E --> V[evaluate.py<br/>SHAP, fairness, calibration]
    E --> API[FastAPI /predict<br/>prob + top reasons]
    I --> DASH[Streamlit dashboard<br/>aggregates only]
    C2[(next survey round)] --> DR[drift.py<br/>PSI per feature]
    E --> DR
    DR -->|alert| RT[retrain.py<br/>champion vs challenger<br/>promote / roll back]
    RT --> E
```

DVC tracks `build → train → evaluate → insights` (`dvc repro` reruns only what changed);
GitHub Actions lints, tests, runs the whole pipeline on synthetic data, builds the API
image and smoke-tests it.

## Design decisions (the interesting part)

| Decision | Why |
|---|---|
| **Split by FSU (village/urban block), not randomly** | Households in the same village share a local credit market (same moneylender, same bank branch). A random split leaks that into the test set and inflates scores. |
| **No loan-derived features** | Loan amounts, lenders, rates and purposes describe the outcome. Only household characteristics, assets and financial-access variables go in. |
| **Religion and social group excluded from the model** | Used only in a fairness audit (TPR/FPR by group), because correlated features can still act as proxies. |
| **Survey weights (`MLT`) everywhere a population number is reported** | Unweighted NSS shares are not estimates for India. Metrics are reported both ways. |
| **Promotion by Brier score, not PR-AUC** | After drift a model can still *rank* households well while its probabilities are badly off (e.g. predicting 38% when the rate fell to 21%). Calibrated probabilities are what a lender or policymaker uses. |
| **Blocks found by signature column, not file name** | MoSPI's file names are long and inconsistent across rounds; the loader identifies each block by a column only it has and filters Visit-2 rows. |
| **Agency split taken from the questionnaire** | Schedule 18.2 itself splits Block 12 into "A. institutional" and "B. non-institutional", and asks the lending-scheme question only for codes 01–08 and 10–13. |
| **Own TreeSHAP / linear SHAP at serving time** | LightGBM's `pred_contrib` gives exact SHAP values without the `shap` package, keeping the API image small. Tested: contributions + bias = raw log-odds. |
| **Raw microdata never leaves the machine** | Not in Git, not in Docker images, not on the dashboard (which reads aggregates only). |

## Project layout

```
configs/aidis_2019.yaml      codebook: block signatures, column names, code lists, target rule
params.yaml                  pipeline parameters (split, models, drift thresholds)
dvc.yaml                     pipeline stages
src/credit_exclusion/
  io.py                      read csv/dta/sav/parquet; find blocks; drop Visit 2
  build_dataset.py           joins -> one row per household + clean loan table
  schemas.py                 Pandera data contracts
  features.py                feature lists + sklearn preprocessing (shared with the API)
  train.py                   baselines + LightGBM, MLflow logging, model export
  explain.py                 per-household SHAP reasons
  evaluate.py                importance, fairness audit, calibration
  insights.py                weighted exclusion rates, informality premium regression
  drift.py                   PSI drift report (json + html)
  retrain.py                 drift -> retrain -> champion/challenger -> promote/roll back
  synthetic.py               fake files with the real AIDIS layout (tests, CI, demos)
api/main.py                  FastAPI scoring service
dashboard/app.py             Streamlit dashboard
docker/Dockerfile            api + dashboard targets
.github/workflows/ci.yml     lint, test, pipeline, image build + smoke test
tests/                       26 tests: joins, target, schema, leakage, split, SHAP, PSI, API, dashboard
```

## Quickstart (synthetic data, ~1 minute)

```bash
python -m venv .venv && source .venv/bin/activate
make setup
make drift-demo     # build -> train on "2013" -> drift check vs "2019" -> retrain -> evaluate
make test
make api            # http://localhost:8000/docs
make dashboard      # http://localhost:8501
make mlflow-ui      # http://localhost:5000
docker compose up --build   # API + dashboard in containers
```

## Getting the data

1. Register (free) at [microdata.gov.in](https://microdata.gov.in) and request
   *Debt and Investment, NSS 77th Round (2019)* — catalog 156.
2. Put all files in `data/raw/aidis_2019/` (CSV, Stata, SPSS or parquet all work).
3. `make inspect` — lists each file and the block it was recognised as.
4. `make pipeline` — or, with DVC: `dvc add data/raw/aidis_2019 && dvc repro`.
5. Check the printed weighted household total (~27–30 crore). If it's ~2× that, set
   `weight_divisor: 200` in the config.

**Don't commit the microdata** (MoSPI terms of use). It's git-ignored; version it with DVC
and push to a *private* DagsHub repo.

## Free hosting (no credit card anywhere)

| Piece | Where |
|---|---|
| Code, CI/CD, container images | GitHub + GitHub Actions + GHCR |
| MLflow tracking + model registry, DVC storage | [DagsHub](https://dagshub.com) free plan: `export MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow` plus `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` (token); `dvc remote add origin https://dagshub.com/<user>/<repo>.dvc` |
| Public dashboard | Streamlit Community Cloud (reads `reports/` aggregates only) |
| API | Docker locally (`docker compose up`); optionally Render's free tier — skip it if it asks for a card |

## Next steps

- [ ] Run on the real 2019 microdata; fill in results below.
- [ ] `configs/aidis_2013.yaml` for the NSS 70th round (different block layout and codes)
      so the drift story uses real 2013 → 2019 data instead of synthetic rounds.
- [ ] Insurance-uptake variant (Block 11c / PMJJBY, PMSBY) as a second target.

## Results (real data)

*To be filled in after running on AIDIS 2019.*
