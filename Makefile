PY ?= python
RAW ?= data/raw/aidis_2019
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: help setup synthetic pipeline pipeline-synthetic inspect drift drift-demo retrain test lint format api dashboard docker-up mlflow-ui clean

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

setup:  ## install everything (editable) for local development
	$(PY) -m pip install -e ".[pipeline,serve,dashboard,tracking,dev]"

inspect:  ## list raw files and which AIDIS block each one is
	$(PY) -c "from credit_exclusion.config import load_survey_config as l; from credit_exclusion.io import inspect_raw as i; c=l('configs/aidis_2019.yaml'); c.raw['raw_dir']='$(RAW)'; print(i(c).to_string())"

pipeline:  ## real data: build -> train -> evaluate -> insights (RAW=path to AIDIS files)
	$(PY) -m credit_exclusion.build_dataset --raw-dir $(RAW)
	$(PY) -m credit_exclusion.train
	$(PY) -m credit_exclusion.evaluate
	$(PY) -m credit_exclusion.insights

synthetic:  ## generate synthetic files with the AIDIS layout (2019-like and 2013-like)
	$(PY) -m credit_exclusion.synthetic --out data/raw/synthetic_2019
	$(PY) -m credit_exclusion.synthetic --out data/raw/synthetic_2013 --shift 1.0 --seed 13

pipeline-synthetic: synthetic  ## full pipeline on synthetic data (what CI runs)
	$(MAKE) pipeline RAW=data/raw/synthetic_2019
	$(PY) -m credit_exclusion.build_dataset --raw-dir data/raw/synthetic_2013 --suffix _reference

drift:  ## PSI drift report: reference vs current households
	$(PY) -m credit_exclusion.drift

drift-demo: pipeline-synthetic  ## train on '2013', then monitor + retrain on '2019' (synthetic)
	$(PY) -m credit_exclusion.train --data data/processed/households_reference.parquet
	$(PY) -m credit_exclusion.retrain --current data/processed/households.parquet
	$(PY) -m credit_exclusion.evaluate

retrain:  ## drift check -> retrain -> promote or roll back
	$(PY) -m credit_exclusion.retrain

test:  ## unit + API tests (synthetic data)
	$(PY) -m pytest

lint:
	ruff check src api dashboard tests

format:
	ruff format src api dashboard tests && ruff check --fix src api dashboard tests

api:  ## run the scoring API locally (http://localhost:8000/docs)
	uvicorn api.main:app --reload

dashboard:  ## run the dashboard locally (http://localhost:8501)
	streamlit run dashboard/app.py

docker-up:  ## build and start API + dashboard containers
	docker compose up --build

mlflow-ui:  ## browse local experiments (http://localhost:5000)
	mlflow ui --backend-store-uri sqlite:///mlflow.db

clean:
	rm -rf data/processed/* models/* reports/* mlruns mlflow.db
