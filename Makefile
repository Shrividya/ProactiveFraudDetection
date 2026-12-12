# Proactive POS Fraud Detection - common tasks
PY      ?= .venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1
-include .env
export

ifeq ($(findstring databricks,$(MLFLOW_TRACKING_URI)),)
COMPOSE_PROFILES := --profile local-mlflow
endif

.PHONY: help install infra infra-down train export-labels mlflow-check simulate score investigate sentinel dashboard demo demo-local report test clean

help:            ## show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:         ## install Python deps into .venv
	$(PY) -m pip install -r requirements.txt

infra:           ## start Kafka, Kafka UI, MLflow, Airflow (Docker)
	docker compose $(COMPOSE_PROFILES) up -d --build
	@echo "Kafka UI  http://localhost:8085 | MLflow $${MLFLOW_TRACKING_URI:-http://localhost:5001} | Airflow http://localhost:8080"

infra-down:      ## stop the Docker stack
	docker compose --profile local-mlflow down

train:           ## train a challenger, register in MLflow, promote if it beats the champion
	$(PY) -m fraud.model train

mlflow-check:    ## verify the MLflow backend (Databricks: login, UC schema, experiments)
	$(PY) -m fraud.model check

export-labels:   ## write labelled live traffic to data/production_labels.csv (Airflow retrain input)
	$(PY) -m fraud.model export

simulate:        ## stream POS transactions into Kafka
	$(PY) -m fraud.simulator --bus kafka

score:           ## stream scorer: pos.transactions -> decisions / fraud.review
	$(PY) -m fraud.scorer --bus kafka

investigate:     ## Investigator agent on fraud.review
	$(PY) -m fraud.agents.investigator --bus kafka

sentinel:        ## Sentinel agent live loop
	$(PY) -m fraud.agents.sentinel --bus kafka

dashboard:       ## Streamlit dashboard on :8501
	$(PY) -m streamlit run dashboard/app.py

demo:            ## everything through Kafka for 5 minutes (needs `make infra`)
	$(PY) -m fraud.demo --bus kafka --minutes 5 --fresh

demo-local:      ## no Docker: in-memory bus + local MLflow file store, 2 minutes
	MLFLOW_TRACKING_URI=sqlite:///data/mlflow-local.db $(PY) -m fraud.demo --bus memory --minutes 2 --fresh

report:          ## business report from data/fraud.db
	$(PY) -m fraud.report

test:            ## unit + end-to-end tests (no Docker, no API key)
	$(PY) -m pytest -q

clean:           ## delete local operational data
	rm -f data/fraud.db data/fraud.db-wal data/fraud.db-shm data/mlflow-local.db data/production_labels.csv
