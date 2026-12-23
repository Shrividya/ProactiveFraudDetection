"""Daily retraining with a champion/challenger gate.

train_challenger -> report. A challenger is trained on fresh simulated history plus labelled
production traffic (data/production_labels.csv, exported on the host by `make export-labels` and
at the end of every demo -- the container never opens the SQLite DB), registered in MLflow, and
only moved to the `champion` alias if it beats the current champion's PR-AUC on the same hold-out set. The live
scorer polls the alias and hot-swaps the model with no restart.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="fraud_model_retraining",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["fraud", "mlflow"],
)
def fraud_model_retraining():
    @task
    def train_challenger() -> dict:
        from fraud.model import train

        # train() registers the challenger and applies the champion/challenger gate
        return train(train_hours=24, valid_hours=8, include_production=True)

    @task
    def report(result: dict) -> None:
        verdict = "PROMOTED to champion" if result["promoted"] else "kept as challenger"
        print(f"model v{result['version']} PR-AUC {result['pr_auc']} "
              f"(champion before: v{result['champion_version_before']} "
              f"PR-AUC {result['champion_pr_auc_before']}) -> {verdict}; "
              f"benchmark PR-AUC {result.get('bench_pr_auc')} ({result.get('benchmark_id')})")
        if result.get("champion_eval_failed"):
            from airflow.exceptions import AirflowFailException
            raise AirflowFailException(
                f"champion v{result['champion_version_before']} could not be scored; challenger "
                f"v{result['version']} was not promoted. See the train_challenger log for the error.")

    report(train_challenger())


fraud_model_retraining()
