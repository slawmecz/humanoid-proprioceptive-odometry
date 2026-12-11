# data monitoring: every hour compare the live requests with the training data of the production
# model and push the drift numbers to prometheus
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

with DAG(
    dag_id="g1speed_drift_check",
    schedule="@hourly",  # = cron 0 * * * *, at minute 0 of every hour
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
) as dag:
    # the prod config, added to the normal environment (append_env), like in scoring_dag.py
    BashOperator(
        task_id="drift", bash_command="python -m g1speed.drift", env={"APP_ENV": "prod"}, append_env=True
    )
