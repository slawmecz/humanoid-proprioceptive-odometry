# batch serving: once a day the production model estimates the speed for every new recording
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

with DAG(
    dag_id="g1speed_batch_scoring",
    schedule="0 4 * * *",  # after the training run of the night
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
) as dag:
    BashOperator(
        task_id="score",
        bash_command="python -m g1speed.batch_score",
        env={"APP_ENV": "prod"},
        append_env=True,
    )
