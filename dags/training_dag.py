# the daily training pipeline. every task is one small command that saves its own output, so when
# a task fails airflow retries only that task. a failed run pushes a metric that raises an alert
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

PUSHGATEWAY = "pushgateway:9091"  # the compose service name works as host name


def report_run(dag_id, failed):
    # 1 or 0 for this dag at the pushgateway, the TrainingRunFailed alert watches it
    registry = CollectorRegistry()
    Gauge("g1speed_dag_failed", "1 when the last run of the dag failed", ["dag"], registry=registry).labels(
        dag=dag_id
    ).set(int(failed))
    push_to_gateway(PUSHGATEWAY, job="g1speed_dags", registry=registry)


# airflow calls these at the end of a dag run, context holds the details of the run (dag, dates, ...)
def on_failure(context):
    report_run(context["dag"].dag_id, failed=True)


def on_success(context):
    report_run(context["dag"].dag_id, failed=False)


with DAG(
    dag_id="g1speed_training",
    # cron fields: minute hour day-of-month month day-of-week, * = every
    schedule="0 2 * * *",  # every night at 02:00, after the robots uploaded their day
    start_date=datetime(2026, 12, 1),  # the schedule counts from this day
    catchup=False,  # do not run all the missed nights since start_date
    is_paused_upon_creation=False,  # otherwise it waits for a manual toggle after deployment
    # default_args go to every task: a failed task is tried once more after a minute
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    on_failure_callback=on_failure,
    on_success_callback=on_success,
) as dag:
    # every task runs one shell command, python -m runs the module's __main__ part
    ingest = BashOperator(task_id="ingest", bash_command="python -m g1speed.ingest")
    featurize = BashOperator(task_id="featurize", bash_command="python -m g1speed.featurize")
    train = BashOperator(task_id="train", bash_command="python -m g1speed.train")
    publish_acc = BashOperator(task_id="publish_to_acceptance", bash_command="python -m g1speed.publish")
    check_acc = BashOperator(task_id="acceptance_check", bash_command="python -m g1speed.acceptance")

    ingest >> featurize >> train >> publish_acc >> check_acc  # >> = runs after, this is the task order
