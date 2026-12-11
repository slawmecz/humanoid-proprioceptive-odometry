# the dag files are loaded like airflow loads them, with airflow replaced by small fakes, so the
# tests do not need airflow installed. they check the task order and the scheduling settings
import runpy
import sys
import types


class FakeDag:
    created = []  # every dag the dag file made, one list shared by all of them

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.tasks = []
        FakeDag.created.append(self)

    # "with DAG(...) as dag:" calls this, the operators made inside the block join this dag
    def __enter__(self):
        FakeDag.current = self
        return self

    def __exit__(self, *args):
        pass


class FakeOperator:
    def __init__(self, task_id, bash_command, **kwargs):
        self.task_id, self.bash_command, self.kwargs = task_id, bash_command, kwargs
        self.downstream = []
        FakeDag.current.tasks.append(self)

    # a >> b calls this: b is the next task. it returns b, so a >> b >> c works
    def __rshift__(self, other):
        self.downstream.append(other.task_id)
        return other


def load_dag(monkeypatch, name):
    airflow = types.ModuleType("airflow")  # an empty module object, filled by hand
    airflow.DAG = FakeDag
    bash = types.ModuleType("airflow.providers.standard.operators.bash")
    bash.BashOperator = FakeOperator
    # in sys.modules "import airflow" finds the fakes; every parent package must be there too
    for module_name, module in [
        ("airflow", airflow),
        ("airflow.providers", types.ModuleType("airflow.providers")),
        ("airflow.providers.standard", types.ModuleType("airflow.providers.standard")),
        ("airflow.providers.standard.operators", types.ModuleType("airflow.providers.standard.operators")),
        ("airflow.providers.standard.operators.bash", bash),
    ]:
        monkeypatch.setitem(sys.modules, module_name, module)
    FakeDag.created = []
    # run_path runs the dag file like a script and gives back its global names
    return runpy.run_path(f"dags/{name}.py"), FakeDag.created[0]


def test_training_dag_runs_the_tasks_in_order_and_is_not_paused(monkeypatch):
    _, dag = load_dag(monkeypatch, "training_dag")
    assert [t.task_id for t in dag.tasks] == [
        "ingest",
        "featurize",
        "train",
        "publish_to_acceptance",
        "acceptance_check",
    ]
    # every task points to the next one in the list
    assert all(t.downstream == [dag.tasks[i + 1].task_id] for i, t in enumerate(dag.tasks[:-1]))
    assert dag.kwargs["is_paused_upon_creation"] is False
    assert dag.kwargs["schedule"] == "0 2 * * *" and dag.kwargs["default_args"]["retries"] == 1


def test_training_dag_reports_failed_and_successful_runs(monkeypatch):
    module, _ = load_dag(monkeypatch, "training_dag")
    pushed = []
    # patch the name inside the dag file's own namespace, where report_run looks it up
    monkeypatch.setitem(
        module["report_run"].__globals__, "push_to_gateway", lambda url, job, registry: pushed.append(url)
    )
    context = {"dag": types.SimpleNamespace(dag_id="g1speed_training")}  # an object with only a dag_id
    module["on_failure"](context)
    module["on_success"](context)
    assert pushed == ["pushgateway:9091", "pushgateway:9091"]


def test_scoring_and_drift_dags_use_the_production_model(monkeypatch):
    _, scoring = load_dag(monkeypatch, "scoring_dag")
    _, drift = load_dag(monkeypatch, "monitoring_dag")
    assert scoring.tasks[0].kwargs["env"] == {"APP_ENV": "prod"}
    assert drift.tasks[0].kwargs["env"] == {"APP_ENV": "prod"}
    assert drift.kwargs["schedule"] == "@hourly"
    assert scoring.kwargs["is_paused_upon_creation"] is False
