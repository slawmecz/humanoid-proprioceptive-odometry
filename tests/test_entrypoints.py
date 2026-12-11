# every task can be run as a script (python -m g1speed.<task>, that is what the dags call).
# this test runs all of them that way, in pipeline order, on the tiny fake recordings
import runpy

import prometheus_client
import pytest

from g1speed import model_store, settings
from tests.test_pipeline import make_landing, make_settings


def run_as_script(module):
    # like python -m: run_name "__main__" makes the if __name__ == "__main__" block run
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def test_every_task_runs_as_a_script_in_pipeline_order(tmp_path, monkeypatch):
    fake_settings = make_settings(tmp_path)
    fake_settings["env"] = "test"
    fake_settings["pushgateway_url"] = "pushgateway:9091"
    make_landing(tmp_path)
    # run_module runs each file fresh, so its "from ... import load_settings" picks up these fakes
    monkeypatch.setattr(settings, "load_settings", lambda env=None: fake_settings)
    pushed = []
    monkeypatch.setattr(prometheus_client, "push_to_gateway", lambda url, job, registry: pushed.append(job))

    run_as_script("g1speed.ingest")
    run_as_script("g1speed.featurize")
    run_as_script("g1speed.train")
    with pytest.raises(SystemExit) as stop:  # sys.exit raises SystemExit, stop.value.code is the exit code
        run_as_script("g1speed.publish")
    assert stop.value.code == 0
    assert model_store.current_version(fake_settings["model_store"]) is not None
    with pytest.raises(SystemExit) as stop:  # the same candidate again: not better, airflow's skip code
        run_as_script("g1speed.publish")
    assert stop.value.code == 99
    with pytest.raises(SystemExit) as stop:
        run_as_script("g1speed.acceptance")
    assert stop.value.code == 0
    run_as_script("g1speed.batch_score")
    assert (tmp_path / "work" / "scores" / "robot3_walk_day2_1.parquet").exists()
    run_as_script("g1speed.drift")
    assert pushed == ["g1speed_drift"]  # no requests yet, so only the zero count was pushed


def test_training_before_the_first_recording_is_skipped(tmp_path, monkeypatch):
    # fresh install: airflow starts the training right away, data/landing is still empty
    fake_settings = make_settings(tmp_path)
    monkeypatch.setattr(settings, "load_settings", lambda env=None: fake_settings)
    run_as_script("g1speed.ingest")
    run_as_script("g1speed.featurize")
    with pytest.raises(SystemExit) as stop:
        run_as_script("g1speed.train")
    assert stop.value.code == 99
