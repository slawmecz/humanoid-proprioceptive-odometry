import json
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from g1speed import api, batch_score, featurize, ingest, model_store, publish, train
from tests.mock_clip import fake_arrays, write_clip
from tests.test_pipeline import make_landing, make_settings


# a fixture: pytest runs it and passes the result to every test that has a parameter called served
@pytest.fixture
def served(tmp_path):  # tmp_path = a fresh empty folder per test, from pytest
    # a real tiny model in a model store, then the api on top of it
    settings = make_settings(tmp_path)
    settings["env"] = "test"
    make_landing(tmp_path)
    ingest.ingest(settings)
    featurize.featurize(settings)
    publish.publish(train.train_main(settings), settings["model_store"])
    return settings, TestClient(api.create_app(settings))  # calls the app in-process, no server


def request_body(with_joints=True, lidar=None):
    imu, _, joints, _ = fake_arrays(10, seed=3)
    return {
        "robot_id": "robot9",
        "imu": imu.tolist(),
        "joints": joints.tolist() if with_joints else None,
        "lidar_speed": lidar,
    }


def test_health_tells_the_model_version(served):
    settings, client = served
    answer = client.get("/health").json()
    assert answer["status"] == "ok"
    assert answer["model_version"] == model_store.current_version(settings["model_store"])
    assert answer["env"] == "test"


def test_predict_answers_three_speeds_with_the_full_model(served):
    _, client = served
    answer = client.post("/predict", json=request_body()).json()
    assert len(answer["speed"]) == 3 and answer["model"] == "full"


def test_missing_joints_use_the_backup_model_and_are_counted(served):
    _, client = served
    before = api.MISSING_JOINTS._value.get()  # the counter value straight from the metric object
    answer = client.post("/predict", json=request_body(with_joints=False)).json()
    assert answer["model"] == "imu"
    assert api.MISSING_JOINTS._value.get() == before + 1


def test_lidar_speed_gives_a_live_error_and_a_request_log_line(served):
    settings, client = served
    client.post("/predict", json=request_body(lidar=[0.0, 0.0, 0.0]))
    log_files = list((Path(settings["work_dir"]) / "requests").glob("*.jsonl"))
    assert len(log_files) == 1
    record = json.loads(log_files[0].read_text().splitlines()[-1])
    assert record["robot"] == "robot9" and record["live_error"] is not None
    assert len(record["features"]) == 140


def test_disagreement_with_the_lidar_is_counted_per_robot(served):
    _, client = served
    before = api.DISAGREEMENTS.labels(robot="robot9")._value.get()
    answer = client.post("/predict", json=request_body(lidar=[5.0, 5.0, 5.0])).json()  # far off
    assert api.DISAGREEMENTS.labels(robot="robot9")._value.get() == before + 1
    client.post("/predict", json=request_body(lidar=answer["speed"]))  # the lidar agrees exactly
    assert api.DISAGREEMENTS.labels(robot="robot9")._value.get() == before + 1


def test_resting_robot_sets_the_speed_at_rest_gauge(served):
    _, client = served
    body = request_body()
    body["robot_id"] = "resting_robot"  # a name no other test uses, so its gauge starts at 0
    # 10 equal frames: only gravity, nothing moves
    body["imu"] = np.tile([0, 0, 9.81, 0, 0, 0], (10, 1)).tolist()
    speed = client.post("/predict", json=body).json()["speed"]
    gauge = api.SPEED_AT_REST.labels(robot="resting_robot")._value.get()
    assert gauge == pytest.approx(np.linalg.norm(speed))  # the length of the predicted speed vector


def test_bad_request_is_rejected_and_counted(served):
    _, client = served
    before = api.RESPONSES.labels(status="422")._value.get()
    # 422 = fastapi's answer when the body does not fit SpeedRequest (here the imu is missing)
    assert client.post("/predict", json={"robot_id": "x"}).status_code == 422
    assert api.RESPONSES.labels(status="422")._value.get() == before + 1


def test_a_crash_is_counted_as_a_500(served):
    settings, _ = served
    # raise_server_exceptions=False: the test client gives back the 500 like a real server does
    client = TestClient(api.create_app(settings), raise_server_exceptions=False)
    before = api.RESPONSES.labels(status="500")._value.get()
    body = request_body()
    body["imu"] = [row[:5] for row in body["imu"]]  # 5 numbers per frame instead of 6: the code crashes
    assert client.post("/predict", json=body).status_code == 500
    assert api.RESPONSES.labels(status="500")._value.get() == before + 1


def test_metrics_endpoint_exposes_the_counters(served):
    _, client = served
    client.post("/predict", json=request_body())
    text = client.get("/metrics").text
    assert "speed_requests_total" in text and "speed_model_info" in text


def test_batch_score_writes_one_file_per_clip_with_predictions(served, tmp_path):
    settings, _ = served
    assert batch_score.batch_score(settings) == 4  # all 4 fake clips
    assert batch_score.batch_score(settings) == 0  # second run: the files exist already
    table = pl.read_parquet(batch_score.scores_dir(settings) / "robot3_walk_day2_1.parquet")
    assert "pred_vel_x" in table.columns and "vel_x" in table.columns and table.height > 0


def test_parallel_requests_do_not_mix_their_log_lines(served):
    settings, client = served
    body = request_body()
    # 5 threads x 20 requests at the same time, the list in the lambda is just a short loop
    threads = [
        threading.Thread(target=lambda: [client.post("/predict", json=body) for _ in range(20)])
        for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log_file = next((Path(settings["work_dir"]) / "requests").glob("*.jsonl"))  # next() = the first file
    lines = log_file.read_text().splitlines()
    assert len(lines) >= 100  # 5 x 20 requests
    assert all(json.loads(line)["robot"] == "robot9" for line in lines)


def test_create_app_uses_the_environment_settings(served, monkeypatch, tmp_path):
    settings, _ = served
    # monkeypatch swaps the function for this test only, pytest puts the real one back after
    monkeypatch.setattr(api, "load_settings", lambda: settings)
    assert api.create_app().title == "humanoid speed api"


def test_empty_clip_scores_nothing(served, tmp_path):
    settings, _ = served
    model = model_store.load_model(settings["model_store"])
    clip = write_clip(tmp_path / "landing" / "robot1_walk_day1_0", n_frames=0)
    assert batch_score.score_clip(model, clip, settings).height == 0


def test_batch_score_without_a_model_scores_nothing(tmp_path):
    assert batch_score.batch_score(make_settings(tmp_path)) == 0
