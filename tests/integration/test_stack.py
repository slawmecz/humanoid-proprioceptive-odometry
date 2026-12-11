# integration tests: they need the running stack from infra/compose.test.yaml
# (API_URL and PROMETHEUS_URL are set there), without it they are skipped
import os
import time

import httpx
import pytest

from tests.mock_clip import fake_arrays

API = os.environ.get("API_URL")
PROMETHEUS = os.environ.get("PROMETHEUS_URL")
needs_stack = pytest.mark.skipif(API is None, reason="no running stack")


def body(with_joints=True):
    imu, _, joints, _ = fake_arrays(20, seed=5)
    return {"robot_id": "robot7", "imu": imu.tolist(), "joints": joints.tolist() if with_joints else None}


@needs_stack
def test_api_is_healthy_with_a_model_from_the_pipeline():
    answer = httpx.get(API + "/health").json()
    assert answer["status"] == "ok" and answer["env"] == "test"
    assert answer["model_version"]


@needs_stack
def test_predict_works_with_and_without_joints():
    full = httpx.post(API + "/predict", json=body()).json()
    backup = httpx.post(API + "/predict", json=body(with_joints=False)).json()
    assert full["model"] == "full" and backup["model"] == "imu"
    assert len(full["speed"]) == 3


@needs_stack
def test_prometheus_scrapes_the_api_counters():
    httpx.post(API + "/predict", json=body())
    for _ in range(10):  # the scrape runs every 2 seconds, give it a moment
        # prometheus' http api: run a query, here just the metric name
        result = httpx.get(PROMETHEUS + "/api/v1/query", params={"query": "speed_requests_total"}).json()
        if result["data"]["result"]:
            break
        time.sleep(1)
    assert result["data"]["result"], "prometheus never saw the api metrics"
    assert float(result["data"]["result"][0]["value"][1]) >= 1  # value = [time, number as text]
