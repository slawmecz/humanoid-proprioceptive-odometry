# this script is the load test: a fleet of robots sends one request per second each for a while,
# then we look at how fast the api answered and how many requests failed
# usage: python scripts/load_test.py <api url> [robots] [seconds]
import json
import sys
import threading
import time

import httpx
import numpy as np

from scripts.replay import rounded
from tests.mock_clip import fake_arrays

# the goals: 95 % of the answers within 200 ms and at least 99 % of the requests ok
MAX_P95_SECONDS = 0.2
MIN_SUCCESS = 0.99


def one_robot(url, robot_id, seconds, results):
    imu, _, joints, _ = fake_arrays(200, seed=robot_id)  # one window of fake data, _ = not needed
    # the body is encoded once, so the test measures the api and not this script's json encoding.
    # 4 decimals like a real robot would send, the sensors are not more precise than that anyway
    body = json.dumps({"robot_id": f"robot{robot_id}", "imu": rounded(imu), "joints": rounded(joints)})
    headers = {"content-type": "application/json"}  # we send the json text ourselves, so we say it is json
    time.sleep(robot_id / 20)  # real robots are not synchronized, spread the starts over a second
    end = time.time() + seconds
    with httpx.Client(timeout=2.0) as client:  # one reused connection, over 2 s counts as failed
        while time.time() < end:
            start = time.perf_counter()
            try:
                ok = client.post(url + "/predict", content=body, headers=headers).status_code == 200
            except httpx.HTTPError:
                ok = False  # a killed pod or a timeout counts as a failed request
            # all robots append to the same list, list.append is safe with threads
            results.append((ok, time.perf_counter() - start))
            time.sleep(max(0.0, 1.0 - (time.perf_counter() - start)))  # sleep the rest of the second


def load_test(url, robots=20, seconds=30):
    results = []
    threads = [threading.Thread(target=one_robot, args=(url, i, seconds, results)) for i in range(robots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()  # wait until the thread is done
    latencies = np.array([r[1] for r in results])
    success = np.mean([r[0] for r in results])  # mean of True/False = share of ok requests
    p95 = float(np.percentile(latencies, 95))
    print(f"{len(results)} requests from {robots} robots in {seconds} s")
    p50, worst = np.median(latencies) * 1000, latencies.max() * 1000  # p50 = the median, * 1000 for ms
    print(f"success rate {success:.3f}, p50 {p50:.0f} ms, p95 {p95 * 1000:.0f} ms, max {worst:.0f} ms")
    return success >= MIN_SUCCESS and p95 < MAX_P95_SECONDS


if __name__ == "__main__":
    robots = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seconds = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    sys.exit(0 if load_test(sys.argv[1], robots, seconds) else 1)  # exit code 1 = the load test failed
