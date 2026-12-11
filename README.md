# Humanoid proprioceptive odometry

This project estimates how fast a Unitree G1 humanoid robot moves (forward, sideways and up, in m/s)
from one second of its own body sensors: the IMU in the pelvis and the 29 joints. Around the model
there is a small production system: a training pipeline in Airflow, an HTTP API on Kubernetes, batch
scoring and monitoring with alerts. Everything runs on one laptop with free tools.

Demo on a robot the model never saw: https://slawmecz.github.io/humanoid-proprioceptive-odometry/

Course project for Engineering ML (University of Amsterdam), December 2026.

## The idea

A company runs a fleet of G1 robots. Each robot measures its speed with LiDAR, but LiDAR fails in dust
or darkness and sensors break. The company wants a second estimate from the body sensors only: a robot
sends one second of sensor data and gets its speed back, and the team sees when the two disagree. The
robots are simulated by a script that plays recorded data back.

Requirements:

- the speed for the last second of data, also when the joint data is missing
- scoring of whole recordings in batch
- retraining every night, a new model is published only if it is better than the live one
- 95 % of the answers under 200 ms when 20 robots send one request per second
- no downtime when a pod crashes or a new model is rolled out
- one laptop, a few `make` commands, free tools

## Running it

You need Docker, kind, kubectl, make, curl and Python 3.12. On Windows run everything in WSL (Docker
Desktop with the WSL integration on) with the repo in the Linux home folder. The ports 3000, 4242,
8080, 8081, 9090, 9091 and 9093 must be free (8010 and 9095 for the integration test).

```
git clone https://github.com/slawmecz/humanoid-proprioceptive-odometry.git
cd humanoid-proprioceptive-odometry
```

Quick check, about 10 minutes, no data needed:

```
make setup          # venv in .venv (make setup PYTHON=python3.12 if python3 is another version)
make test           # unit tests: all passed, 3 skipped (the integration tests) and TOTAL 100%
make build          # the two images, g1speed and g1speed-airflow
make compose-test   # integration tests in docker compose: fake data -> pipeline -> api -> prometheus, 3 passed
```

Full system, about 20 minutes more (it downloads the dataset, 847 MB):

```
make download       # dataset from hugging face into data/raw
make stack-up       # airflow (localhost:4242), pushgateway (9091), alertmanager (9093), grafana (3000)
make cluster-up     # kind cluster with prometheus (localhost:9090) and the namespaces acc and prod
make load-image     # the api image into the cluster
make arrive         # 12 recordings "arrive" in data/landing (run it again for more)
```

Then open Airflow (localhost:4242, no login), press the play button of `g1speed_training` and wait
until its five tasks are green, two to five minutes. The new model is then in `work/models/acc`.

```
make deploy-acc               # api pods in acc (localhost:8081)
make promote                  # the model goes to prod, prod pods are replaced one by one (localhost:8080)
curl localhost:8080/health    # {"status":"ok","model_version":"<date_time>","env":"prod"}
make load-test                # 20 robots, one request per second each, for 30 s
```

The load test fails when less than 99 % of the requests succeed or the p95 is above 200 ms. In three
runs on my laptop the success rate was 1.000 and the p95 between 54 and 124 ms.

To watch it work, in a second terminal (`ls data/landing` shows the recording names):

```
make replay CLIP=data/landing/<recording>   # a robot sends its recording, prints speed and error per window
sh scripts/chaos_monkey.sh prod 10           # kills a prod pod every 10 s, the replay keeps getting answers
```

Grafana (localhost:3000, dashboard "Humanoid speed api") fills up while the replay runs. Alerts are at
localhost:9090/alerts and in Alertmanager. The drift check runs every hour and batch scoring every
night (results in `work/scores`), both can also be started by hand in Airflow.

Stop with `make cluster-down` and `make stack-down`. To start from zero also delete `work` and
`data/landing` (with sudo, the API pods write their request logs as root).

## The data

Humanoid (Unitree G1) Inertial Odometry Dataset (`Open-IO/humanoid-g1-odometry` on Hugging Face,
CC BY 4.0), published with the SSIO paper (Qiu et al., arXiv 2610.25988, 2026). 32 recordings from
three robots, about 70 minutes at 200 Hz. Every time step has 93 sensor values (pelvis acceleration
and rotation speed, angle, speed and torque of 29 joints) and the speed from the robot's LiDAR
odometry. I use robots 10708 and 10871 for development. Robot 11083 is kept for the final test and is
the "new robot" in the demo. No data is stored in this repo.

## How it works

The training pipeline is the Airflow DAG `g1speed_training` (`dags/`), every night at 02:00. The
tasks are in `src/g1speed/`:

1. `ingest.py` takes the new complete recordings from `data/landing` (the uploader writes `done.txt`
   last), checks them and skips bad ones.
2. `featurize.py` cuts them into one-second windows, a new one every half second, and computes 140
   features per window (statistics of the IMU and of every joint). Polars runs this on all cores.
3. `train.py` trains gradient boosting, one model per direction. It tries 4 settings, picks the best
   with leave-one-session-out cross-validation and also trains a backup model on the IMU only.
4. `publish.py` publishes the model to acceptance only if it beats the baseline and the live model,
   then `acceptance.py` checks the API in acc with real windows.

For fault tolerance every task saves its own output and is retried once, so a rerun only does the
failed part and never processes a recording twice. A failed run raises an alert. Two more DAGs: batch
scoring of whole recordings at 04:00 and the drift check every hour.

The API (`api.py`, FastAPI) has `/predict`, `/health` and `/metrics`. Without joint data the backup
model answers. It runs in a kind cluster (`infra/k8s/`) with 2 replicas, probes and rolling updates,
so one pod is always serving. It calls the same feature function as the training, and every model
folder keeps its feature settings, so training and serving compute the same features.

There are four environments (DTAP), one config file each in `configs/`: dev (the laptop, `make
pipeline`), test (`make compose-test`), acc and prod (two namespaces in the cluster). The pipeline only
publishes to acc, `make promote` moves a model to prod by hand.

Monitoring: Prometheus runs in the cluster, scrapes every API pod and the Pushgateway, and has 9 alert
rules (`infra/telemetry/alerts.yml`) that go to Alertmanager. The Grafana dashboard has a system, data,
model and business row. The business row shows how many robots use the service and how often the
estimate disagrees with the LiDAR by more than 0.15 m/s. The drift check compares the last hour of
requests with the training data (PSI). I put the alert at 5 after replaying known data: moving robots
give about 0.7, a robot standing still 2.8, random sensor data 11.

Tests: `make test` (pytest on small fake data, 100 % coverage) and `make compose-test` (integration
tests in Docker Compose). GitHub Actions runs both on every push.

## Results

Mean absolute error in m/s, leave-one-session-out over the 7 development sessions:

| model                         | forward | sideways | up    |
|-------------------------------|---------|----------|-------|
| baseline, always the average  | 0.263   | 0.051    | 0.032 |
| linear model (ridge)          | 0.210   | 0.096    | 0.042 |
| IMU only (backup model)       | 0.197   | 0.053    | 0.037 |
| IMU + joints                  | 0.143   | 0.053    | 0.035 |

Per session the forward error goes from 0.040 (general motions) to 0.368 (dance): a motion the model
never saw is much harder.

Final test, run once at the end, mean error of the whole speed vector per window. On robot 11083:
baseline 0.542, IMU only 0.230, IMU + joints 0.143. On the paper's test recording of robot 10871 (a
development robot): 0.429, 0.134 and 0.061. So a new robot is more than twice as hard, but the model
is still almost four times better than the baseline there.

The system: in the load test no request failed and the p95 was 54 to 124 ms (limit 200 ms). With a pod
killed every 10 s all 619 requests were answered, and during a rollout none of 278 health checks failed.

## Extra experiments

In `experiments/` I also checked which sensors matter (the leg joints, the arms add nothing), how much
data is needed (about 20 minutes of recordings give the full accuracy) and how my model compares with
the networks from the paper (`experiments/SSIO_EVAL.md`): more than twice the error of their
supervised network. A small sequence network (`experiments/sequence_model.py`) gets much closer, but
it is not in the pipeline, the tree model trains in seconds, is easy to explain and meets the
requirements.

## Why I built it this way

- Polars and not Spark, because the data fits on one machine and Polars uses all cores without a JVM.
- Gradient boosting on window features and not a neural network: it trains in seconds on a CPU and I
  can explain it.
- In model selection I hold out whole sessions, because neighbouring windows overlap and a random
  split would look too good.
- Training and serving use the same feature code, so they can't compute different features.
- A new model has to beat the baseline and the live model, so a bad retrain never goes live.
- The IMU-only backup model answers when the joint data is missing.
- No reload endpoint: with two pods a reload call reaches only one of them. A rolling update replaces
  the pods without downtime.
- Promotion to prod is by hand, a person decides when the robots get a new model.
- Prometheus runs inside the cluster so it sees every pod (through the service it would see one pod
  per scrape).

## Limitations

- Airflow, Grafana, Alertmanager and the Pushgateway run in Docker Compose next to the cluster, not in
  Kubernetes.
- The model store is a folder mounted into the cluster, not object storage.
- No authentication on the API, one cluster node, no backups.
- Only three robots, and the new robot only walks, so robot and motion type are mixed in the final test.
- The model gives the average speed of one second, not the speed at every moment.
