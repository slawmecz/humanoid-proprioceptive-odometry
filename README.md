# Humanoid proprioceptive odometry

This project estimates how fast a Unitree G1 humanoid robot is moving (forward, sideways and up,
in m/s) from one second of its own body sensors: the IMU in the pelvis and the 29 joints. Around
the model there is a small production system: a training pipeline in Airflow, an HTTP API on
Kubernetes, batch scoring and monitoring with alerts. Everything runs on one laptop with free tools.

Website with a demo of the model on a robot it never saw:
https://slawmecz.github.io/humanoid-proprioceptive-odometry/

## At a glance

| part                      | what is used                                                                |
|---------------------------|-----------------------------------------------------------------------------|
| data processing           | Polars, multi-core window features                                          |
| model                     | scikit-learn gradient boosting, one model per direction, IMU-only backup    |
| model selection           | leave-one-session-out cross-validation, publish gate against the live model |
| training pipeline (batch) | Airflow, three DAGs: training, batch scoring, drift check                   |
| serving (HTTP API)        | FastAPI on Kubernetes (kind), 2 replicas, rolling updates                   |
| environments              | dev, test, acc, prod, one config file each                                  |
| tests                     | pytest, 63 tests, 100 % coverage; integration test in Docker Compose        |
| monitoring                | Prometheus, Alertmanager (9 rules), Grafana dashboard                       |
| containers                | Docker, two images, Docker Compose for the integration test and the stack   |

## Running it

Needs Docker, kind, kubectl, make, curl and Python 3.12. On Windows run everything inside WSL
(Docker Desktop with the WSL integration on), with the repository in the Linux home folder. The
quick check takes about ten minutes and needs no data. The full system downloads the dataset
(847 MB) and takes about twenty minutes more. It uses the ports 3000, 4242, 8080, 8081, 9090, 9091
and 9093 (the integration test 8010 and 9095), so these have to be free.

```
git clone https://github.com/slawmecz/humanoid-proprioceptive-odometry.git
cd humanoid-proprioceptive-odometry
```

**Quick check**

```
make setup            # python venv in .venv (make setup PYTHON=python3.12 if python3 is another version)
make test             # unit tests with coverage
make build            # the two images: g1speed (api, batch, tests) and g1speed-airflow
make compose-test     # integration test: fake data -> pipeline -> api -> prometheus, in docker compose
```

What you should see: `make test` ends with all tests passed, 3 skipped (the integration tests, they
need the running stack) and `TOTAL ... 100%`. `make compose-test` ends with `3 passed` and removes
its containers again.

**Full system** (after the quick check, it needs the venv and the two images)

```
make download         # the dataset from hugging face into data/raw
make stack-up         # airflow (localhost:4242), pushgateway (9091), alertmanager (9093), grafana (3000)
make cluster-up       # kind cluster with prometheus (localhost:9090), namespaces acc and prod
make load-image       # the api image into the cluster
make arrive           # 12 recordings "arrive" in data/landing, a few per session (run it again for more)
```

`make arrive` prints `arrived <recording>` for each of them. Now train: open Airflow at
localhost:4242 (no login), press the play button of `g1speed_training` and wait until its five
tasks are green (about two minutes). The new model is then in the acceptance store, `work/models/acc`.

```
make deploy-acc               # api pods in acc (localhost:8081)
make promote                  # accepted model -> production store, prod pods rolled one by one (localhost:8080)
curl localhost:8080/health    # {"status":"ok","model_version":"<date_time>","env":"prod"}
make load-test                # 20 robots, one request per second each, for 30 s, from inside the cluster
```

The load test prints the number of requests, the success rate and the response times. It fails
when fewer than 99 % of the requests succeed or the 95th percentile is above 200 ms. In my runs:
success rate 1.000, p95 between 50 and 70 ms.

To watch it work, in a second terminal:

```
ls data/landing                               # the recordings that arrived
make replay CLIP=data/landing/<recording>     # one robot sends its recording, up to 20 windows per second
sh scripts/chaos_monkey.sh prod 10            # kills a prod pod every 10 s, stop it with ctrl+c
```

The replay prints the estimated speed of every window and its error against the LiDAR speed. With
the chaos monkey running it keeps getting answers. Grafana (localhost:3000, no login, dashboard
"Humanoid speed api") fills up while the replay runs. The drift panel fills after the hourly drift
check, or trigger `g1speed_drift_check` in Airflow by hand. `g1speed_batch_scoring` (every night, or
by hand) writes the estimated speeds of every recording to `work/scores`. Alerts are at
localhost:9090/alerts and in Alertmanager (localhost:9093).

To stop everything:

```
make cluster-down
make stack-down
```

To start again from zero also remove `work` and `data/landing` (with sudo: the API pods write their
request logs as root).

## The idea

A company runs a fleet of G1 robots. Each robot measures its own speed with LiDAR, but LiDAR fails
in dust or darkness and a sensor can break. The company wants a second, independent estimate from
the body sensors only: a robot sends one second of sensor data and gets the speed back, and the
team sees when the two estimates disagree. The same model scores whole recordings in batch.

The requirements I set from that story:

- give the speed for the last second of sensor data, also when the joint data is missing
- score whole recordings in batch
- retrain on the new recordings every night, publish a model only if it is better than the live one
- 95 % of the answers under 200 ms when 20 robots send one request per second
- no downtime when a pod crashes or a new model is rolled out
- one laptop, a few `make` commands, free tools only

The fleet, the uploads and the people who receive the alerts are simulated (a script plays recorded
data back as if it were a robot). Everything inside the system is real and tested.

## The data

Humanoid (Unitree G1) Inertial Odometry Dataset (`Open-IO/humanoid-g1-odometry` on Hugging Face,
CC BY 4.0), published with the SSIO paper (Qiu et al., arXiv 2610.25988, 2026): 32 recordings from
three robots, 843,379 time steps at 200 Hz, about 70 minutes. Each time step has 93 sensor values
(pelvis acceleration and rotation speed; angle, speed and torque of 29 joints) and the true speed
from the robot's LiDAR odometry.

Two robots (10708 and 10871) are used for development. The third, 11083, is never touched until the
final test; it is also the "new robot" in the demo. Nothing from the dataset is stored in this repository.

## From raw data to a model

**Ingest** (`src/g1speed/ingest.py`). New recordings land in `data/landing/<clip>/`. The uploader
writes `done.txt` last, so only complete recordings are picked up. Each one is checked (array
shapes, no NaN, time never goes backwards); a bad one is logged and skipped, the good ones go on a
list of processed clips so nothing is processed twice.

**Features** (`src/g1speed/features.py`). A recording is cut into windows of one second, a new one
every half second. Per window: mean, spread, min and max of the 6 IMU signals, and per joint the
mean angle, mean absolute speed, speed spread and torque spread. 140 numbers per window; the target
is the average speed of the window. Polars computes this on all cores (32 recordings: 2.4 s on one
thread, 1.2 s on all). The API calls the same function on the second of data it receives, so
training and serving can never disagree on the features.

**Training and model selection** (`src/g1speed/train.py`). One gradient boosting model per
direction (`HistGradientBoostingRegressor`): it trains in seconds on a CPU and is easy to explain.
Four settings are tried; the best is chosen by leave-one-session-out cross-validation over the 7
development sessions (one robot, one motion type, one day). Whole sessions are held out, not random
windows, because neighbouring windows overlap and a random split would give a flattering number. A
second model on the IMU features only is the backup for requests without joint data. A full
training run takes under two minutes.

**Publish** (`src/g1speed/publish.py`, `model_store.py`). The candidate is published only if it
beats the baseline (always the average speed) and the model that is live now. Both models, the
feature settings and the training distributions for the drift check are saved in one versioned
folder, `work/models/<env>/<version>/`; `current.txt` points to the live version and is replaced
atomically. A refused candidate is not a failure: the publish task and the acceptance check are
skipped in Airflow and the live model stays. With one recording per session that is what happens,
the first model needs a few recordings of each motion to beat the baseline.

**Acceptance check** (`src/g1speed/acceptance.py`). Real windows are sent to the API in the
acceptance environment; the answers must be valid numbers and 95 % must come back in under 200 ms.

## The training pipeline

These four steps are the four tasks of the Airflow DAG `g1speed_training` (`dags/`), scheduled
every night at 02:00 after the robots uploaded their day, unpaused from deployment. Fault tolerance:
each task saves its own output and is retried once, so a failed run reruns only the failed task,
and a rerun never processes a recording twice (the done marker, the processed list, files written
to a temporary name and renamed). A failed run pushes a metric and raises an alert.
`g1speed_batch_scoring` scores whole recordings at 04:00, `g1speed_drift_check`
runs the drift check every hour. Airflow runs in Docker Compose with the project code in its own
image, so no Docker socket is needed.

## The API and the cluster

The API (`src/g1speed/api.py`, FastAPI): `/predict` takes one second of sensor data and returns the
three speeds (the backup model answers when the joints are missing), `/health` says whether a model
is loaded, `/metrics` is for Prometheus. The model is loaded once at start-up.

It runs in a kind cluster (`infra/k8s/`) with two replicas, readiness and liveness probes, resource
limits and a short `preStop` wait so a pod finishes its open requests. A new model is not reloaded
into running pods; the pods are replaced one at a time (`maxUnavailable: 0`), so one is always
serving. Measured: 278 health checks during a rollout, 0 failures. Load test from inside the
cluster, 20 robots at one request per second for 30 s: p50 36 ms, p95 67 ms, max 187 ms, no
failures. The same load test with a chaos monkey killing a pod every 10 s: 619 requests, all
answered, p95 164 ms. On top of that the robot client (`scripts/replay.py`) retries a failed
request, so a robot does not lose its window.

## Environments

Four environments (DTAP), one config file each in `configs/`, chosen by `APP_ENV`: **dev** (the laptop,
`make pipeline`), **test** (`make compose-test`, the whole chain on fake data in Docker Compose),
**acc** and **prod** (two namespaces in the cluster, same images, own config and model store). The
pipeline publishes to acc and runs the acceptance check there. Nothing goes to prod on its own:
`make promote` copies the accepted model to the production store and rolls the prod pods one by
one. A person decides when the robots get a new model.

## Monitoring

Prometheus runs inside the cluster and finds every API pod through pod annotations (through the
service it would see one pod per scrape). It also scrapes the Pushgateway, where the pipelines push
their numbers. The API exposes requests and status codes, response time, requests without joints,
the predicted speed, the live error when a robot also sends its LiDAR speed, and the predicted speed
while the robot stands still (should be near zero, a check that needs no label).

The hourly drift check compares the last hour of requests with the training data of the live model
(PSI per feature). I calibrated the threshold by replaying known data: moving recordings give a
mean PSI of 0.7, a robot that mostly stands still 2.8, random sensor data 11. The alert fires
above 5: it catches sensor garbage or a very different robot, not subtle shifts; for those the live
error is the better signal.

Nine alert rules (`infra/telemetry/alerts.yml`): critical for API down and high error rate,
warnings for slow answers, drift, high live error, many requests without joints, speed while
standing still, failed pipeline run. Alertmanager groups them; Grafana has one dashboard with a
system, a data, a model and a business row. The business row shows what the fleet team cares
about: how many robots use the service and how often the second opinion disagrees with the LiDAR
by more than 0.15 m/s, per robot.

## Tests

`make test`: pytest on small fake data (`scripts/mock_data.py`), 100 % line coverage, covering the
features, training and selection, the publish rule, the model store, the API, the drift check, the
DAGs and the scripts. `make compose-test`: the integration test starts the pipeline, the API and
Prometheus in Docker Compose, runs fake data through the whole chain and checks the answers and
the metrics. GitHub Actions (`.github/workflows/ci.yaml`) runs the format check, the unit tests and
the integration test on every push, inside the same image.

## Results

Mean absolute error in m/s, averaged over the 7 held-out sessions:

| model                               | forward | sideways | up    |
|-------------------------------------|---------|----------|-------|
| baseline, always the average speed  | 0.263   | 0.051    | 0.032 |
| linear model (ridge), same features | 0.210   | 0.096    | 0.042 |
| IMU only (backup model)             | 0.197   | 0.053    | 0.037 |
| IMU + joints                        | 0.143   | 0.053    | 0.035 |

Per session the forward error runs from 0.040 (general motions) to 0.368 (dance): within motions
it knows the model is good, a motion type it never saw costs a factor of three or more. Five random
seeds give identical numbers.

Final test on robot 11083, run once after development, error of the whole speed vector (the
paper's metric): baseline 0.542, IMU only 0.230, IMU + joints 0.143. On the paper's test clip of a
familiar robot: 0.429, 0.134, 0.061. A new robot is about twice as hard, and the joints matter more there.

Smaller experiments (`experiments/`, same cross-validation):

- Sensors: IMU only 0.197, + legs 0.135, + legs and waist 0.132, everything 0.143, + arms 0.203.
  The legs carry the speed information, the arms add nothing; permutation importance agrees.
- Data: 2.6 minutes of training data give 0.209, 10 minutes 0.176, 18 minutes 0.137, all 53 minutes
  0.143. Twenty minutes of labelled recording already give the full accuracy.
- The paper's networks, scored per sample as in the paper: this model 0.195 on the test clip and
  0.218 on robot 11083, the paper's supervised network 0.086 and 0.083, its self-supervised one
  0.155 and 0.205. About twice the supervised error, on par with the label-free models, for a model
  that trains in seconds. Shorter windows, a last-frame target or a 5-second window do not close
  the gap (`experiments/target_variants.py`, `experiments/SSIO_EVAL.md`).
- A small sequence network on the raw samples (`experiments/sequence_model.py`, two 1D convolutions
  and a GRU, PyTorch on the CPU, five minutes to train) does close most of it: 0.176 per sample in
  the same cross-validation against 0.235 for the tree model, and 0.109 / 0.134 on the test
  recordings against the paper's 0.086 / 0.083 (supervised) and 0.155 / 0.205 (label-free). It is
  not in the pipeline: the tree model is explainable, trains in seconds and meets the requirements;
  the network is the next step.

## Design choices

- Polars, not Spark: the data fits on one machine, Polars uses all cores without a JVM.
- Gradient boosting on window statistics, not a neural network: fast on a CPU, easy to explain, and
  the point of the project is the system around the model.
- Whole sessions held out for model selection: neighbouring windows overlap.
- The same feature code in training and serving (`features.py`), and the model folder carries its
  feature settings with it: no training-serving skew.
- A publish gate against the baseline and the live model: a bad retrain never replaces a good model.
- Fault tolerance in small pieces instead of one big mechanism: the done marker, the processed
  list, atomic file writes, task retries, two replicas, a client that retries, a backup model.
- No reload endpoint: with two replicas a reload call reaches one pod; a rolling update is safe.
- Promotion to production by hand: a person decides when the robots get a new model.
- Prometheus inside the cluster: it must see every pod.
- Alert thresholds calibrated with replayed data, not guessed.

## Known limitations

- Grafana, Alertmanager, the Pushgateway and Airflow run in Docker Compose next to the cluster; in a
  real deployment they would be in Kubernetes too.
- The model store is a folder mounted into the cluster node, not object storage.
- No authentication or rate limit on the API; one cluster node, one Airflow process, no backups.
- The API containers run as root, so the request logs they write into `work/` belong to root.
- The drift check mostly reflects what the robots did that hour.
- The model gives the average speed of one second, not the speed at every instant.
- Three robots in the dataset, and the "new robot" only walks.

## Layout

```
.github/      continuous integration workflow
configs/      one yaml per environment
src/g1speed/  data, features, ingest, featurize, train, publish, model_store, acceptance,
              api, batch_score, drift, checks, settings
dags/         training, batch scoring, drift check
infra/        docker images, compose files, kubernetes manifests, prometheus, alerts, grafana
scripts/      arrive (robots uploading), replay (a robot talking to the api), load test, chaos monkey
tests/        unit tests and integration tests
experiments/  the new-robot test, learning curve, sensor groups, comparison with the paper, sequence network
```
