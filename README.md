# Humanoid proprioceptive odometry

This project estimates how fast a Unitree G1 humanoid robot moves (forward, sideways and up, in m/s)
from one second of its own body sensors: the IMU in the pelvis (a motion sensor, it measures
acceleration and rotation speed) and the 29 joints. Around the model there is a small production
system: a training pipeline in Airflow, an HTTP API on Kubernetes, batch scoring (speeds for whole
recordings at once) and monitoring with alerts. Everything runs on one laptop with free tools.

Demo on a robot the model never saw: https://slawmecz.github.io/humanoid-proprioceptive-odometry/

Course project for Engineering ML (University of Amsterdam), December 2026.

## The idea

A company runs a fleet of G1 robots. Each robot measures its speed with LiDAR (a laser scanner, from
its scans the robot computes how it moved), but LiDAR fails in dust or smoke and in long empty
corridors (every scan looks the same there), and sensors break. The company wants a second estimate
from the body sensors only: a robot sends one second of sensor data and gets its speed back, and the
team sees when the two disagree. The robots are simulated by a script that plays recorded data back.

Requirements:

- the speed for the last second of data, also when the joint data is missing
- scoring of whole recordings in batch
- retraining every night, a new model is published only if it is better than the current one
- 95 % of the answers under 200 ms when 20 robots send one request per second
- no downtime when a pod (one running copy of the API) is stopped or a new model is rolled out
- one laptop, a few `make` commands, free tools

## Running it

You need Docker Desktop, kind (Kubernetes inside Docker), kubectl (the command line tool for
Kubernetes), make, curl and Python 3.12. Docker Desktop because the monitoring reaches the laptop
through the name `host.docker.internal`, plain Docker on Linux doesn't have it. On Windows run
everything in WSL (Linux inside Windows, turn on the WSL integration in Docker Desktop) with the repo
in the Linux home folder. The ports 3000, 4242, 8080, 8081, 9090, 9091 and 9093 must be free (8010 and
9095 for the integration test).

Start in the project folder, all commands below are run there:

```
cd humanoid-proprioceptive-odometry
```

Quick check, about 10 minutes, no data needed:

```
make setup          # venv (own python environment) in .venv (make setup PYTHON=python3.12 if python3 is another version)
make test           # unit tests: all passed, 3 skipped (the integration tests) and TOTAL 100% (test coverage)
make build          # the two docker images, g1speed and g1speed-airflow
make compose-test   # integration tests in docker compose: fake data -> pipeline -> api -> prometheus, 3 passed
```

Full system, about 20 minutes more (it downloads the dataset, 847 MB):

```
make download       # dataset from hugging face into data/raw
make stack-up       # airflow (localhost:4242), pushgateway (9091), alertmanager (9093), grafana (3000) in docker compose
make cluster-up     # kind cluster with prometheus (localhost:9090) and the namespaces (separate areas) acc and prod
make load-image     # copies the api image into the cluster, kind can't see the images of the laptop by itself
make arrive         # 12 recordings "arrive" in data/landing like robot uploads (run it again for more)
```

Then open Airflow (localhost:4242, no login), press the play button of `g1speed_training` and wait
until its five tasks are green, two to five minutes (the run Airflow started by itself at
`make stack-up` found no recordings yet, its last three tasks show as skipped). The new model is then in `work/models/acc`.

```
make deploy-acc               # api pods in acc = acceptance, the last check before production (localhost:8081)
make promote                  # the model goes to prod, prod pods are replaced one by one (localhost:8080)
curl localhost:8080/health    # {"status":"ok","model_version":"<date_time>","env":"prod"}
make load-test                # 20 fake robots, one request per second each, for 30 s
```

The load test fails when less than 99 % of the requests succeed or the p95 (95 % of the answers are
faster than this) is above 200 ms. In three runs on my laptop the success rate was 1.000 and the p95
between 54 and 124 ms.

To watch it work, in a second terminal (`ls data/landing` shows the recording names):

```
make replay CLIP=data/landing/<recording>   # a robot sends its recording, prints speed and error per window
sh scripts/chaos_monkey.sh prod 10           # deletes the newest prod pod every 10 s, the replay still gets answers
```

Grafana (localhost:3000, dashboard "Humanoid speed api") fills up while the replay runs. Alerts are at
localhost:9090/alerts and in Alertmanager. The drift check (do the live requests still look like the
training data?) runs every hour and batch scoring every night (results in `work/scores`), both can
also be started by hand in Airflow. The load test sends random sensor data, so the drift check after
it is high and the drift alert can go off, that is expected.

Stop with `make cluster-down` and `make stack-down`. To start from zero also delete `work` and
`data/landing` (with sudo, the API pods write their request logs as root).

## What is where

- `src/g1speed/` - the code: pipeline steps, the API, batch scoring and the drift check
- `dags/` - the three Airflow DAGs: training, batch scoring, drift check
- `tests/` - unit tests, and `tests/integration/` for the Docker Compose test
- `configs/` - one settings file per environment: dev, test, acc, prod
- `infra/docker/` - the two Dockerfiles (API and Airflow)
- `infra/compose.yaml` - Airflow and the monitoring tools in Docker Compose
- `infra/compose.test.yaml` - the setup of the integration test
- `infra/k8s/` - Kubernetes files: the API, services, Prometheus, the kind cluster
- `infra/telemetry/` - Prometheus settings, alert rules, Alertmanager, the Grafana dashboard
- `scripts/` - helpers: arriving recordings, robot replay, load test, chaos monkey
- `experiments/` - the extra experiments and their results
- `docs/` - the project web page
- `Makefile` - all the commands

## The data

Humanoid (Unitree G1) Inertial Odometry Dataset (`Open-IO/humanoid-g1-odometry` on Hugging Face,
CC BY 4.0 so free to use with credit), published with the SSIO paper (Qiu et al., arXiv 2610.25988,
2026). 32 recordings from three robots, about 70 minutes at 200 Hz (200 time steps per second). Every
time step has 93 sensor values (pelvis acceleration and rotation speed, angle, speed and torque of 29
joints) and the speed from the robot's LiDAR odometry, which is the label (the right answer the model
learns from). I use robots 10708 and 10871 for development (training and tuning). Robot 11083 is kept
for the final test and is the "new robot" in the demo. No data is stored in this repo.

## How it works

The training pipeline is the Airflow DAG (the pipeline as tasks with arrows between them)
`g1speed_training` in `dags/`, every night at 02:00 UTC. The tasks are in `src/g1speed/`:

1. `ingest.py` takes the new complete recordings from `data/landing` (the uploader writes `done.txt`
   last), checks them and skips bad ones.
2. `featurize.py` cuts them into one-second windows, a new one every half second (so they overlap),
   and computes 140 features per window (statistics of the IMU and of every joint). Polars runs this
   on all cores.
3. `train.py` trains gradient boosting (many small decision trees, each new tree fixes the errors of
   the ones before), one model per direction. It tries 4 settings, picks the best with
   leave-one-session-out cross-validation (train on 6 sessions, test on the 7th, for every session in
   turn) and also trains a backup model on the IMU only. Before the first recording arrived (a fresh
   install: Airflow starts the missed 02:00 run right away) there is nothing to train: it exits with
   code 99, Airflow's code for skipped, so this task and the two after it show as skipped, not failed.
4. `publish.py` publishes the model to acceptance only if its cross-validation error (mean of the three
   directions) is lower than the baseline's (always the average speed) and lower than the error saved
   with the current acceptance model. Then `acceptance.py` runs the new model on 100 real windows: every
   answer must be a real number and 95 % must take under 200 ms.

For fault tolerance (keep working or recover when something fails) every task saves its own output
and is retried once, so a rerun only does the failed part and never ingests or featurizes a recording
twice. A failed training run raises an alert. Two more DAGs: batch scoring of whole recordings at
04:00 UTC and the drift check every hour.

The API (`api.py`, FastAPI) has `/predict` (gives the speed), `/health` (is a model loaded) and
`/metrics` (numbers for Prometheus). Without joint data the backup model answers. It runs in the kind
cluster (`infra/k8s/`) with 2 replicas (two copies of the API), probes (Kubernetes asks every pod if
it is alive and ready) and rolling updates (a new pod starts before an old one stops), so one pod is
always serving. It calls the same feature function as the training, and every model folder keeps its
list of features (names and order), so training and serving compute the same features.

There are four environments, DTAP (development, test, acceptance, production), one config file each
in `configs/`: dev (the laptop, `make pipeline`), test (`make compose-test`), acc and prod (two
namespaces in the cluster). The pipeline only publishes to acc, `make promote` moves a model to prod
by hand. The acc and prod environments have their own model store, but on one laptop all
environments share the data folder and the request logs.

Monitoring: every 5 seconds Prometheus (runs in the cluster) reads the numbers of every API pod and of
the Pushgateway (the pipeline jobs push their numbers there, they don't run long enough to be read).
It has 9 alert rules (`infra/telemetry/alerts.yml`) that go to Alertmanager (it groups the alerts and
shows them, a real team would connect it to their chat). The Grafana dashboard has a system, data,
model and business row. The business row shows how many robots use the service and how often the
estimate disagrees with the LiDAR by more than 0.15 m/s. The drift check compares the request logs of
the last hour (all API pods together) with the training data using PSI (population stability index:
0 means the same distribution, bigger means more different), averaged over the 140 features. I put
the alert at 5 after replaying known data: moving robots give about 0.7, a robot standing still 2.8,
random sensor data 11.

Tests: `make test` (pytest on small fake data, 100 % coverage = the tests run every line of the code
in `src/`) and `make compose-test` (integration tests in Docker Compose). GitHub Actions (runs them
on GitHub's computers) runs both on every push.

## Results

Mean absolute error (the average distance between prediction and truth) in m/s, leave-one-session-out
over the 7 development sessions:

| model                         | forward | sideways | up    |
|-------------------------------|---------|----------|-------|
| baseline, always the average  | 0.263   | 0.051    | 0.032 |
| linear model (ridge)          | 0.210   | 0.096    | 0.042 |
| IMU only (backup model)       | 0.197   | 0.053    | 0.037 |
| IMU + joints                  | 0.143   | 0.053    | 0.035 |

Sideways and up the robots hardly move, so the average is already a good guess there and the model is
not better than it. The gain is forward, where the robots really move. Per session the forward error
goes from 0.040 (general motions) to 0.368 (dance), the other five sessions are between 0.07 and 0.18,
so only the dance is far off (numbers from the `metrics.json` saved with every model).

Final test, run once at the end with a model trained on all 28 development recordings, mean error of
the whole speed vector (all three directions together) per window. On robot 11083: baseline 0.542,
IMU only 0.230, IMU + joints 0.143. On the paper's test recording of robot 10871 (a development robot,
from a session with 7 training recordings, so the easiest case): 0.429, 0.134 and 0.061. So on the
new robot the error is 2.3 times higher (robot, motion and session all change), but still almost four
times lower than the baseline.

The system: in the load test no request failed and the p95 was 54 to 124 ms (limit 200 ms). With the
newest prod pod deleted every 10 s all 619 requests of a load test were answered (p95 164 ms), and
during a rollout none of 278 health checks failed.

## Extra experiments

In `experiments/` I also checked which sensors matter (the leg joints, the arms don't help), how much
data is needed (about 20 minutes of recordings give the full accuracy) and how my model compares with
the networks from the paper (`experiments/SSIO_EVAL.md`): more than twice the error of their
supervised network (trained with speed labels like mine, on the IMU only). A small sequence network
(`experiments/sequence_model.py`, a neural network that reads the raw samples in order) gets much
closer, but it reads the whole recording at once, also what comes later, so it could not answer live
like this. It is not in the pipeline: one fit of the tree model takes about 2 seconds, it is easy to
explain and meets the requirements.

## Why I built it this way

- Polars and not Spark, because the data fits on one machine and Polars uses all cores without a JVM
  (the Java engine Spark needs).
- Gradient boosting on window features and not a neural network: one fit takes about 2 seconds on a
  CPU and I can explain it.
- In model selection I hold out whole sessions, because neighbouring windows overlap and a random
  split would look too good.
- Training and serving use the same feature code and the same feature list, so they compute the same
  features.
- A new model has to beat the baseline and the current acceptance model, so a worse retrain is not
  published.
- The IMU-only backup model answers when the joint data is missing.
- No reload endpoint (an API call that loads a new model into a running pod): with two pods a reload
  call reaches only one of them. A rolling update replaces the pods without downtime.
- Promotion to prod is by hand, a person decides when the robots get a new model.
- Prometheus runs inside the cluster so it sees every pod (through the service it would reach one
  random pod per scrape).

## Limitations

- Airflow, Grafana, Alertmanager and the Pushgateway run in Docker Compose next to the cluster, not in
  Kubernetes.
- The model store is a folder mounted into the cluster, not object storage (a file storage service
  like S3).
- No authentication on the API, one cluster node (one machine), no backups.
- Only three robots, and the new robot only walks, so robot and motion type are mixed in the final test.
- The model gives the average speed of one second, not the speed at every moment.
- The gate compares the new model's cross-validation error with the error saved with the current
  model, and the two come from different data (the old model saw fewer recordings). The backup
  model has no gate of its own.
- The chaos test deletes pods the normal way (Kubernetes stops them cleanly), a hard crash was not
  tested.
- The API doesn't check the request, for example that it has 200 time steps.
