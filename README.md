# Humanoid proprioceptive odometry

How fast is a humanoid robot moving? This system estimates the speed of a Unitree G1 humanoid
(forward, sideways, up, in m/s) from one second of its own body sensors: the IMU in the pelvis and
the 29 joints. It is built as a small production ML system: a daily training pipeline in Airflow,
an HTTP API on Kubernetes, batch scoring of whole recordings, and monitoring with alerts.

## Why

A company runs a fleet of G1 robots. Every robot estimates its own speed with LiDAR, but LiDAR
can fail (dust, darkness, a blocked sensor) and joint sensors can break. This service gives a
second, independent estimate from the body sensors only, so the team can check live robots (and
see when the robot's own estimate and this one disagree) and analyse recorded runs. It is not
safety critical: no robot depends on it to walk.

Requirements the design follows:

- answer with the speed for the last second of sensor data, also when the joint data is missing
- estimate the speed for whole recordings in batch
- retrain every day on new recordings and only publish a model that is better than the live one
- 95 % of the answers under 200 ms with 20 robots sending one request per second
- no downtime when a pod crashes or a new model is rolled out
- runs on one laptop with a few `make` commands, free tools only

## The data

Humanoid (Unitree G1) Inertial Odometry Dataset, `Open-IO/humanoid-g1-odometry` on Hugging Face,
released with Qiu et al., "SSIO: Self-Supervised Inertial Odometry", arXiv 2610.25988 (2026),
licence CC BY 4.0. 32 recordings from three robots, 843,379 time steps at about 200 Hz (70 minutes),
each with 93 sensor values: pelvis IMU (acceleration, rotation speed) and 29 joints (angle, speed,
torque). The target speed comes from LiDAR-inertial odometry. The pipeline downloads the data,
nothing from it is stored in this repository.

Recordings of two robots (10708 and 10871) are used for training. The third robot, 11083, never
enters training: it is the final test and the "new robot" in the demo.

## How it works

```
  robots upload recordings          daily training pipeline (Airflow, docker compose)
  data/landing/<clip>/   ---->   ingest -> featurize -> train -> publish to acceptance -> acceptance check
                                   |          |           |             |
                                 checks    parquet     candidate     work/models/acc
                                                                         |  make promote (rolling update)
                                                                         v
                                                                    work/models/prod
                                                                         |
  robot sends 1 s of sensors  ---->  FastAPI pods in kind (2 replicas)  <-+   same feature code
         <----  speed             /predict  /health  /metrics
                                        |
                              Prometheus (in kind)  ->  Alertmanager, Grafana (docker compose)
                                        ^
                   hourly drift check and batch scoring (Airflow)  ->  Pushgateway
```

- **Features** (`src/g1speed/features.py`): the recording is cut into 1-second windows, a new one
  every half second. Per window: mean, spread, min and max of the 6 IMU signals, and per joint the
  mean angle, mean absolute speed, speed spread and torque spread. 140 features. Polars computes
  them on all cores. The API calls the same function on the window it receives.
- **Model** (`src/g1speed/train.py`): one gradient boosting model per direction
  (scikit-learn `HistGradientBoostingRegressor`). Four settings are tried, the best on the
  validation recordings wins. The validation recordings are whole sessions, never random windows,
  because neighbouring windows are almost the same. A backup model uses only the IMU features and
  answers when the joint data is missing.
- **Gate** (`src/g1speed/publish.py`): a candidate is published only if it beats the simple
  baseline (always the average speed) and the model that is live now.
- **Saved together**: both models, the feature settings and the training distributions for the
  drift check live in one versioned folder in the model store (`work/models/<env>/<version>`),
  with `current.txt` pointing to the live version. The pointer is replaced atomically.
- **Fault tolerance**: every pipeline task saves its output and Airflow retries it on failure, so a
  failed run reruns only the failed task. Only new and complete recordings are processed (the
  uploader writes `done.txt` last, the pipeline keeps a list of processed clips). Files are written
  to a temporary name and renamed, so nobody reads a half-written file. The robot client
  (`scripts/replay.py`) retries with a timeout when a pod is killed. In Kubernetes, two replicas,
  readiness and liveness probes, resource limits and a `preStop` wait give a rolling update
  without a single failed request (278 health polls during a rollout, 0 failures).

## Environments (DTAP)

| environment | where                         | config               | model store        |
|-------------|-------------------------------|----------------------|--------------------|
| dev         | the laptop, `make pipeline`   | `configs/dev.yaml`   | `work/models`      |
| test        | `make compose-test`           | `configs/test.yaml`  | compose volume     |
| acc         | kind namespace `acc`          | `configs/acc.yaml`   | `work/models/acc`  |
| prod        | kind namespace `prod`         | `configs/prod.yaml`  | `work/models/prod` |

Acceptance and production run the same images in the same cluster with their own config and
model store. The pipeline publishes to acceptance and runs the acceptance check there. Promotion
to production is a deliberate step, `make promote`: it copies the accepted model to the production
store and rolls the production pods one by one. Nothing goes to production on its own.

## Monitoring

- Prometheus runs inside the cluster and finds every API pod itself (pod annotations), so it sees
  all replicas, not only one behind the service. It also scrapes the Pushgateway, where the
  pipelines push their numbers.
- API metrics: requests and status codes, response time, requests without joint data, predicted
  speed, the live error when a robot also sends its LiDAR speed, and the predicted speed while the
  robot stands still (a robot at rest should get a speed near zero).
- The hourly drift DAG compares the live requests with the training data of the live model (PSI
  per feature and per predicted axis) and pushes the result. One hour of a few robots never covers
  all the motions of the training set, so the numbers mostly reflect what the robots did that hour:
  replaying two moving training recordings gives a mean PSI of 0.7 over the 140 features, a robot
  that mostly stands still 2.8, and random fake sensor data 11. The alert looks at the mean PSI
  with a threshold of 5. It catches sensor garbage or a very different robot, not subtle shifts;
  for those the live error against the LiDAR speed is the better signal.
- Alerts (`infra/telemetry/alerts.yml`): critical when the API is down or the error rate is high;
  warnings for slow answers, drift, high live error, many requests without joints, speed while
  standing still, and a failed pipeline run. Alertmanager shows them, Grafana has one dashboard
  with a system, a data and a model row.

## Running it

Needs Docker, kind, kubectl, make and Python 3.12 with venv. On Windows use WSL.

```
make setup            # python venv with the requirements (make setup PYTHON=python3.12 if python3 is another version)
make test             # unit tests with coverage
make download         # the dataset from hugging face (847 MB) into data/raw
make build            # the two images: g1speed (api, batch, tests) and g1speed-airflow
make compose-test     # integration tests: fake data -> pipeline -> api -> prometheus
make stack-up         # airflow (localhost:4242), pushgateway, alertmanager (9093), grafana (3000)
make cluster-up       # kind cluster with prometheus (9090), namespaces acc and prod
make load-image       # the api image into the cluster
make arrive           # four recordings "arrive" in data/landing (run it again for more)
```

Then trigger `g1speed_training` in Airflow (or run `make pipeline` on the laptop with `APP_ENV=acc`),
deploy and promote:

```
make deploy-acc       # api pods in acc, localhost:8081
make promote          # accepted model -> production store, prod pods (localhost:8080) rolled one by one
make load-test        # 20 robots for 30 seconds, from inside the cluster
sh scripts/chaos_monkey.sh prod 10      # kills a random prod pod every 10 s
.venv/bin/python scripts/replay.py data/landing/<clip> http://localhost:8080 20   # one robot talking to the api
make cluster-down; make stack-down
```

## Results

Model selection and all development numbers use leave-one-session-out cross-validation: the 28
development recordings form 7 sessions (robot, motion type and day), each is held out once while
the model trains on the other six. Mean absolute error in m/s, averaged over the 7 held-out sessions:

| model                      | forward | sideways | up    |
|----------------------------|---------|----------|-------|
| baseline (average speed)   | 0.263   | 0.051    | 0.032 |
| IMU only (backup model)    | 0.197   | 0.053    | 0.037 |
| IMU + joints               | 0.143   | 0.053    | 0.035 |

The average hides a big spread between sessions. Forward error of the IMU + joints model per
held-out session: general motions 5 May 0.040, navigation 0.070, combo 0.087, sprint 0.121, kick
0.133, general motions 20 May 0.181 (that session is 57 % of the data, so the model trained on
little), dance 0.368. Within familiar motions the model is good; a motion type it has never seen
costs a factor of three or more, and dance is the hardest.

Load test from inside the cluster, 20 robots at one request per second for 30 s: p50 36 ms,
p95 67 ms, max 187 ms, no failed request. Training takes about 30 s inside Airflow.

Is the tree model worth it (`experiments/baselines_and_seeds.py`, same cross-validation, forward
error): always the average speed 0.263, a linear model (ridge) on the same 140 features 0.210,
gradient boosting 0.143. Five random seeds give the same 0.143: with this data and these settings
the model is deterministic, the spread that matters is the one between sessions above.

How much labelled data the model needs (`experiments/learning_curve.py`, same folds, every
training recording cut to its first part, forward error): 2.6 min of training data 0.209,
5 min 0.189, 10 min 0.176, 18 min 0.137, 26 min 0.134, 53 min (all) 0.143. About twenty minutes
of labelled recording give the full accuracy; more data does not help this model.

Which sensors matter (`experiments/sensor_groups.py`, same cross-validation, forward error):
pelvis IMU only 0.197, IMU + legs 0.135, IMU + legs + waist 0.132, everything 0.143, IMU + arms
0.203. The legs carry the speed information; the arm joints add nothing and even hurt a little.
Permutation importance (`experiments/feature_importance.py`) says the same: the single most
important feature is the mean speed of a hip joint (shuffling it adds 0.06 m/s of error), the leg
features together add 0.11, the waist 0.02, the IMU 0.007, the arms nothing. The dataset does not
name the joints, the usual G1 order (legs 0-11, waist 12-14, arms 15-28) was checked on a walking
recording: the leg joints move 2.3 times faster than the arm joints there.

The final test (`experiments/new_robot.py`, run once, trained on all 28 development recordings),
error of the whole speed vector in m/s (AVE, the paper's metric):

| test set                                  | baseline | IMU only | IMU + joints |
|-------------------------------------------|----------|----------|--------------|
| robot 11083, never seen (3 walking clips) | 0.542    | 0.230    | 0.143        |
| the paper's test clip (robot 10871)       | 0.429    | 0.134    | 0.061        |

On a robot it has never seen the model is about 2.3 times worse than on a familiar robot, but
still almost 4 times better than the baseline, and the joints matter more there. Robot 11083 only
walks, so "new robot" and "walking only" are mixed in this number.

Next to the paper's networks (`experiments/compare_ssio.py`): I ran the paper's published
checkpoints with the paper's own evaluation code on the same recordings (`experiments/SSIO_EVAL.md`,
about 10 s per run on a CPU) and scored this model with the paper's metric, the error of the
velocity vector per sample:

| model (AVE per sample, m/s)                             | paper's test clip | robot 11083 |
|---------------------------------------------------------|-------------------|-------------|
| paper, supervised network (AirIO)                       | 0.086             | 0.083       |
| paper, supervised network + joints                      | 0.095             | 0.087       |
| paper, self-supervised (SSIO with PGD)                  | 0.155             | 0.205       |
| this project, gradient boosting, IMU + joints           | 0.195             | 0.218       |
| this project, IMU only                                  | 0.248             | 0.290       |

Per sample the cheap model is about twice the error of the paper's supervised networks and on par
with its label-free ones. Two things to keep in mind: this model predicts the average speed of a
1-second window, so against the instantaneous speed it pays for the up-and-down inside every step
(0.061 per window becomes 0.195 per sample); and the three recordings of robot 11083 are part of
the paper's training split, so that column is unseen only for this project's model.

Could another window design close that gap? `experiments/target_variants.py` tries it, scored
per sample in cross-validation: the pipeline's design 0.235, the speed at the last frame as target
instead of the window average 0.259, with extra features over the last quarter second 0.262,
0.5-second windows every 0.1 s 0.236, the same with the extra features 0.228. Nothing wins clearly,
so the pipeline keeps its simple design. Window statistics plus a tree model are the limit here; a
per-sample estimate needs a model that reads the whole sequence, which is what the paper's network does.

## Design choices

- Polars, not Spark: the data fits on one machine; Polars uses all cores without a JVM.
- Gradient boosting on window features, not a neural network: trains in seconds on a CPU, is easy
  to explain, and the goal is the system around the model.
- No model reload endpoint: with two replicas one reload call would reach one pod. A new model
  is a rolling update instead.
- Prometheus inside the cluster: scraping through the node port would hit one pod per scrape.
- Airflow runs the pipeline code in its own image instead of through the Docker socket: fewer
  moving parts and no socket permissions on the machine that runs it.
- Grafana, Alertmanager and the Pushgateway stay in Docker Compose next to the cluster, which is a
  local simplification; in a real setup they would run in Kubernetes too.

## Known limitations

Written down on purpose, so the shortcuts are visible instead of hidden:

- Grafana, Alertmanager, the Pushgateway and Airflow run in Docker Compose next to the cluster.
  In a real deployment they would run in Kubernetes too.
- The model store is a folder mounted into the cluster node. A real system would use object
  storage or a model registry.
- The API has no authentication and no rate limit.
- One cluster node, one Airflow process (standalone mode), no backups.
- The drift check compares one hour of traffic with the whole training set, which mostly reflects
  the motion mix of that hour (see Monitoring). Subtle drift needs labels or a different signal.
- The model predicts the average speed of one second, not the speed at every instant, so it is
  not a replacement for the odometry that runs on the robot.
- The dataset has three robots; "new robot" is one robot that only walks.

## Layout

```
configs/      one yaml per environment
src/g1speed/  data, features, ingest, featurize, train, publish, model_store, acceptance,
              api, batch_score, drift, checks, settings
dags/         training, batch scoring, drift check
infra/        docker images, compose files, kubernetes manifests, prometheus, alerts, grafana
scripts/      arrive (robots uploading), replay (a robot talking to the api), load test, chaos monkey
tests/        unit tests (pytest, mock data) and integration tests
experiments/  learning curve and the new-robot test
```
