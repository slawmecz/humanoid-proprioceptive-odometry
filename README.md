# Humanoid proprioceptive odometry

This project estimates how fast a Unitree G1 humanoid robot is moving (forward, sideways and up,
in m/s) from one second of its own body sensors: the IMU in the pelvis and the 29 joints. Around
the model there is a small production system: a training pipeline in Airflow, an HTTP API on
Kubernetes, batch scoring and monitoring with alerts. Everything runs on one laptop with free tools.

Website with a demo of the model on a robot it never saw:
https://slawmecz.github.io/humanoid-proprioceptive-odometry/

## At a glance

| part                      | what is used                                                              |
|---------------------------|---------------------------------------------------------------------------|
| data processing           | Polars, multi-core window features                                        |
| model                     | scikit-learn gradient boosting, one model per direction, IMU-only backup  |
| model selection           | leave-one-session-out cross-validation, publish gate against the live model |
| training pipeline (batch) | Airflow, three DAGs: training, batch scoring, drift check                 |
| serving (HTTP API)        | FastAPI on Kubernetes (kind), 2 replicas, rolling updates                 |
| environments              | dev, test, acc, prod, one config file each                                |
| tests                     | pytest, 59 tests, 100 % coverage; integration test in Docker Compose      |
| monitoring                | Prometheus, Alertmanager (9 rules), Grafana dashboard                     |
| containers                | Docker, two images, Docker Compose for the integration test and the stack |

## Running it

Needs Docker, kind, kubectl, make and Python 3.12. On Windows use WSL. The quick check takes about
ten minutes and needs no data download; the full system needs the dataset (847 MB).

Quick check:

```
make setup            # python venv (make setup PYTHON=python3.12 if python3 is another version)
make test             # unit tests with coverage
make build            # the two images: g1speed (api, batch, tests) and g1speed-airflow
make compose-test     # integration test on fake data
```

Full system with the real data:

```
make download         # the dataset from hugging face (847 MB) into data/raw
make stack-up         # airflow (localhost:4242), pushgateway, alertmanager (9093), grafana (3000)
make cluster-up       # kind cluster with prometheus (9090), namespaces acc and prod
make load-image       # the api image into the cluster
make arrive           # four recordings "arrive" in data/landing (run it again for more)
```

Then trigger `g1speed_training` in Airflow at localhost:4242 (or `APP_ENV=acc make pipeline`, which
runs the same four steps on the laptop), and:

```
make deploy-acc       # api pods in acc, localhost:8081
make promote          # accepted model -> production store, prod pods rolled one by one (localhost:8080)
make load-test        # 20 robots for 30 seconds, from inside the cluster
sh scripts/chaos_monkey.sh prod 10                                        # kills a prod pod every 10 s
.venv/bin/python scripts/replay.py data/landing/<clip> http://localhost:8080 20   # one robot talking to the api
make cluster-down; make stack-down
```

## The idea

Imagine a company with a fleet of G1 robots. Each robot measures its own speed with LiDAR, but
LiDAR fails in dust or darkness and a sensor can break. So the company wants a second, independent
speed estimate that only uses the body sensors. The robots send one second of sensor data and get
the speed back, and the team can see when the two estimates disagree. The same model also scores
whole recordings in batch, for analysis after the fact.

From that story I wrote down the requirements the system has to meet:

- give the speed for the last second of sensor data, also when the joint data is missing
- score whole recordings in batch
- retrain on the new recordings every night and publish a model only if it is better than the live one
- 95 % of the answers under 200 ms when 20 robots send one request per second
- no downtime when a pod crashes or when a new model is rolled out
- one laptop, a few `make` commands, free tools only

The fleet, the uploads and the people who get the alerts are simulated (a script plays recorded
data back as if it were a robot). Everything inside the system is real and tested.

## The data

I use the Humanoid (Unitree G1) Inertial Odometry Dataset (`Open-IO/humanoid-g1-odometry` on
Hugging Face, CC BY 4.0), published with the SSIO paper (Qiu et al., arXiv 2610.25988, 2026). It has
32 recordings from three robots, 843,379 time steps at 200 Hz, about 70 minutes in total. Every
time step has 93 sensor values (pelvis acceleration and rotation speed, and the angle, speed and
torque of 29 joints) and the true speed, which comes from the robot's LiDAR odometry.

Two robots (10708 and 10871) are used for training. The third one, 11083, is never touched during
development: it is the final test and the "new robot" in the demo. The pipeline downloads the data,
nothing from it is stored in this repository.

## From raw data to a model

**Ingest** (`src/g1speed/ingest.py`). New recordings land in `data/landing/<clip>/`. The uploader
writes a `done.txt` file last, so the pipeline only picks up complete recordings. Every recording
is checked (right file shapes, no NaN, sensible time stamps); a bad one is logged and skipped, the
good ones are added to a list of processed clips so they are not processed twice.

**Features** (`src/g1speed/features.py`). A recording is cut into windows of one second (200
frames), a new window every half second. For each window I compute simple statistics: mean, spread,
min and max of the 6 IMU signals, and per joint the mean angle, the mean absolute speed, the speed
spread and the torque spread. That gives 140 numbers per window. The target is the average speed of
the window. This is done with Polars, which uses all cores of the machine (32 recordings take
2.4 s on one thread and 1.2 s on all cores). The API calls exactly the same function on the one
second of data it receives, so training and serving can never disagree on the features.

**Training and model selection** (`src/g1speed/train.py`). I use one gradient boosting model per
direction (scikit-learn `HistGradientBoostingRegressor`), because it trains in seconds on a CPU and
is easy to explain. Four settings are tried and the best is chosen by leave-one-session-out
cross-validation: the 28 development recordings form 7 sessions (one robot, one motion type, one
day), each session is held out once while the model trains on the other six. I hold out whole
sessions and not random windows, because neighbouring windows overlap and a random split would give
a flattering number. A second model with only the IMU features is trained as a backup for requests
without joint data. One full training run takes under two minutes.

**Publish** (`src/g1speed/publish.py`, `src/g1speed/model_store.py`). The new model is published
only if it beats two things: the baseline (always answer the average speed) and the model that is
live right now. Both models, the feature settings and the training distributions for the drift
check are saved together in one versioned folder, `work/models/<env>/<version>/`, and a small
`current.txt` file points to the live version. That file is replaced atomically, so a reader never
sees a half-written pointer.

**Acceptance check** (`src/g1speed/acceptance.py`). After publishing, the pipeline sends real
windows to the API in the acceptance environment and checks that the answers are valid numbers and
that 95 % of them come back in under 200 ms.

## The training pipeline

The four steps above are the four tasks of an Airflow DAG, `g1speed_training` (`dags/`). It is
scheduled every night at 02:00, after the robots have uploaded their day, and it is not paused
after deployment. Each task saves its output to disk and is retried once, so a failed run only
reruns the failed task. If a run fails, a metric is pushed to the Pushgateway and an alert fires.
Two more DAGs: `g1speed_scoring` scores whole recordings at 04:00 (batch mode), and
`g1speed_monitoring` runs the drift check every hour.

Airflow runs in Docker Compose (`make stack-up`, localhost:4242). Its image contains the project
code, so the tasks run inside the Airflow container and no Docker socket is needed.

## The API and the cluster

The API (`src/g1speed/api.py`, FastAPI) has three routes: `/predict` takes one second of sensor
data and returns the three speeds, `/health` says whether a model is loaded, and `/metrics` is
scraped by Prometheus. When the joint data is missing the backup model answers. The model is loaded
once at start-up.

The API runs in a kind Kubernetes cluster (`infra/k8s/`) with two replicas, readiness and liveness
probes, CPU and memory limits, and a short `preStop` wait so a pod finishes its open requests before
it goes down. A new model is not loaded into running pods; instead the pods are replaced one at a
time with a rolling update (`maxUnavailable: 0`), so there is always a pod serving. I measured this:
278 health checks during a rollout, 0 failures. A chaos monkey (`scripts/chaos_monkey.sh`) that kills
a random pod every 10 s still lets 99.7 % of the requests through, because the robot client
(`scripts/replay.py`) retries with a timeout.

The load test (`make load-test`) runs 20 robots at one request per second for 30 s from inside the
cluster: p50 36 ms, p95 67 ms, max 187 ms, no failed request. The requirement was 200 ms.

## Environments

There are four environments, each with its own config file in `configs/` chosen by `APP_ENV`:

- **dev**: the laptop, `make pipeline` runs the four steps by hand
- **test**: `make compose-test` runs the whole chain on small fake data in Docker Compose
- **acc**: namespace `acc` in the cluster, where the pipeline publishes and the acceptance check runs
- **prod**: namespace `prod`, what the robots talk to

Acceptance and production use the same images with a different config and their own model store.
Nothing goes to production on its own: `make promote` copies the accepted model to the production
store and rolls the production pods one by one. I kept that as a deliberate step, so a person
decides when the robots get a new model.

## Monitoring

Prometheus runs inside the cluster and finds every API pod itself through pod annotations. If it
scraped through the service it would only see one pod per scrape. It also scrapes the Pushgateway,
where the pipelines push their numbers.

The API exposes: number of requests and status codes, response time, requests without joint data,
the predicted speed, the live error when a robot also sends its LiDAR speed, and the predicted
speed while the robot stands still (a robot at rest should get a speed near zero, which I can check
without any label).

The drift check compares the last hour of requests with the training data of the live model (PSI
per feature). I calibrated the threshold by replaying known data: two moving recordings give a mean
PSI of 0.7, a robot that mostly stands still 2.8, random fake sensor data 11. The alert fires above
5, so it catches sensor garbage or a very different robot, not subtle shifts. For subtle shifts the
live error against the LiDAR speed is the better signal.

There are nine alert rules (`infra/telemetry/alerts.yml`): critical when the API is down or the
error rate is high, warnings for slow answers, drift, high live error, many requests without joints,
speed while standing still and a failed pipeline run. Alertmanager groups them and Grafana has one
dashboard with a system row, a data row and a model row.

## Tests

`make test` runs the unit tests with pytest on small fake data (`scripts/mock_data.py`), 100 %
line coverage. The tests cover the feature code, the training and selection, the publish rule, the
model store, the API, the drift check, the DAGs and the scripts. `make compose-test` is the
integration test: it starts the pipeline, the API and Prometheus in Docker Compose, runs fake data
through the whole chain and checks the API answers and the metrics.

## Results

Mean absolute error in m/s, averaged over the 7 held-out sessions of the cross-validation:

| model                               | forward | sideways | up    |
|-------------------------------------|---------|----------|-------|
| baseline, always the average speed  | 0.263   | 0.051    | 0.032 |
| linear model (ridge), same features | 0.210   | 0.096    | 0.042 |
| IMU only (backup model)             | 0.197   | 0.053    | 0.037 |
| IMU + joints                        | 0.143   | 0.053    | 0.035 |

The average hides a big spread. Per held-out session the forward error is 0.040 for general
motions, 0.070 navigation, 0.087 combo, 0.121 sprint, 0.133 kick, 0.181 for the biggest session
(57 % of the data, so the model trained on little) and 0.368 for dance. Within motions it knows the
model is good; a motion type it never saw costs a factor of three or more. Five random seeds give
the same numbers, the model is deterministic here.

The final test on robot 11083, run once after all development was finished, with the error of the
whole speed vector (the metric of the paper): baseline 0.542, IMU only 0.230, IMU + joints 0.143.
On the paper's own test clip (a familiar robot): 0.429, 0.134 and 0.061. A new robot is about twice
as hard as a familiar one, and the joints matter more there.

Some smaller experiments (`experiments/`, all with the same cross-validation):

- Which sensors matter: IMU only 0.197, IMU + legs 0.135, IMU + legs + waist 0.132, everything
  0.143, IMU + arms 0.203. The legs carry the speed information; the arms add nothing. Permutation
  importance agrees: the most important feature is the mean speed of a hip joint.
- How much data is needed: with 2.6 minutes of training data the error is 0.209, with 10 minutes
  0.176, with 18 minutes 0.137, with all 53 minutes 0.143. Twenty minutes of labelled recording
  already give the full accuracy.
- Comparison with the paper's networks, scored per sample the way the paper does: this model gets
  0.195 on the paper's test clip and 0.218 on robot 11083; the paper's supervised network gets 0.086
  and 0.083, its self-supervised one 0.155 and 0.205. So about twice the error of the supervised
  network and on par with the label-free ones, for a model that trains in seconds. Part of the gap
  is because my target is the average speed over one second, not the speed at every instant; I
  tried shorter windows and a last-frame target and nothing closed it (see
  `experiments/target_variants.py` and `experiments/SSIO_EVAL.md`).

## Design choices

- Polars and not Spark: the data fits on one machine, Polars uses all cores without a JVM.
- Gradient boosting on window statistics and not a neural network: trains in seconds on a CPU, is
  easy to explain, and the point of the project is the system around the model.
- Whole sessions held out for model selection, not random windows: neighbouring windows overlap.
- The same feature function in training and in the API: no training-serving skew.
- A publish gate against the baseline and the live model: a bad retrain can never replace a good model.
- No model reload endpoint: with two replicas a reload call would reach one pod. A new model is a
  rolling update, which Kubernetes already does safely.
- Promotion to production by hand (`make promote`): a person decides when the robots get a new model.
- Prometheus inside the cluster: it has to see every pod, not one pod behind the service.
- Airflow runs the pipeline code in its own image, not through the Docker socket: fewer moving parts.
- Alert thresholds calibrated with replayed data, not guessed.

## Known limitations

- Grafana, Alertmanager, the Pushgateway and Airflow run in Docker Compose next to the cluster. In
  a real deployment they would run in Kubernetes too.
- The model store is a folder mounted into the cluster node. A real system would use object storage.
- The API has no authentication and no rate limit; one cluster node, one Airflow process, no backups.
- The drift check compares one hour of traffic with the whole training set, so it mostly reflects
  what the robots did that hour.
- The model gives the average speed of one second, not the speed at every instant, so it is not a
  replacement for the odometry on the robot.
- The dataset has three robots, and the "new robot" only walks.

## Layout

```
configs/      one yaml per environment
src/g1speed/  data, features, ingest, featurize, train, publish, model_store, acceptance,
              api, batch_score, drift, checks, settings
dags/         training, batch scoring, drift check
infra/        docker images, compose files, kubernetes manifests, prometheus, alerts, grafana
scripts/      arrive (robots uploading), replay (a robot talking to the api), load test, chaos monkey
tests/        unit tests and integration tests
experiments/  the new-robot test, learning curve, sensor groups, comparison with the paper
```
