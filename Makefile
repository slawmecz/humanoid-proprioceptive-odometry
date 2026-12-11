# ?= sets the value only when it is not given already (on the command line or in the environment)
PYTHON ?= python3          # the interpreter that makes the venv, e.g. make setup PYTHON=python3.12
PY ?= .venv/bin/python
# export = every recipe below gets it as environment variable; src so python finds g1speed
export PYTHONPATH = src
export APP_ENV ?= dev

# a fresh venv with all the packages (-q = less output, -r = install the list in that file)
setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -q -r requirements.txt -r requirements-api.txt -r requirements-dev.txt

# the unit tests under coverage, then the report with the lines no test ran
test:
	$(PY) -m coverage run -m pytest -q tests
	$(PY) -m coverage report

# ruff formats the code, isort sorts the imports
format:
	$(PY) -m ruff format .
	$(PY) -m isort .

# the pipeline by hand on the laptop, same tasks as the airflow dag
# (python -c runs the code in the quotes)
download:
	$(PY) -c "from g1speed import data; data.download_raw('data/raw')"

# 12 recordings = a few per session (arrive.py spreads them): with one per session the first model
# does not beat the baseline in the cross-validation and the publish gate refuses it
arrive:
	$(PY) scripts/arrive.py 12

pipeline:
	$(PY) -m g1speed.ingest
	$(PY) -m g1speed.featurize
	$(PY) -m g1speed.train
	$(PY) -m g1speed.publish

# --factory: uvicorn calls create_app() to build the app
api:
	$(PY) -m uvicorn g1speed.api:create_app --factory --port 8000

# docker
# -f = which dockerfile, -t = name:tag of the image, . = the repo is the build context
build:
	docker build -f infra/docker/Dockerfile.api -t g1speed:latest .
	docker build -f infra/docker/Dockerfile.airflow -t g1speed-airflow:latest .

# the batch side and the monitoring tools outside kubernetes
# AIRFLOW_UID=$$(id -u) = my user id ($$ is one $ for the shell), compose gives it to airflow.
# up -d = in the background, --wait = only return when the containers are healthy
stack-up:
	mkdir -p work data/landing    # before compose: a mounted folder that does not exist yet is made by docker as root
	AIRFLOW_UID=$$(id -u) docker compose -f infra/compose.yaml up -d --wait

stack-down:
	docker compose -f infra/compose.yaml down

# kubernetes with kind: the api in acc and prod, prometheus in monitoring
# sed puts the real repo path in for REPO_DIR (| as separator because the path has slashes).
# the configmap: --dry-run=client -o yaml only prints it, apply -f - reads it from the pipe,
# so a second run updates it instead of failing with "already exists"
cluster-up:
	mkdir -p work/models
	sed "s|REPO_DIR|$(CURDIR)|" infra/k8s/kind-config.yaml > work/kind-config.yaml
	kind create cluster --name g1speed --config work/kind-config.yaml
	kubectl apply -f infra/k8s/namespaces.yaml
	kubectl -n monitoring create configmap prometheus-config \
		--from-file=infra/telemetry/prometheus.yml --from-file=infra/telemetry/alerts.yml \
		--dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f infra/k8s/prometheus.yaml

cluster-down:
	kind delete cluster --name g1speed

# copies the local image into the kind node, the pods find it there without a registry
load-image:
	kind load docker-image g1speed:latest --name g1speed

# apply = create or update what is in the yaml files, rollout status waits until the new pods are ready
deploy-acc:
	kubectl -n acc apply -f infra/k8s/config-acc.yaml -f infra/k8s/api.yaml -f infra/k8s/service-acc.yaml
	kubectl -n acc rollout status deployment/speed-api

deploy-prod:
	kubectl -n prod apply -f infra/k8s/config-prod.yaml -f infra/k8s/api.yaml -f infra/k8s/service-prod.yaml
	kubectl -n prod rollout status deployment/speed-api

# load test from inside the cluster: 20 robots, one request per second each, for 30 seconds
# kubectl run = one pod: --rm deletes it after, -i shows its output, --restart=Never runs it once,
# IfNotPresent = use the image kind already has, everything after -- is the command in the pod
load-test:
	kubectl -n prod run load-test --rm -i --restart=Never --image=g1speed:latest --image-pull-policy=IfNotPresent \
		-- python scripts/load_test.py http://speed-api:8000 20 30

# one robot talking to the production api, e.g. make replay CLIP=data/landing/10871_humanoid_20260505_172431
# localhost:8080 = the prod service (see kind-config.yaml), 20 = requests per second
replay:
	$(PY) scripts/replay.py $(CLIP) http://localhost:8080 20

# the accepted model goes to production: copy it to the prod store, then roll the pods one by one
# (the first time this also creates the prod deployment)
promote:
	$(PY) -c "from g1speed import publish; publish.promote('work/models/acc', 'work/models/prod')"
	kubectl -n prod apply -f infra/k8s/config-prod.yaml -f infra/k8s/api.yaml -f infra/k8s/service-prod.yaml
	kubectl -n prod rollout restart deployment/speed-api
	kubectl -n prod rollout status deployment/speed-api

# integration tests: fake data -> pipeline -> api -> prometheus, then pytest against the running stack
# (--no-deps: the stack is already up, a second pipeline run would only find the same model and skip)
# up api prometheus also starts what they depend on (the pipeline first). status=$$? keeps the
# test result, so down -v (also deletes the volume) always runs and make still fails on a failed test
compose-test:
	docker compose -f infra/compose.test.yaml up -d --wait api prometheus
	docker compose -f infra/compose.test.yaml run --rm --no-deps tests; status=$$?; \
	docker compose -f infra/compose.test.yaml down -v; exit $$status
