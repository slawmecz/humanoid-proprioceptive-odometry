PYTHON ?= python3          # the interpreter that makes the venv, e.g. make setup PYTHON=python3.12
PY ?= .venv/bin/python
export PYTHONPATH = src
export APP_ENV ?= dev

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -q -r requirements.txt -r requirements-api.txt -r requirements-dev.txt

test:
	$(PY) -m coverage run -m pytest -q tests
	$(PY) -m coverage report

format:
	$(PY) -m ruff format .
	$(PY) -m isort .

# the pipeline by hand on the laptop, same tasks as the airflow dag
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

api:
	$(PY) -m uvicorn g1speed.api:create_app --factory --port 8000

# docker
build:
	docker build -f infra/docker/Dockerfile.api -t g1speed:latest .
	docker build -f infra/docker/Dockerfile.airflow -t g1speed-airflow:latest .

# the batch side and the monitoring tools outside kubernetes
stack-up:
	mkdir -p work data/landing    # before compose: a mounted folder that does not exist yet is made by docker as root
	AIRFLOW_UID=$$(id -u) docker compose -f infra/compose.yaml up -d --wait

stack-down:
	docker compose -f infra/compose.yaml down

# kubernetes with kind: the api in acc and prod, prometheus in monitoring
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

load-image:
	kind load docker-image g1speed:latest --name g1speed

deploy-acc:
	kubectl -n acc apply -f infra/k8s/config-acc.yaml -f infra/k8s/api.yaml -f infra/k8s/service-acc.yaml
	kubectl -n acc rollout status deployment/speed-api

deploy-prod:
	kubectl -n prod apply -f infra/k8s/config-prod.yaml -f infra/k8s/api.yaml -f infra/k8s/service-prod.yaml
	kubectl -n prod rollout status deployment/speed-api

# load test from inside the cluster: 20 robots, one request per second each, for 30 seconds
load-test:
	kubectl -n prod run load-test --rm -i --restart=Never --image=g1speed:latest --image-pull-policy=IfNotPresent \
		-- python scripts/load_test.py http://speed-api:8000 20 30

# one robot talking to the production api, e.g. make replay CLIP=data/landing/10871_humanoid_20260505_172431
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
compose-test:
	docker compose -f infra/compose.test.yaml up -d --wait api prometheus
	docker compose -f infra/compose.test.yaml run --rm --no-deps tests; status=$$?; \
	docker compose -f infra/compose.test.yaml down -v; exit $$status
