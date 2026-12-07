PY = .venv/bin/python
export PYTHONPATH = src
export APP_ENV ?= dev

setup:
	python3 -m venv .venv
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

arrive:
	$(PY) scripts/arrive.py 4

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

# integration tests: fake data -> pipeline -> api -> prometheus, then pytest against the running stack
compose-test:
	docker compose -f infra/compose.test.yaml up -d --wait api prometheus
	docker compose -f infra/compose.test.yaml run --rm tests; status=$$?; \
	docker compose -f infra/compose.test.yaml down -v; exit $$status
