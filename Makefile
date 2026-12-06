PY = .venv/bin/python
export PYTHONPATH = src
export APP_ENV ?= dev

setup:
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt

test:
	$(PY) -m coverage run -m pytest -q
	$(PY) -m coverage report

format:
	$(PY) -m ruff format .
	$(PY) -m isort .

# the pipeline by hand, same tasks as the airflow dag
download:
	$(PY) -c "from g1speed import data; data.download_raw('data/raw')"

arrive:
	$(PY) scripts/arrive.py 4

pipeline:
	$(PY) -m g1speed.ingest
	$(PY) -m g1speed.featurize
	$(PY) -m g1speed.train
	$(PY) -m g1speed.publish
