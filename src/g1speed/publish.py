# this file decides if a candidate model may go live and puts it into a model store
# acceptance gets it first (publish), production only after that (promote)
import logging
import sys
from pathlib import Path

import numpy as np

from g1speed import model_store
from g1speed.settings import load_settings

log = logging.getLogger(__name__)


def mean_error(metrics):
    return float(np.mean(metrics["mae_full"]))


def is_better(candidate_dir, store):
    # the gate: a candidate must beat the simple baseline and the model that is live now
    candidate = model_store.read_metrics(candidate_dir)
    if mean_error(candidate) >= float(np.mean(candidate["mae_baseline"])):
        log.info("candidate %s does not beat the baseline", candidate["version"])
        return False
    live = model_store.current_dir(store)
    if live is not None and mean_error(candidate) >= mean_error(model_store.read_metrics(live)):
        log.info("candidate %s is not better than the live model", candidate["version"])
        return False
    return True


def publish(candidate_dir, store):
    if not is_better(candidate_dir, store):
        return False
    Path(store).mkdir(parents=True, exist_ok=True)
    version = model_store.copy_version(candidate_dir, store)
    model_store.set_current(store, version)
    log.info("published %s to %s", version, store)
    return True


def promote(from_store, to_store):
    # acceptance -> production: copy the live acceptance model, no new decision here
    live = model_store.current_dir(from_store)
    Path(to_store).mkdir(parents=True, exist_ok=True)
    version = model_store.copy_version(live, to_store)
    model_store.set_current(to_store, version)
    log.info("promoted %s from %s to %s", version, from_store, to_store)
    return version


def candidate_dir(settings):
    store = Path(settings["work_dir"]) / "models" / "candidate"
    return store / model_store.current_version(store)  # the newest candidate, train.py writes current.txt


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    # exit code 99 makes airflow mark this task and the ones after it as skipped:
    # a refused candidate is normal, not a failure
    sys.exit(0 if publish(candidate_dir(settings), settings["model_store"]) else 99)
