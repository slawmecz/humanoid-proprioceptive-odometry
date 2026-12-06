# this file decides if a candidate model may go live and copies it into a model store
# a model store is a folder with one subfolder per version and a current.txt pointing to the live one
import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np

from g1speed.settings import load_settings

log = logging.getLogger(__name__)


def current_version(store):
    pointer = Path(store) / "current.txt"
    if not pointer.exists():
        return None
    return pointer.read_text().strip()


def current_dir(store):
    version = current_version(store)
    return None if version is None else Path(store) / version


def read_metrics(model_dir):
    return json.loads((Path(model_dir) / "metrics.json").read_text())


def mean_error(metrics):
    return float(np.mean(metrics["mae_full"]))


def is_better(candidate_dir, store):
    # the gate: a candidate must beat the simple baseline and the model that is live now
    candidate = read_metrics(candidate_dir)
    if mean_error(candidate) >= float(np.mean(candidate["mae_baseline"])):
        log.info("candidate %s does not beat the baseline", candidate["version"])
        return False
    live = current_dir(store)
    if live is not None and mean_error(candidate) >= mean_error(read_metrics(live)):
        log.info("candidate %s is not better than the live model", candidate["version"])
        return False
    return True


def set_current(store, version):
    # write the pointer in one atomic step, readers see the old or the new version, never a broken one
    tmp = Path(store) / "current.txt.tmp"
    tmp.write_text(version)
    os.replace(tmp, Path(store) / "current.txt")


def copy_version(model_dir, store):
    version = read_metrics(model_dir)["version"]
    target = Path(store) / version
    if not target.exists():
        tmp = Path(store) / (version + "_tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(model_dir, tmp)
        os.replace(tmp, target)
    return version


def publish(candidate_dir, store):
    if not is_better(candidate_dir, store):
        return False
    Path(store).mkdir(parents=True, exist_ok=True)
    version = copy_version(candidate_dir, store)
    set_current(store, version)
    log.info("published %s to %s", version, store)
    return True


def promote(from_store, to_store):
    # acceptance -> production: copy the live acceptance model, no new decision here
    live = current_dir(from_store)
    Path(to_store).mkdir(parents=True, exist_ok=True)
    version = copy_version(live, to_store)
    set_current(to_store, version)
    log.info("promoted %s from %s to %s", version, from_store, to_store)
    return version


def candidate_dir(settings):
    store = Path(settings["work_dir"]) / "models" / "candidate"
    return store / current_version(store)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    publish(candidate_dir(settings), settings["model_store"])
