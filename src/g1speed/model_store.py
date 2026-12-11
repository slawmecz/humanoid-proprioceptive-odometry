# this file knows how a model store looks: one folder per model version and a current.txt
# that points to the live version. the pipeline writes here, the api and the batch job read
import json
import os
import shutil
from pathlib import Path

import joblib


def current_version(store):
    pointer = Path(store) / "current.txt"
    if not pointer.exists():
        return None
    return pointer.read_text().strip()  # strip drops a newline at the end, e.g. from an editor


def current_dir(store):
    version = current_version(store)
    return None if version is None else Path(store) / version


def read_metrics(model_dir):
    return json.loads((Path(model_dir) / "metrics.json").read_text())


def set_current(store, version):
    # the pointer is replaced in one atomic step: readers see the old or the new version, never half
    tmp = Path(store) / "current.txt.tmp"
    tmp.write_text(version)
    os.replace(tmp, Path(store) / "current.txt")


def copy_version(model_dir, store):
    version = read_metrics(model_dir)["version"]
    target = Path(store) / version
    # a version that is already in the store is not copied again (promote may run twice).
    # the copy goes to a temp folder first and is renamed when complete
    if not target.exists():
        tmp = Path(store) / (version + "_tmp")
        shutil.rmtree(tmp, ignore_errors=True)  # a leftover of a copy that crashed halfway, if any
        shutil.copytree(model_dir, tmp)
        os.replace(tmp, target)
    return version


def load_model(store):
    # everything the api needs, loaded once: both models and the feature settings they were trained with
    folder = current_dir(store)
    return {
        "version": folder.name,
        "full": joblib.load(folder / "model_full.joblib"),
        "imu": joblib.load(folder / "model_imu.joblib"),
        "features": json.loads((folder / "features.json").read_text()),
    }
