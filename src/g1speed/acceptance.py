# this file is the acceptance check: before a model goes to production we make sure the accepted
# model loads, answers finite numbers on real windows and is fast enough (95% under 200 ms)
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import featurize, model_store
from g1speed.settings import load_settings

log = logging.getLogger(__name__)
N_WINDOWS = 100  # windows to time, enough for a p95
MAX_P95_SECONDS = 0.2


def acceptance_check(settings):
    model = model_store.load_model(settings["model_store"])
    # max() of the paths = the last file name in alphabetical order (robot number, motion, date)
    newest = max(featurize.features_dir(settings).glob("*.parquet"))
    x = pl.read_parquet(newest).select(model["features"]["full"]).head(N_WINDOWS).to_numpy()
    times, finite = [], True
    # one window at a time, the way the api does it, and the time of every answer
    for row in x:
        start = time.perf_counter()
        # reshape(1, -1) makes a table with one row, -1 = numpy works out the number of columns
        speed = [m.predict(row.reshape(1, -1))[0] for m in model["full"]]
        times.append(time.perf_counter() - start)
        finite = finite and bool(np.isfinite(speed).all())  # stays False after one nan or inf answer
    p95 = float(np.percentile(times, 95))  # p95 = 95 % of the answers are faster than this
    result = {
        "version": model["version"],
        "windows": len(x),
        "p95_seconds": p95,
        "finite": finite,
        "ok": finite and p95 < MAX_P95_SECONDS,
    }
    out = Path(settings["work_dir"]) / "acceptance"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model['version']}.json").write_text(json.dumps(result))
    log.info("acceptance of %s: %s", model["version"], result)
    return result["ok"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # exit code 1 fails the airflow task, so the dag run counts as failed and the alert fires
    sys.exit(0 if acceptance_check(load_settings()) else 1)
