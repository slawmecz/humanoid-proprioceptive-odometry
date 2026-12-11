# this file is the hourly drift check: do the live requests still look like the training data?
# it reads the request logs the api writes, compares them with the training distribution of the
# live model (psi) and pushes the numbers to prometheus through the pushgateway
import json
import logging
import time
from pathlib import Path

import numpy as np
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from g1speed import checks, model_store, train
from g1speed.settings import load_settings

log = logging.getLogger(__name__)
HOURS_BACK = 1


def recent_records(request_dir, hours_back=HOURS_BACK):
    # the api writes one file per pod and hour, take the files touched in the last hours
    oldest = time.time() - hours_back * 3600  # now in seconds since 1970, minus the hours
    records = []
    for path in sorted(Path(request_dir).glob("*.jsonl")):
        if path.stat().st_mtime >= oldest:  # st_mtime = when the file was last written
            records += [json.loads(line) for line in path.read_text().splitlines()]
    return records


def drift_scores(records, stats):
    # one psi per feature (full-model requests only, the backup model has fewer features) and one
    # per predicted speed axis
    full = [r for r in records if r["model"] == "full"]
    scores = {"live_requests": len(records), "full_requests": len(full)}
    # {feature name: psi} for every feature, the pred_ columns are done below
    feature_psi = {
        name: checks.psi(stats[name], [r["features"][name] for r in full])
        for name in stats
        if not name.startswith("pred_")
    }
    worst = max(feature_psi, key=feature_psi.get)  # the name with the highest psi
    # one hour of a few robots never covers all motions of the training set, so single features
    # always look shifted. the mean over all features is what the alert looks at, the worst one is info
    scores["mean_feature_psi"] = float(np.mean(list(feature_psi.values())))
    scores["max_feature_psi"] = feature_psi[worst]
    scores["worst_feature"] = worst
    for i, target in enumerate(train.TARGETS):
        scores[f"prediction_psi_{target}"] = checks.psi(
            stats[f"pred_{target}"], [r["speed"][i] for r in records]
        )
    return scores


def push_scores(scores, gateway_url, env):
    # every number becomes one gauge in a fresh registry, so the pushgateway holds exactly this
    # run's values. the text fields (worst_feature) only go to the log
    registry = CollectorRegistry()
    for name, value in scores.items():
        if isinstance(value, (int, float)):
            Gauge(f"g1speed_drift_{name}", "drift check result", ["env"], registry=registry).labels(
                env=env
            ).set(value)
    # job = the group on the pushgateway, every push replaces what this job pushed before
    push_to_gateway(gateway_url, job="g1speed_drift", registry=registry)


def drift_check(settings):
    live = model_store.current_dir(settings["model_store"])
    if live is None:
        # the hourly check can run before the first model was ever published, that is not an error
        log.info("no live model yet, nothing to check")
        return None
    stats = json.loads((live / "stats.json").read_text())
    records = recent_records(Path(settings["work_dir"]) / "requests")
    if not records:
        # push only the count: the pushgateway then drops the old psi values instead of showing stale ones
        push_scores({"live_requests": 0}, settings["pushgateway_url"], settings["env"])
        log.info("no requests in the last %d hour(s), nothing to check", HOURS_BACK)
        return None
    scores = drift_scores(records, stats)
    push_scores(scores, settings["pushgateway_url"], settings["env"])
    log.info("drift: %s", scores)
    return scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    drift_check(load_settings())
