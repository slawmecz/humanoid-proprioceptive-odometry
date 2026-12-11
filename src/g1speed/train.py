# this file is the training task: fit the speed models, pick the best settings and write a
# candidate model folder. publish.py decides later if the candidate may go live
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from g1speed import features, featurize
from g1speed.settings import load_settings

log = logging.getLogger(__name__)
TARGETS = features.VEL_COLS
PSI_BINS = 10  # drift check: 10 bins, each holds 10 % of the training values


def load_features(settings):
    files = sorted(featurize.features_dir(settings).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files])  # all clips in one table, one under the other


def development_data(table, settings):
    # everything except the test recordings. the test robot never goes into training or selection
    # any_horizontal = true when any of the conditions is true for that row (an "or")
    is_test = pl.any_horizontal([pl.col("clip").str.starts_with(p) for p in settings["test_prefixes"]])
    return table.filter(~is_test)  # ~ = not


def leave_one_session_out(dev):
    # cross-validation folds: hold out one whole recording session at a time, never random windows,
    # because neighbouring windows overlap and look almost the same
    for session in sorted(dev["session"].unique().to_list()):
        held_out = pl.col("session") == session
        # yield hands one fold at a time to the caller's for loop: name, training part, held-out part
        yield session, dev.filter(~held_out), dev.filter(held_out)


def fit_models(x, y, setting, seed=0):
    # one small model per direction (forward, sideways, up)
    models = []
    for axis in range(len(TARGETS)):
        # gradient boosting: small trees one after another, each fixes the errors of the ones before.
        # hist = values are put into 255 bins first, that makes it fast. **setting = dict as keyword args
        # note: sklearn turns on early stopping by itself above 10,000 rows (it then holds out a random
        # 10 %). we have at most 7,397 windows, so it stays off; with more data set early_stopping=False
        model = HistGradientBoostingRegressor(random_state=seed, **setting)  # same seed = same model
        models.append(model.fit(x, y[:, axis]))  # y[:, axis] = one column of the speed
    return models


def predict(models, x):
    return np.column_stack([m.predict(x) for m in models])  # side by side: one column per axis


def mae_per_axis(y, pred):
    return np.abs(y - pred).mean(axis=0).tolist()  # axis=0 = mean over the rows, one number per axis


def cross_validate(dev, feature_cols, setting, seed=0):
    # error of one setting: fit on all sessions but one, score the held-out one, repeat for every
    # session. returns the mean over the sessions (every session counts the same) and the per-session errors
    per_session = {}
    for session, train, held_out in leave_one_session_out(dev):
        models = fit_models(
            train.select(feature_cols).to_numpy(), train.select(TARGETS).to_numpy(), setting, seed
        )
        per_session[session] = mae_per_axis(
            held_out.select(TARGETS).to_numpy(), predict(models, held_out.select(feature_cols).to_numpy())
        )
    return np.mean(list(per_session.values()), axis=0).tolist(), per_session


def select_models(dev, feature_cols, settings_list):
    # try every setting with cross-validation, keep the best one and refit it on all development data
    tried, best = [], None
    for setting in settings_list:
        mae, per_session = cross_validate(dev, feature_cols, setting)
        tried.append({"setting": setting, "mae": mae, "per_session": per_session})
        log.info("setting %s -> cross-validation mae %s", setting, np.round(mae, 3))
        if best is None or np.mean(mae) < np.mean(best["mae"]):  # lowest mean over x y z wins
            best = {"setting": setting, "mae": mae, "per_session": per_session}
    best["models"] = fit_models(
        dev.select(feature_cols).to_numpy(), dev.select(TARGETS).to_numpy(), best["setting"]
    )
    return best, tried


def baseline_mae(dev):
    # the simplest guess: always the average speed of the training sessions, scored the same way
    per_session = []
    for _, train, held_out in leave_one_session_out(dev):
        mean = train.select(TARGETS).to_numpy().mean(axis=0)
        # np.tile repeats the mean row once for every held-out window
        per_session.append(
            mae_per_axis(held_out.select(TARGETS).to_numpy(), np.tile(mean, (held_out.height, 1)))
        )
    return np.mean(per_session, axis=0).tolist()


def bin_edges(table, cols):
    # the training distribution of every column, used later for the drift check (psi)
    quantiles = np.linspace(0, 1, PSI_BINS + 1)  # 0, 0.1, ..., 1: the 11 edges of 10 bins
    # np.quantile gives the value below which 0 %, 10 %, ... 100 % of the training data lies
    return {col: np.quantile(table[col].to_numpy(), quantiles).tolist() for col in cols}


def save_candidate(folder, best_full, best_imu, stats, metrics, settings):
    # written to a temp folder first and renamed at the end, so a half written model is never seen
    tmp = folder.with_name(folder.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)  # a leftover of a run that crashed, if there is one
    tmp.mkdir(parents=True)
    # joblib saves python objects to a file (like pickle, better with big numpy arrays)
    joblib.dump(best_full["models"], tmp / "model_full.joblib")
    joblib.dump(best_imu["models"], tmp / "model_imu.joblib")
    feature_info = {
        "window_frames": settings["window_frames"],
        "stride_frames": settings["stride_frames"],
        "full": features.feature_names(),
        "imu": features.imu_feature_names(),
    }
    (tmp / "features.json").write_text(json.dumps(feature_info))
    (tmp / "stats.json").write_text(json.dumps(stats))
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=1))
    os.replace(tmp, folder)


def train_main(settings):
    dev = development_data(load_features(settings), settings)
    sessions = sorted(dev["session"].unique().to_list())
    log.info("development windows %d in %d sessions", dev.height, len(sessions))
    full_cols, imu_cols = features.feature_names(), features.imu_feature_names()
    best_full, tried = select_models(dev, full_cols, settings["model_settings"])
    # the backup model gets the setting that won for the full model, no second search
    best_imu, _ = select_models(dev, imu_cols, [best_full["setting"]])
    # the training distribution of every feature and of the predictions: the drift check
    # compares the live requests against these bins later
    pred_cols = [f"pred_{t}" for t in TARGETS]
    preds = predict(best_full["models"], dev.select(full_cols).to_numpy())
    # the predictions as 3 extra columns: pred_vel_x, pred_vel_y, pred_vel_z
    with_preds = dev.with_columns([pl.Series(c, preds[:, i]) for i, c in enumerate(pred_cols)])
    stats = bin_edges(with_preds, full_cols + pred_cols)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")  # e.g. 20261211_020000, sorts by time
    metrics = {
        "version": version,
        "setting": best_full["setting"],
        "mae_full": best_full["mae"],
        "mae_full_per_session": best_full["per_session"],
        "mae_imu": best_imu["mae"],
        "mae_baseline": baseline_mae(dev),
        "tried": tried,
        "train_windows": dev.height,
        "sessions": sessions,
        "train_clips": sorted(dev["clip"].unique().to_list()),
    }
    folder = Path(settings["work_dir"]) / "models" / "candidate" / version
    save_candidate(folder, best_full, best_imu, stats, metrics, settings)
    (folder.parent / "current.txt").write_text(version)  # the newest candidate, publish.py reads this
    log.info(
        "candidate %s: mae full %s, imu %s, baseline %s",
        version,
        np.round(metrics["mae_full"], 3),
        np.round(metrics["mae_imu"], 3),
        np.round(metrics["mae_baseline"], 3),
    )
    return folder


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    if not list(featurize.features_dir(settings).glob("*.parquet")):
        # fresh install: airflow starts the missed 02:00 run right away, before any recording arrived.
        # no data yet is not a failure, 99 = airflow's skip code (same as in publish.py)
        log.info("no recordings yet, nothing to train")
        sys.exit(99)
    train_main(settings)
