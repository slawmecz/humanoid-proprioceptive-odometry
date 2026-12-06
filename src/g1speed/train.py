# this file is the training task: fit the speed models, pick the best settings and write a
# candidate model folder. publish.py decides later if the candidate may go live
import json
import logging
import os
import shutil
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
PSI_BINS = 10


def load_features(settings):
    files = sorted(featurize.features_dir(settings).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files])


def split_train_validation(table, settings):
    # the test robot never goes in. validation = whole sessions, never random windows
    is_test = pl.any_horizontal([pl.col("clip").str.starts_with(p) for p in settings["test_prefixes"]])
    is_val = pl.col("session").is_in(settings["validation_sessions"])
    usable = table.filter(~is_test)
    return usable.filter(~is_val), usable.filter(is_val)


def fit_models(x, y, setting):
    # one small model per direction (forward, sideways, up)
    models = []
    for axis in range(len(TARGETS)):
        model = HistGradientBoostingRegressor(random_state=0, **setting)
        models.append(model.fit(x, y[:, axis]))
    return models


def predict(models, x):
    return np.column_stack([m.predict(x) for m in models])


def mae_per_axis(y, pred):
    return np.abs(y - pred).mean(axis=0).tolist()


def select_models(train, val, feature_cols, settings_list):
    # try every setting, keep the one with the lowest mean error on the validation recordings
    x_train, y_train = train.select(feature_cols).to_numpy(), train.select(TARGETS).to_numpy()
    x_val, y_val = val.select(feature_cols).to_numpy(), val.select(TARGETS).to_numpy()
    tried, best = [], None
    for setting in settings_list:
        models = fit_models(x_train, y_train, setting)
        mae = mae_per_axis(y_val, predict(models, x_val))
        tried.append({"setting": setting, "mae": mae})
        log.info("setting %s -> validation mae %s", setting, np.round(mae, 3))
        if best is None or np.mean(mae) < np.mean(best["mae"]):
            best = {"setting": setting, "mae": mae, "models": models}
    return best, tried


def baseline_mae(train, val):
    # the simplest guess: always the average speed of the training data
    mean = train.select(TARGETS).to_numpy().mean(axis=0)
    return mae_per_axis(val.select(TARGETS).to_numpy(), np.tile(mean, (val.height, 1)))


def bin_edges(table, cols):
    # the training distribution of every column, used later for the drift check (psi)
    quantiles = np.linspace(0, 1, PSI_BINS + 1)
    return {col: np.quantile(table[col].to_numpy(), quantiles).tolist() for col in cols}


def save_candidate(folder, best_full, best_imu, stats, metrics, settings):
    # written to a temp folder first and renamed at the end, so a half written model is never seen
    tmp = folder.with_name(folder.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    joblib.dump(best_full["models"], tmp / "model_full.joblib")
    joblib.dump(best_imu["models"], tmp / "model_imu.joblib")
    feature_info = {
        "window_frames": settings["window_frames"],
        "stride_frames": settings["stride_frames"],
        "full": features.feature_names(),
        "imu": features.feature_names(with_joints=False),
    }
    (tmp / "features.json").write_text(json.dumps(feature_info))
    (tmp / "stats.json").write_text(json.dumps(stats))
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=1))
    os.replace(tmp, folder)


def train_main(settings):
    table = load_features(settings)
    train, val = split_train_validation(table, settings)
    log.info("train windows %d, validation windows %d", train.height, val.height)
    full_cols, imu_cols = features.feature_names(), features.feature_names(with_joints=False)
    best_full, tried = select_models(train, val, full_cols, settings["model_settings"])
    best_imu, _ = select_models(train, val, imu_cols, [best_full["setting"]])
    pred_cols = [f"pred_{t}" for t in TARGETS]
    preds = predict(best_full["models"], train.select(full_cols).to_numpy())
    with_preds = train.with_columns([pl.Series(c, preds[:, i]) for i, c in enumerate(pred_cols)])
    stats = bin_edges(with_preds, full_cols + pred_cols)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics = {
        "version": version,
        "setting": best_full["setting"],
        "mae_full": best_full["mae"],
        "mae_imu": best_imu["mae"],
        "mae_baseline": baseline_mae(train, val),
        "tried": tried,
        "train_windows": train.height,
        "validation_windows": val.height,
        "train_clips": sorted(train["clip"].unique().to_list()),
    }
    folder = Path(settings["work_dir"]) / "models" / "candidate" / version
    save_candidate(folder, best_full, best_imu, stats, metrics, settings)
    (folder.parent / "current.txt").write_text(version)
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
    train_main(load_settings())
