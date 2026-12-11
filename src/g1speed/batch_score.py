# this file is the batch serving mode: estimate the speed for whole recordings with the live model
# one parquet file per recording goes to work/scores, with the true speed next to it when we have it
import logging
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import featurize, ingest, model_store, train
from g1speed.settings import load_settings

log = logging.getLogger(__name__)


def scores_dir(settings):
    return Path(settings["work_dir"]) / "scores"


def score_clip(model, clip_dir, settings):
    table = featurize.featurize_clip(clip_dir, settings)
    x = table.select(model["features"]["full"]).to_numpy()
    # a clip shorter than one window has nothing to score: then an empty array, 0 rows x 3 columns
    preds = train.predict(model["full"], x) if len(x) > 0 else np.zeros((0, len(train.TARGETS)))
    pred_cols = [pl.Series(f"pred_{t}", preds[:, i]) for i, t in enumerate(train.TARGETS)]
    keep = ["clip", "end_frame"] + train.TARGETS
    # the model version in every row, so we know later which model made these numbers
    return table.select(keep).with_columns(pred_cols).with_columns(model_version=pl.lit(model["version"]))


def batch_score(settings):
    if model_store.current_version(settings["model_store"]) is None:
        # the nightly scoring can run before the first model was ever published, that is not an error
        log.info("no live model yet, nothing to score")
        return 0
    model = model_store.load_model(settings["model_store"])
    out_dir = scores_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for clip_dir in ingest.good_clips(settings):
        target = out_dir / f"{clip_dir.name}.parquet"
        if target.exists():
            continue
        featurize.write_parquet(score_clip(model, clip_dir, settings), target)
        done += 1
    log.info("scored %d new clips with model %s", done, model["version"])
    return done


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    batch_score(load_settings())
