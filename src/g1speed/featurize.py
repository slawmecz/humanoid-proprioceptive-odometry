# this file is the second pipeline task: one parquet file with window features per recording
# a clip that already has its parquet file is skipped, so a rerun only does the new ones
import logging
import os
from pathlib import Path

import polars as pl

from g1speed import data, features, ingest
from g1speed.settings import load_settings

log = logging.getLogger(__name__)


def features_dir(settings):
    return Path(settings["work_dir"]) / "features"


def clip_session(clip_name):
    # "10871_humanoid_20260505_172431" -> robot 10871, session 10871_humanoid_20260505
    parts = clip_name.split("_")
    return parts[0], "_".join(parts[:3])


def featurize_clip(clip_dir, settings):
    clip = data.load_clip(clip_dir)
    frames = features.frames_table(clip["imu"], clip["joints"], clip["velocity"], clip["time_ns"])
    table = features.window_features(frames, settings["window_frames"], settings["stride_frames"])
    # a hole in the recording inside a window would mix two different moments, drop those
    table = table.filter(pl.col("gap_ms") <= settings["max_gap_ms"])
    robot, session = clip_session(clip_dir.name)
    # pl.lit = the same value in every row: which clip, robot and session each window comes from
    return table.with_columns(clip=pl.lit(clip_dir.name), robot=pl.lit(robot), session=pl.lit(session))


def write_parquet(table, target):
    # write next to the target and rename, so nobody ever reads a half written file
    tmp = target.with_suffix(".tmp")
    table.write_parquet(tmp)
    os.replace(tmp, target)


def featurize(settings):
    out_dir = features_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for clip_dir in ingest.good_clips(settings):
        target = out_dir / f"{clip_dir.name}.parquet"
        if target.exists():
            continue
        write_parquet(featurize_clip(clip_dir, settings), target)
        done += 1
    log.info("featurized %d new clips", done)
    return done


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    featurize(load_settings())
