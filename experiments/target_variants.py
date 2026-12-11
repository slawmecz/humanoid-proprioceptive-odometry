# experiment: the model predicts the average speed of a 1-second window, the paper's metric wants
# the speed at every instant. how much do we lose, and does another window design do better?
# variants: the target (average of the window, or the speed at its last frame), the window length
# and step, and extra "tail" features (the same statistics over only the newest part of the window,
# so a long window gives context and the tail gives the instant).
# scored with leave-one-session-out cross-validation and the paper's metric (error of the speed
# vector per sample): every window's prediction is given to the samples it is the newest for.
# variants already in the results file are skipped, delete the file to redo everything
# usage: python experiments/target_variants.py
import json
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import data, features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
VARIANTS = {
    "1 s window, target = window average (the pipeline)": dict(
        window=200, stride=100, target="mean", tails=[]
    ),
    "1 s window, target = speed at the last frame": dict(window=200, stride=100, target="last", tails=[]),
    "1 s window, last-frame target, timing features": dict(window=200, stride=100, target="last", tails=[50]),
    "0.5 s window every 0.1 s, last-frame target": dict(window=100, stride=20, target="last", tails=[]),
    "0.5 s window every 0.1 s, last-frame target, timing": dict(
        window=100, stride=20, target="last", tails=[50]
    ),
    "5 s window every 0.25 s, last-frame target": dict(window=1000, stride=50, target="last", tails=[]),
    "5 s window every 0.25 s, last-frame target, tails 1 s + 0.25 s": dict(
        window=1000, stride=50, target="last", tails=[200, 50]
    ),
}


def tail_aggregations(frames, tail):
    # the same statistics but only over the newest `tail` frames of the window
    aggs = []
    for col in features.IMU_COLS:
        aggs += [
            pl.col(col).tail(tail).mean().alias(f"{col}_tail{tail}_mean"),
            pl.col(col).tail(tail).std().alias(f"{col}_tail{tail}_std"),
        ]
    for j in range(features.N_JOINTS):
        aggs += [
            pl.col(f"q_{j}").tail(tail).mean().alias(f"q_{j}_tail{tail}_mean"),
            pl.col(f"dq_{j}").tail(tail).mean().alias(f"dq_{j}_tail{tail}_mean"),
        ]
    return aggs


def windows_of(clip, variant):
    frames = features.frames_table(clip["imu"], clip["joints"], clip["velocity"], clip["time_ns"])
    aggs = features.window_aggregations(frames)
    # the speed at the last frame of the window, for the last-frame target
    aggs += [pl.col(c).last().alias(f"{c}_last") for c in features.VEL_COLS]
    for tail in variant["tails"]:
        aggs += tail_aggregations(frames, tail)
    # the same window trick as features.window_features
    copies = variant["window"] // variant["stride"]
    stacked = pl.concat(
        [frames.with_columns(window=pl.col("frame") // variant["stride"] - k) for k in range(copies)]
    )
    table = stacked.filter(pl.col("window") >= 0).group_by("window").agg(aggs).sort("window")
    # full windows only, and no hole over 50 ms (max_gap_ms of the configs)
    return table.filter((pl.col("n_frames") == variant["window"]) & (pl.col("gap_ms") <= 50))


def per_sample_errors(table, preds, clip, stride):
    errors = []
    for end, pred in zip(table["end_frame"].to_list(), preds):
        true = clip["velocity"][end - stride + 1 : end + 1]
        errors.append(np.linalg.norm(true - pred, axis=1))
    return np.concatenate(errors)


def main():
    settings = load_settings()
    clips = {
        c.name: data.load_clip(c)
        for c in sorted(Path(settings["data_dir"]).iterdir())
        if (c / "spec.json").exists() and not any(c.name.startswith(p) for p in settings["test_prefixes"])
    }
    sessions = {name: "_".join(name.split("_")[:3]) for name in clips}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "target_variants.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for label, variant in VARIANTS.items():
        if label in results:
            print(f"{label:65s} per-sample AVE {results[label]['per_sample_ave']:.3f}  (saved)")
            continue
        tables = {name: windows_of(clip, variant) for name, clip in clips.items()}
        # the columns of the first table, without the bookkeeping columns and the targets
        cols = [
            c
            for c in next(iter(tables.values())).columns
            if c not in ("window", "end_frame", "gap_ms", "n_frames") and not c.startswith("vel_")
        ]
        target = [f"{c}_last" if variant["target"] == "last" else c for c in features.VEL_COLS]
        fold_errors = []
        for session in sorted(set(sessions.values())):
            train_names = [n for n in clips if sessions[n] != session]
            held = [n for n in clips if sessions[n] == session]
            x = np.vstack([tables[n].select(cols).to_numpy() for n in train_names])
            y = np.vstack([tables[n].select(target).to_numpy() for n in train_names])
            # [1] = the winner of the model selection (lr 0.05)
            models = train.fit_models(x, y, settings["model_settings"][1])
            errors = [
                per_sample_errors(
                    tables[n],
                    train.predict(models, tables[n].select(cols).to_numpy()),
                    clips[n],
                    variant["stride"],
                )
                for n in held
            ]
            fold_errors.append(float(np.concatenate(errors).mean()))
        results[label] = {
            "per_sample_ave": float(np.mean(fold_errors)),
            "per_session": fold_errors,
            "features": len(cols),
        }
        print(f"{label:65s} per-sample AVE {np.mean(fold_errors):.3f}  ({len(cols)} features)")
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
