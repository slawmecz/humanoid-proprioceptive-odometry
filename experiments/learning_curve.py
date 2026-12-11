# experiment: how much labelled recording does the model need?
# the 7 cross-validation folds stay the same, only the training side shrinks: every training
# recording keeps its first 5 %, 10 %, ... of windows, so the mix of motions stays the same and
# the held-out sessions never change. the test robot stays out, as always
# usage: python experiments/learning_curve.py
import json
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
FRAMES_PER_MINUTE = 200 * 60
FRACTIONS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


def first_part_of_every_clip(table, fraction):
    # keep the first windows of each recording, in time order
    kept = []
    for clip in table["clip"].unique().to_list():
        rows = table.filter(pl.col("clip") == clip).sort("end_frame")
        kept.append(rows.head(max(1, int(rows.height * fraction))))
    return pl.concat(kept)


def main():
    settings = load_settings()
    dev = train.development_data(train.load_features(settings), settings)
    cols = features.feature_names()
    setting = settings["model_settings"][1]  # the winner of the model selection (lr 0.05)
    curve = []
    for fraction in FRACTIONS:
        per_session, minutes = [], []
        for _, part, held_out in train.leave_one_session_out(dev):
            small = first_part_of_every_clip(part, fraction)
            # the windows overlap, every window adds one stride of new frames
            minutes.append(small.height * settings["stride_frames"] / FRAMES_PER_MINUTE)
            models = train.fit_models(
                small.select(cols).to_numpy(), small.select(train.TARGETS).to_numpy(), setting
            )
            pred = train.predict(models, held_out.select(cols).to_numpy())
            per_session.append(train.mae_per_axis(held_out.select(train.TARGETS).to_numpy(), pred))
        mae = np.mean(per_session, axis=0).tolist()
        curve.append({"fraction": fraction, "minutes": round(float(np.mean(minutes)), 1), "mae": mae})
        print(f"{fraction:5.0%} of every recording = {np.mean(minutes):5.1f} min -> mae {np.round(mae, 3)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "learning_curve.json").write_text(json.dumps(curve, indent=1))


if __name__ == "__main__":
    main()
