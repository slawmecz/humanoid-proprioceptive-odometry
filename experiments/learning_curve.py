# experiment: how much labelled recording does the model need?
# train on a growing number of development clips (in time order) and check the validation
# sessions every time. the test robot stays out, as always
# usage: python experiments/learning_curve.py
import json
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
FRAMES_PER_MINUTE = 200 * 60


def main():
    settings = load_settings()
    table = train.load_features(settings)
    train_table, val_table = train.split_train_validation(table, settings)
    clips = sorted(train_table["clip"].unique().to_list())
    cols = features.feature_names()
    x_val, y_val = val_table.select(cols).to_numpy(), val_table.select(train.TARGETS).to_numpy()
    curve = []
    for n in range(1, len(clips) + 1):
        part = train_table.filter(pl.col("clip").is_in(clips[:n]))
        minutes = part.height * settings["stride_frames"] / FRAMES_PER_MINUTE
        models = train.fit_models(part.select(cols).to_numpy(), part.select(train.TARGETS).to_numpy(),
                                  settings["model_settings"][1])
        mae = train.mae_per_axis(y_val, train.predict(models, x_val))
        curve.append({"clips": n, "minutes": round(minutes, 1), "mae": mae, "mae_mean": float(np.mean(mae))})
        print(f"{n:2d} clips, {minutes:6.1f} min of data -> validation mae {np.round(mae, 3)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "learning_curve.json").write_text(json.dumps(curve, indent=1))


if __name__ == "__main__":
    main()
