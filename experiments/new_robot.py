# experiment: does the model work on a robot it has never seen?
# train on every development recording (robots 10708 and 10871), test once on robot 11083 and on
# the test clip the paper uses. this is the final test, it is run one time at the end
# usage: python experiments/new_robot.py
import json
from pathlib import Path

import numpy as np
import polars as pl

from g1speed import features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
PAPER_TEST_CLIP = "10871_humanoid_20260520_223451"
NEW_ROBOT = "11083"


def ave(y, pred):
    # the paper's metric: mean length of the error vector, in m/s
    return float(np.linalg.norm(y - pred, axis=1).mean())


def evaluate(models, cols, table):
    y = table.select(train.TARGETS).to_numpy()
    pred = train.predict(models, table.select(cols).to_numpy())
    return {"mae": train.mae_per_axis(y, pred), "ave": ave(y, pred), "windows": table.height}


def main():
    settings = load_settings()
    table = train.load_features(settings)
    is_new_robot = pl.col("robot") == NEW_ROBOT
    is_paper_test = pl.col("clip") == PAPER_TEST_CLIP
    development = table.filter(~is_new_robot & ~is_paper_test)  # ~ = not, & = and
    tests = {"new_robot_11083": table.filter(is_new_robot), "paper_test_clip": table.filter(is_paper_test)}
    results = {"train_windows": development.height, "train_clips": development["clip"].n_unique()}
    baseline = development.select(train.TARGETS).to_numpy().mean(axis=0)
    for name, cols in [
        ("full", features.feature_names()),
        ("imu_only", features.imu_feature_names()),
    ]:
        models = train.fit_models(
            development.select(cols).to_numpy(),
            development.select(train.TARGETS).to_numpy(),
            settings["model_settings"][1],  # the winner of the model selection (lr 0.05)
        )
        for test_name, test_table in tests.items():
            results[f"{name}__{test_name}"] = evaluate(models, cols, test_table)
    for test_name, test_table in tests.items():
        y = test_table.select(train.TARGETS).to_numpy()
        results[f"baseline__{test_name}"] = {
            "mae": train.mae_per_axis(y, np.tile(baseline, (len(y), 1))),
            "ave": ave(y, np.tile(baseline, (len(y), 1))),
            "windows": len(y),
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "new_robot.json").write_text(json.dumps(results, indent=1))
    for key, value in results.items():
        print(key, value)


if __name__ == "__main__":
    main()
