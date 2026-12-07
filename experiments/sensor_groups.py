# experiment: which sensors matter? pelvis imu alone, plus the legs, plus the arms, everything.
# the dataset does not name the 29 joints. the usual G1 order is legs 0-11, waist 12-14, arms
# 15-28; the script first checks that on a walking clip (legs must move much more than arms)
# usage: python experiments/sensor_groups.py
import json
from pathlib import Path

import numpy as np

from g1speed import data, features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
GROUPS = {"legs": range(0, 12), "waist": range(12, 15), "arms": range(15, 29)}
WALKING_CLIP = "10708_navigation_20260527_193508"  # a development clip, the robot walks around


def joint_columns(joints):
    return [
        f"{p}_{j}_{s}"
        for j in joints
        for p, s in [("q", "mean"), ("dq", "absmean"), ("dq", "std"), ("tau", "std")]
    ]


def check_joint_order(settings):
    clip = data.load_clip(Path(settings["data_dir"]) / WALKING_CLIP)
    activity = np.abs(clip["joints"][:, :, 1]).mean(axis=0)  # mean joint speed per joint
    per_group = {name: float(activity[list(idx)].mean()) for name, idx in GROUPS.items()}
    print("mean joint speed while walking (rad/s):", {k: round(v, 3) for k, v in per_group.items()})
    return per_group


def main():
    settings = load_settings()
    order_check = check_joint_order(settings)
    table = train.load_features(settings)
    train_table, val_table = train.split_train_validation(table, settings)
    y_train, y_val = train_table.select(train.TARGETS).to_numpy(), val_table.select(train.TARGETS).to_numpy()
    imu = features.feature_names(with_joints=False)
    variants = {
        "pelvis imu only": imu,
        "imu + legs": imu + joint_columns(GROUPS["legs"]),
        "imu + arms": imu + joint_columns(GROUPS["arms"]),
        "imu + waist": imu + joint_columns(GROUPS["waist"]),
        "imu + legs + waist": imu + joint_columns(GROUPS["legs"]) + joint_columns(GROUPS["waist"]),
        "everything": features.feature_names(),
    }
    results = {"joint_speed_while_walking": order_check}
    for name, cols in variants.items():
        models = train.fit_models(train_table.select(cols).to_numpy(), y_train, settings["model_settings"][1])
        mae = train.mae_per_axis(y_val, train.predict(models, val_table.select(cols).to_numpy()))
        results[name] = {"features": len(cols), "mae": mae}
        print(f"{name:22s} {len(cols):3d} features -> validation mae {np.round(mae, 3)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "sensor_groups.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
