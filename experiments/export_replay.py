# exports one recording of the unseen robot for the project page: the 14 body-part positions at
# 10 Hz (for the stick figure) and the predicted vs true speed per window (from the live model)
# usage: python experiments/export_replay.py
import json
from pathlib import Path

import numpy as np

from g1speed import batch_score, model_store
from g1speed.settings import load_settings

CLIP = "11083_walking_20260612_183949"  # the robot the model never saw in training
EVERY = 20  # 200 Hz -> 10 Hz is plenty for a stick figure
OUT = Path("docs/replay.json")


def main():
    settings = load_settings()
    clip_dir = Path(settings["data_dir"]) / CLIP
    spec = json.loads((clip_dir / "spec.json").read_text())
    # ::EVERY = every 20th frame, :3 = the position x y z (the other 4 numbers are the rotation)
    pose = np.load(clip_dir / "pose.npy")[:, ::EVERY, :3]  # (14 parts, frames, xyz)
    pose = pose - pose[0, 0]  # start with the pelvis at the origin
    scores = batch_score.score_clip(model_store.load_model("work/models/prod"), clip_dir, settings)
    windows = [
        {
            "t": round(row["end_frame"] / 200, 2),  # frame number / 200 Hz = seconds
            "pred": [round(row[f"pred_vel_{a}"], 3) for a in "xyz"],
            "true": [round(row[f"vel_{a}"], 3) for a in "xyz"],
        }
        for row in scores.iter_rows(named=True)
    ]
    out = {
        "clip": CLIP,
        "fps": 200 / EVERY,
        "parts": spec["names"],
        "frames": np.round(pose.transpose(1, 0, 2), 3).tolist(),  # (frames, parts, xyz)
        "windows": windows,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))  # no spaces, a smaller file
    print(
        "wrote",
        OUT,
        OUT.stat().st_size // 1024,
        "KB,",
        len(out["frames"]),
        "frames,",
        len(windows),
        "windows",
    )


if __name__ == "__main__":
    main()
