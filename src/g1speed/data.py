# this file is for getting recordings in and checking them before we use them
# a recording ("clip") is one folder with imus.npy, joints.npy, pose.npy, time_ns.npy and spec.json
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

DATASET = "Open-IO/humanoid-g1-odometry"
# the uploader writes this file last, so a folder without it is still arriving and we wait
DONE_MARKER = "done.txt"


def download_raw(raw_dir):
    snapshot_download(repo_id=DATASET, repo_type="dataset", local_dir=raw_dir)


def complete_clips(data_dir):
    folders = Path(data_dir).glob("*")
    return sorted(p for p in folders if (p / DONE_MARKER).exists())


def read_processed(list_file):
    # the list of clips we already did, so a rerun does not do the work twice
    if not Path(list_file).exists():
        return set()
    return set(Path(list_file).read_text().split())


def new_clips(data_dir, list_file):
    done = read_processed(list_file)
    return [clip for clip in complete_clips(data_dir) if clip.name not in done]


def mark_processed(list_file, clips):
    with open(list_file, "a") as f:
        for clip in clips:
            f.write(clip.name + "\n")


def load_clip(clip_dir):
    clip_dir = Path(clip_dir)
    spec = json.loads((clip_dir / "spec.json").read_text())
    pelvis = spec["names"].index("pelvis")
    # imus.npy holds 14 body parts, only the pelvis is a real sensor; columns are acc, gyro, true speed
    imus = np.load(clip_dir / "imus.npy")[pelvis].astype(np.float32)
    return {
        "imu": imus[:, 0:6],
        "velocity": imus[:, 6:9],
        "joints": np.load(clip_dir / "joints.npy"),
        "time_ns": np.load(clip_dir / "time_ns.npy"),
    }


def check_clip(clip):
    # returns a list of problems, an empty list means the clip is fine
    problems = []
    n = len(clip["time_ns"])
    if len(clip["imu"]) != n or len(clip["joints"]) != n:
        problems.append("arrays have different lengths")
    if clip["joints"].shape[1:] != (29, 3):
        problems.append("joints are not 29 x 3")
    if not np.isfinite(clip["imu"]).all() or not np.isfinite(clip["joints"]).all():
        problems.append("non finite sensor values")
    if n > 1 and (np.diff(clip["time_ns"]) <= 0).any():
        problems.append("time goes backwards")
    return problems
