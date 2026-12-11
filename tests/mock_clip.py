# this file makes small fake recordings for the tests, same files as a real clip but tiny
import json
from pathlib import Path

import numpy as np

PART_NAMES = [
    "pelvis",
    "head",
    "left_upper_arm",
    "left_forearm",
    "left_hand",
    "right_upper_arm",
    "right_forearm",
    "right_hand",
    "left_upper_leg",
    "left_lower_leg",
    "left_foot",
    "right_upper_leg",
    "right_lower_leg",
    "right_foot",
]


def fake_arrays(n_frames, seed=0):
    rng = np.random.default_rng(seed)  # fixed seed = the same fake data on every run
    imu = rng.normal(size=(n_frames, 6)).astype(np.float32)
    imu[:, 2] += 9.81  # a resting robot measures gravity on the z axis
    # the fake speed follows the acceleration a bit, so a model has something to learn: on pure
    # noise the model only ties with the baseline and the publish gate flips on rounding
    velocity = (0.1 * imu[:, 0:3] + rng.normal(scale=0.05, size=(n_frames, 3))).astype(np.float32)
    joints = rng.normal(size=(n_frames, 29, 3)).astype(np.float32)
    time_ns = np.arange(n_frames, dtype=np.int64) * 5_000_000  # 200 Hz
    return imu, velocity, joints, time_ns


def write_clip(folder, n_frames=50, seed=0, done=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    imu, velocity, joints, time_ns = fake_arrays(n_frames, seed)
    # like the real imus.npy: 14 parts x frames x 9 values (acc, gyro, speed), stored as float16
    imus = np.zeros((len(PART_NAMES), n_frames, 9), dtype=np.float16)
    imus[0, :, 0:6] = imu  # part 0 = the pelvis, the only part the code reads
    imus[0, :, 6:9] = velocity
    np.save(folder / "imus.npy", imus)
    np.save(folder / "joints.npy", joints)
    # the pipeline never reads pose.npy, it is only here so the folder looks like a real one
    np.save(folder / "pose.npy", np.zeros((len(PART_NAMES), n_frames, 7), dtype=np.float32))
    np.save(folder / "time_ns.npy", time_ns)
    (folder / "spec.json").write_text(json.dumps({"names": PART_NAMES, "length": n_frames}))
    if done:
        (folder / "done.txt").write_text("ok")
    return folder
