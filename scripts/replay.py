# this script plays one robot talking to the api: it sends the recording window by window
# usage: python scripts/replay.py <clip folder> <api url> [requests per second] [--no-joints]
# if a pod dies in the middle of a request the client simply tries again a few times
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from g1speed import data
from g1speed.settings import load_settings

RETRIES = 5
TIMEOUT_S = 2.0


def rounded(array):
    # 4 decimals is plenty for these sensors and makes the request a lot smaller
    # astype(float) first: a rounded float32 0.1235 would show up in the json as 0.12349999696016312
    return np.round(array.astype(float), 4).tolist()


def send_with_retry(client, url, body):
    for attempt in range(RETRIES):
        try:
            return client.post(url + "/predict", json=body, timeout=TIMEOUT_S)
        except httpx.HTTPError as error:
            # the api is behind kubernetes, a killed pod shows up as a broken connection here
            # type(error).__name__ = the name of the error class, e.g. ConnectError
            print(f"attempt {attempt + 1} failed ({type(error).__name__}), trying again")
            time.sleep(0.2 * (attempt + 1))  # wait a bit longer after every try: 0.2 s, 0.4 s, ...
    return None


def windows(clip, window_frames, stride_frames):
    # start and end frame of every window, cut the same way as in the pipeline
    # (+ 1 so a window that ends exactly at the last frame is sent too)
    for end in range(window_frames, len(clip["time_ns"]) + 1, stride_frames):
        yield end - window_frames, end


def replay(clip_dir, url, per_second=2.0, with_joints=True, settings=None):
    settings = settings or load_settings()
    clip = data.load_clip(clip_dir)
    robot_id = Path(clip_dir).name.split("_")[0]  # the folder name starts with the robot number
    errors = []
    with httpx.Client() as client:
        for start, end in windows(clip, settings["window_frames"], settings["stride_frames"]):
            body = {
                "robot_id": robot_id,
                "imu": rounded(clip["imu"][start:end]),
                "joints": rounded(clip["joints"][start:end]) if with_joints else None,
                # the recorded true speed plays the robot's lidar estimate (mean per axis)
                "lidar_speed": rounded(clip["velocity"][start:end].mean(axis=0)),
            }
            response = send_with_retry(client, url, body)
            if response is not None and response.status_code == 200:
                speed = np.array(response.json()["speed"])
                errors.append(float(np.linalg.norm(speed - np.array(body["lidar_speed"]))))
                # :6d = the number padded to 6 places, so the columns line up
                print(f"frames {start:6d}-{end:6d} speed {np.round(speed, 2)} error {errors[-1]:.3f}")
            else:
                print(f"frames {start:6d}-{end:6d} no answer")
            time.sleep(1 / per_second)
    return errors


if __name__ == "__main__":
    # the third argument is the rate, unless it is the --no-joints flag
    rate = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 2.0
    replay(sys.argv[1], sys.argv[2], rate, with_joints="--no-joints" not in sys.argv)
