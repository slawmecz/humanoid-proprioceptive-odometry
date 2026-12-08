# this script plays the robots: it copies a few recordings from the raw dataset into the landing
# folder, like robots uploading their runs. the done.txt marker is written last on purpose
# usage: python scripts/arrive.py <how many> [name prefix]
import shutil
import sys
from itertools import zip_longest
from pathlib import Path

from g1speed import data, featurize
from g1speed.settings import load_settings


def spread_over_sessions(clips):
    # robots upload in parallel, so the arrivals alternate between sessions instead of one session
    # first. this also gives the first training run several sessions to cross-validate on
    by_session = {}
    for clip in clips:
        by_session.setdefault(featurize.clip_session(clip.name)[1], []).append(clip)
    rounds = zip_longest(*by_session.values())
    return [clip for round_ in rounds for clip in round_ if clip is not None]


def arrive(settings, how_many, prefix=""):
    raw, landing = Path(settings["raw_dir"]), Path(settings["data_dir"])
    landing.mkdir(parents=True, exist_ok=True)
    waiting = [p for p in sorted(raw.glob(prefix + "*")) if (p / "spec.json").exists()]
    waiting = spread_over_sessions([p for p in waiting if not (landing / p.name).exists()])
    for clip in waiting[:how_many]:
        shutil.copytree(clip, landing / clip.name)
        (landing / clip.name / data.DONE_MARKER).write_text("uploaded")
        print("arrived", clip.name)
    return waiting[:how_many]


if __name__ == "__main__":
    arrive(load_settings(), int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
