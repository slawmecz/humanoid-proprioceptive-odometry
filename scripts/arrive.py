# this script plays the robots: it copies a few recordings from the raw dataset into the landing
# folder, like robots uploading their runs. the done.txt marker is written last on purpose
# usage: python scripts/arrive.py <how many> [name prefix]
import shutil
import sys
from pathlib import Path

from g1speed import data
from g1speed.settings import load_settings


def arrive(settings, how_many, prefix=""):
    raw, landing = Path(settings["raw_dir"]), Path(settings["data_dir"])
    landing.mkdir(parents=True, exist_ok=True)
    waiting = [p for p in sorted(raw.glob(prefix + "*")) if (p / "spec.json").exists()]
    waiting = [p for p in waiting if not (landing / p.name).exists()]
    for clip in waiting[:how_many]:
        shutil.copytree(clip, landing / clip.name)
        (landing / clip.name / data.DONE_MARKER).write_text("uploaded")
        print("arrived", clip.name)
    return waiting[:how_many]


if __name__ == "__main__":
    arrive(load_settings(), int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
