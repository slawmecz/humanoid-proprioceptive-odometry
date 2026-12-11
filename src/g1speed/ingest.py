# this file is the first pipeline task: look for new complete recordings and check them
# good and bad clips are both remembered, so a rerun never checks the same clip twice
import logging
from pathlib import Path

from g1speed import data
from g1speed.settings import load_settings

log = logging.getLogger(__name__)


def processed_file(settings):
    return Path(settings["work_dir"]) / "processed_clips.txt"


def bad_file(settings):
    return Path(settings["work_dir"]) / "bad_clips.txt"


def ingest(settings):
    # parents=True also makes the missing folders above it, exist_ok=True: no error when it is there
    Path(settings["work_dir"]).mkdir(parents=True, exist_ok=True)
    good = []
    for clip_dir in data.new_clips(settings["data_dir"], processed_file(settings)):
        problems = data.check_clip(data.load_clip(clip_dir))
        if problems:
            log.warning("skipping %s: %s", clip_dir.name, ", ".join(problems))
            data.mark_processed(bad_file(settings), [clip_dir])
        else:
            good.append(clip_dir)
        data.mark_processed(processed_file(settings), [clip_dir])
    log.info("ingested %d new clips", len(good))
    return good


def good_clips(settings):
    # every checked clip that was not bad, used by the next tasks
    bad = data.read_processed(bad_file(settings))
    # set minus set: all checked names without the bad ones
    names = data.read_processed(processed_file(settings)) - bad
    return sorted(Path(settings["data_dir"]) / name for name in names)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)  # print the info messages too, the default is warnings only
    ingest(load_settings())
