# experiment: our cheap model next to the paper's networks, on the same recordings and with the
# paper's metric (AVE = mean length of the velocity error vector, per sample).
# the paper's numbers come from running their own evaluate.py on their published checkpoints
# (see experiments/SSIO_EVAL.md), the json files are in experiments/results/ssio/.
# our model predicts one speed per 1-second window (every half second); for the per-sample
# comparison that prediction is given to every sample of the newest half of its window.
# usage: python experiments/compare_ssio.py
import json
from pathlib import Path

import numpy as np

from g1speed import data, featurize, model_store, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
TEST_SETS = {
    "test": ["10871_humanoid_20260520_223451"],
    "newrobot": [
        "11083_walking_20260612_183949",
        "11083_walking_20260612_184302",
        "11083_walking_20260612_184444",
    ],
}


def per_sample_ave(model, clip_dir, settings, which):
    clip = data.load_clip(clip_dir)
    table = featurize.featurize_clip(clip_dir, settings)
    preds = train.predict(model[which], table.select(model["features"][which]).to_numpy())
    stride = settings["stride_frames"]
    errors = []
    for end, pred in zip(table["end_frame"].to_list(), preds):
        true = clip["velocity"][end - stride + 1 : end + 1]  # the samples this prediction is newest for
        errors.append(np.linalg.norm(true - pred, axis=1))
    return float(np.concatenate(errors).mean())


def paper_results():
    rows = {}
    for path in sorted((RESULTS / "ssio").glob("*.json")):
        run, test_set = path.stem.split("__")  # e.g. "ssio__test" -> "ssio", "test"
        aves = [seq["AVE"] for seq in json.loads(path.read_text())]
        rows[f"paper {run}"] = rows.get(f"paper {run}", {})
        # the *_joints files are runs on the same test clips, so they share the column
        rows[f"paper {run}"][test_set.replace("_joints", "")] = float(np.mean(aves))
    return rows


def main():
    settings = load_settings()
    model = model_store.load_model(settings["model_store"])
    rows = paper_results()
    for which, name in [("full", "ours imu + joints"), ("imu", "ours imu only")]:
        rows[name] = {}
        for test_set, clips in TEST_SETS.items():
            aves = [per_sample_ave(model, Path(settings["data_dir"]) / c, settings, which) for c in clips]
            rows[name][test_set] = float(np.mean(aves))
    print(f"{'model':28s} {'paper test clip':>16s} {'new robot 11083':>16s}   (AVE, m/s, per sample)")
    for name, row in rows.items():
        print(f"{name:28s} {row.get('test', float('nan')):16.3f} {row.get('newrobot', float('nan')):16.3f}")
    (RESULTS / "compare_ssio.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
