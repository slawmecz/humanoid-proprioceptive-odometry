# experiment: the sequence network of sequence_model.py trained once on all development recordings
# and scored on the test recordings (the paper's test clip and the robot never used in development),
# so it can stand next to the paper's checkpoints and the pipeline's model in the comparison table.
# same settings as sequence_model.py, run once, no tuning on the test recordings
# usage: python experiments/sequence_model_test.py
import json
from pathlib import Path

import numpy as np

from experiments import sequence_model as sm
from g1speed import data
from g1speed.settings import load_settings


def main():
    settings = load_settings()
    clips = {
        c.name: data.load_clip(c)
        for c in sorted(Path(settings["data_dir"]).iterdir())
        if (c / "spec.json").exists()
    }
    is_test = {n: any(n.startswith(p) for p in settings["test_prefixes"]) for n in clips}
    dev = [clips[n] for n in clips if not is_test[n]]
    stacked = np.vstack([sm.channels(c) for c in dev])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0) + 1e-6  # + 1e-6: no division by 0
    net = sm.fit(dev, mean, std)
    result = {n: sm.per_sample_ave(net, clips[n], mean, std) for n in clips if is_test[n]}
    for name, ave in result.items():
        print(f"{name:40s} per-sample AVE {ave:.3f}")
    sm.RESULTS.mkdir(parents=True, exist_ok=True)
    (sm.RESULTS / "sequence_model_test.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
