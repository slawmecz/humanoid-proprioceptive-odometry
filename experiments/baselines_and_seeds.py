# experiment: two questions a reviewer asks first.
# (1) how much of the result is luck: the same setting trained with 5 random seeds
# (2) is the tree model worth it: a linear model (ridge) on the same 140 features, scored the
#     same way (leave-one-session-out cross-validation)
# usage: python experiments/baselines_and_seeds.py
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from g1speed import features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
SEEDS = range(5)


def ridge_cross_validation(dev, cols):
    per_session = []
    for _, part, held_out in train.leave_one_session_out(dev):
        x, y = part.select(cols).to_numpy(), part.select(train.TARGETS).to_numpy()
        # the features are scaled to mean 0 and std 1 first, ridge needs them on one scale
        models = [make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x, y[:, axis]) for axis in range(3)]
        pred = np.column_stack([m.predict(held_out.select(cols).to_numpy()) for m in models])
        per_session.append(train.mae_per_axis(held_out.select(train.TARGETS).to_numpy(), pred))
    return np.mean(per_session, axis=0).tolist()


def main():
    settings = load_settings()
    dev = train.development_data(train.load_features(settings), settings)
    cols = features.feature_names()
    setting = settings["model_settings"][1]  # the winner of the model selection (lr 0.05)
    results = {"baseline_mean_speed": train.baseline_mae(dev), "ridge": ridge_cross_validation(dev, cols)}
    print("baseline (mean speed)  ", np.round(results["baseline_mean_speed"], 3))
    print("ridge on 140 features  ", np.round(results["ridge"], 3))
    per_seed = [train.cross_validate(dev, cols, setting, seed=s)[0] for s in SEEDS]
    results["gradient_boosting_seeds"] = per_seed
    results["gradient_boosting_mean"] = np.mean(per_seed, axis=0).tolist()
    results["gradient_boosting_std"] = np.std(per_seed, axis=0).tolist()
    for s, mae in zip(SEEDS, per_seed):
        print(f"gradient boosting seed {s}", np.round(mae, 3))
    print(
        "gradient boosting mean  ",
        np.round(results["gradient_boosting_mean"], 3),
        "std",
        np.round(results["gradient_boosting_std"], 4),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "baselines_and_seeds.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
