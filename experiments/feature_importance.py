# experiment: which of the 140 features does the forward-speed model actually use?
# permutation importance: shuffle one feature in the held-out session and see how much the error
# grows. done for every cross-validation fold and averaged, then also summed per sensor group
# usage: python experiments/feature_importance.py
import json
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance

from g1speed import features, train
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
# positions in feature_names(): 24 imu features, then 4 per joint (legs 0-11, waist 12-14, arms 15-28)
GROUPS = {"imu": range(0, 24), "legs": range(24, 72), "waist": range(72, 84), "arms": range(84, 140)}


def main():
    settings = load_settings()
    dev = train.development_data(train.load_features(settings), settings)
    cols = features.feature_names()
    setting = settings["model_settings"][1]  # the winner of the model selection (lr 0.05)
    importance = np.zeros(len(cols))
    for session, part, held_out in train.leave_one_session_out(dev):
        model = train.fit_models(
            part.select(cols).to_numpy(), part.select(train.TARGETS).to_numpy(), setting
        )[0]  # [0] = only the forward model
        result = permutation_importance(
            model,
            held_out.select(cols).to_numpy(),
            held_out[train.TARGETS[0]].to_numpy(),
            scoring="neg_mean_absolute_error",  # sklearn wants bigger = better, so the error comes negative
            n_repeats=3,
            random_state=0,
        )
        importance += result.importances_mean / dev["session"].n_unique()  # average over the folds
        print("fold", session, "done")
    order = np.argsort(importance)[::-1]  # positions from the most to the least important
    top = [{"feature": cols[i], "mae_increase": float(importance[i])} for i in order[:15]]
    groups = {name: float(importance[list(idx)].sum()) for name, idx in GROUPS.items()}
    print("top features (increase of the forward error when shuffled, m/s):")
    for row in top:
        print(f"  {row['feature']:18s} {row['mae_increase']:.4f}")
    print("summed per group:", {k: round(v, 4) for k, v in groups.items()})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "feature_importance.json").write_text(json.dumps({"top": top, "groups": groups}, indent=1))


if __name__ == "__main__":
    main()
