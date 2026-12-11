import json

import numpy as np
import polars as pl

from g1speed import featurize, ingest, model_store, publish, train
from tests.mock_clip import write_clip

# a small config for the tests, make_settings fills in the paths
SETTINGS = {
    "data_dir": None,
    "work_dir": None,
    "model_store": None,
    "window_frames": 10,
    "stride_frames": 5,
    "max_gap_ms": 50,
    "test_prefixes": ["robot3_"],
    # tiny data: small leaves, otherwise the tree never splits and the model is just the mean
    "model_settings": [
        {"learning_rate": 0.1, "max_depth": 2, "min_samples_leaf": 3},
        {"learning_rate": 0.3, "max_depth": 2, "min_samples_leaf": 3},
    ],
}


def make_settings(tmp_path):
    settings = dict(SETTINGS)  # a copy, so a test cannot change it for the others
    settings["data_dir"] = str(tmp_path / "landing")
    settings["work_dir"] = str(tmp_path / "work")
    settings["model_store"] = str(tmp_path / "work" / "models" / "acc")
    return settings


def make_landing(tmp_path):
    for i, name in enumerate(
        ["robot1_walk_day1_1", "robot1_walk_day1_2", "robot2_walk_day1_1", "robot3_walk_day2_1"]
    ):
        write_clip(tmp_path / "landing" / name, n_frames=60, seed=i)


def test_ingest_remembers_good_and_bad_clips(tmp_path):
    settings = make_settings(tmp_path)
    make_landing(tmp_path)
    broken = write_clip(tmp_path / "landing" / "robot1_walk_day1_9", n_frames=5, seed=9)
    # joints for 4 frames but 5 frames of the rest, the check must refuse it
    np.save(broken / "joints.npy", np.zeros((4, 29, 3), dtype=np.float32))
    good = ingest.ingest(settings)
    assert len(good) == 4
    assert [c.name for c in ingest.good_clips(settings)] == [
        "robot1_walk_day1_1",
        "robot1_walk_day1_2",
        "robot2_walk_day1_1",
        "robot3_walk_day2_1",
    ]
    assert ingest.ingest(settings) == []  # rerun: nothing new


def test_featurize_only_does_new_clips_and_drops_gappy_windows(tmp_path):
    settings = make_settings(tmp_path)
    make_landing(tmp_path)
    ingest.ingest(settings)
    assert featurize.featurize(settings) == 4
    assert featurize.featurize(settings) == 0
    table = pl.read_parquet(featurize.features_dir(settings) / "robot1_walk_day1_1.parquet")
    assert table["robot"][0] == "robot1" and table["session"][0] == "robot1_walk_day1"
    assert table["gap_ms"].max() <= 50


def test_featurize_drops_windows_with_a_hole(tmp_path):
    settings = make_settings(tmp_path)
    clip = write_clip(tmp_path / "landing" / "robot1_walk_day1_1", n_frames=30)
    time_ns = np.load(clip / "time_ns.npy")
    time_ns[15:] += 100_000_000  # 100 ms hole in the middle
    np.save(clip / "time_ns.npy", time_ns)
    table = featurize.featurize_clip(clip, settings)
    # the window of frames 10-19 has the hole (between 14 and 15) inside, it is dropped
    assert table["end_frame"].to_list() == [9, 14, 24, 29]


def test_empty_clip_gives_an_empty_table(tmp_path):
    settings = make_settings(tmp_path)
    clip = write_clip(tmp_path / "landing" / "robot1_walk_day1_1", n_frames=0)
    assert featurize.featurize_clip(clip, settings).height == 0


def test_training_writes_a_candidate_with_all_files(tmp_path):
    settings = make_settings(tmp_path)
    make_landing(tmp_path)
    ingest.ingest(settings)
    featurize.featurize(settings)
    folder = train.train_main(settings)
    metrics = json.loads((folder / "metrics.json").read_text())
    assert (folder / "model_full.joblib").exists() and (folder / "model_imu.joblib").exists()
    assert len(metrics["mae_full"]) == 3 and len(metrics["tried"]) == 2
    assert all(not c.startswith("robot3_") for c in metrics["train_clips"])  # test robot kept out
    assert metrics["sessions"] == ["robot1_walk_day1", "robot2_walk_day1"]
    assert set(metrics["mae_full_per_session"]) == set(metrics["sessions"])
    stats = json.loads((folder / "stats.json").read_text())
    assert len(stats["acc_x_mean"]) == train.PSI_BINS + 1  # 11 edges for 10 bins
    assert publish.candidate_dir(settings) == folder


def test_development_data_keeps_the_test_robot_out():
    table = pl.DataFrame(
        {
            "clip": ["robot1_a", "robot2_b", "robot3_c"],
            "session": ["robot1_walk_day1", "robot2_walk_day1", "robot3_walk_day2"],
        }
    )
    assert train.development_data(table, SETTINGS)["clip"].to_list() == ["robot1_a", "robot2_b"]


def test_leave_one_session_out_holds_out_whole_sessions():
    table = pl.DataFrame({"clip": ["a", "b", "c"], "session": ["s1", "s1", "s2"]})
    folds = list(train.leave_one_session_out(table))
    assert [f[0] for f in folds] == ["s1", "s2"]
    assert folds[0][1]["clip"].to_list() == ["c"] and folds[0][2]["clip"].to_list() == ["a", "b"]


def test_mae_and_baseline_are_plain_means():
    y, pred = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]]), np.zeros((2, 3))
    assert train.mae_per_axis(y, pred) == [1.0, 2.0, 3.0]
    # two sessions, the baseline for each is the mean of the other one
    dev = pl.DataFrame(
        {
            "session": ["s1", "s1", "s2", "s2"],
            "vel_x": [0.0, 2.0, 1.0, 1.0],
            "vel_y": [0.0, 0.0, 0.0, 0.0],
            "vel_z": [0.0, 0.0, 0.0, 0.0],
        }
    )
    # s1 is off by 1 (guess 1, truth 0 and 2), s2 by 0 (guess 1, truth 1 and 1): mean 0.5
    assert train.baseline_mae(dev) == [0.5, 0.0, 0.0]


def fake_candidate(folder, version, mae_full, mae_baseline):
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(
        json.dumps({"version": version, "mae_full": mae_full, "mae_baseline": mae_baseline})
    )
    (folder / "model_full.joblib").write_text("x")  # a fake model file, only to see that it gets copied
    return folder


def test_publish_gate_needs_better_than_baseline_and_live_model(tmp_path):
    store = tmp_path / "store"
    worse_than_baseline = fake_candidate(tmp_path / "c1", "v1", [0.5, 0.5, 0.5], [0.2, 0.2, 0.2])
    assert publish.publish(worse_than_baseline, store) is False
    first = fake_candidate(tmp_path / "c2", "v2", [0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
    assert publish.publish(first, store) is True
    assert model_store.current_version(store) == "v2"
    # the same error as the live model is not better
    not_better = fake_candidate(tmp_path / "c3", "v3", [0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
    assert publish.publish(not_better, store) is False
    better = fake_candidate(tmp_path / "c4", "v4", [0.05, 0.05, 0.05], [0.2, 0.2, 0.2])
    assert publish.publish(better, store) is True
    assert model_store.current_version(store) == "v4"
    assert (store / "v2").exists() and (store / "v4" / "model_full.joblib").exists()


def test_promote_copies_the_live_model_to_the_other_store(tmp_path):
    acc, prod = tmp_path / "acc", tmp_path / "prod"
    publish.publish(fake_candidate(tmp_path / "c", "v9", [0.1, 0.1, 0.1], [0.2, 0.2, 0.2]), acc)
    assert publish.promote(acc, prod) == "v9"
    assert model_store.current_version(prod) == "v9"
    assert publish.promote(acc, prod) == "v9"  # again: nothing breaks, nothing copied twice


def test_empty_store_has_no_current_model(tmp_path):
    assert model_store.current_version(tmp_path) is None
    assert model_store.current_dir(tmp_path) is None
