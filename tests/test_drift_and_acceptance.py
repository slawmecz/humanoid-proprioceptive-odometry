import json
import os
import time

import numpy as np

from g1speed import acceptance, drift, featurize, ingest, model_store, publish, train
from tests.test_pipeline import make_landing, make_settings


def trained(tmp_path):
    settings = make_settings(tmp_path)
    settings["env"] = "test"
    settings["pushgateway_url"] = "pushgateway:9091"
    make_landing(tmp_path)
    ingest.ingest(settings)
    featurize.featurize(settings)
    publish.publish(train.train_main(settings), settings["model_store"])
    return settings


def fake_records(n, model="full", shift=0.0):
    rng = np.random.default_rng(1)
    # the same 140 names as features.feature_names(): 24 imu ones, then 4 per joint
    names = [
        f"{c}_{s}"
        for c in ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
        for s in ["mean", "std", "min", "max"]
    ]
    names += [
        f"{p}_{j}_{s}"
        for j in range(29)
        for p, s in [("q", "mean"), ("dq", "absmean"), ("dq", "std"), ("tau", "std")]
    ]
    return [
        {
            "model": model,
            "speed": rng.normal(size=3).tolist(),
            # shift moves every feature away from the training data
            "features": {name: float(rng.normal() + shift) for name in names},
        }
        for _ in range(n)
    ]


def test_acceptance_passes_for_a_good_model(tmp_path):
    settings = trained(tmp_path)
    assert acceptance.acceptance_check(settings) is True
    version = model_store.current_version(settings["model_store"])
    result = json.loads((tmp_path / "work" / "acceptance" / f"{version}.json").read_text())
    assert result["finite"] and result["p95_seconds"] < acceptance.MAX_P95_SECONDS


def test_drift_scores_are_small_for_training_like_data_and_large_after_a_shift(tmp_path):
    settings = trained(tmp_path)
    stats = json.loads((model_store.current_dir(settings["model_store"]) / "stats.json").read_text())
    # records shifted far away from the training data must score much higher than unshifted ones
    calm = drift.drift_scores(fake_records(300), stats)
    shifted = drift.drift_scores(fake_records(300, shift=5.0), stats)
    assert calm["full_requests"] == 300 and calm["max_feature_psi"] < shifted["max_feature_psi"]
    assert calm["mean_feature_psi"] < shifted["mean_feature_psi"] and shifted["mean_feature_psi"] > 1.0
    assert "prediction_psi_vel_x" in calm


def test_drift_check_reads_recent_logs_and_pushes(tmp_path, monkeypatch):
    settings = trained(tmp_path)
    log_dir = tmp_path / "work" / "requests"
    log_dir.mkdir()
    (log_dir / "pod1_2026120701.jsonl").write_text("\n".join(json.dumps(r) for r in fake_records(20)))
    old = log_dir / "pod1_2026120101.jsonl"
    old.write_text(json.dumps(fake_records(1)[0]))
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(old, (two_days_ago, two_days_ago))  # access + modified time, so it looks 2 days old
    pushed = []
    monkeypatch.setattr(drift, "push_to_gateway", lambda url, job, registry: pushed.append((url, job)))
    scores = drift.drift_check(settings)
    assert scores["live_requests"] == 20
    assert pushed == [("pushgateway:9091", "g1speed_drift")]


def test_drift_check_without_requests_pushes_only_the_zero_count(tmp_path, monkeypatch):
    settings = trained(tmp_path)
    pushed = []
    monkeypatch.setattr(drift, "push_to_gateway", lambda url, job, registry: pushed.append(registry))
    assert drift.drift_check(settings) is None
    names = [m.name for m in pushed[0].collect()]  # the metrics inside the pushed registry
    assert names == ["g1speed_drift_live_requests"]


def test_drift_check_without_a_model_does_nothing(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)  # empty model store: the first training did not run yet
    pushed = []
    monkeypatch.setattr(drift, "push_to_gateway", lambda url, job, registry: pushed.append(job))
    assert drift.drift_check(settings) is None
    assert pushed == []
