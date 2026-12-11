import numpy as np
import polars as pl

from g1speed import features
from tests.mock_clip import fake_arrays


def test_frames_table_has_one_row_per_frame_and_all_columns():
    imu, velocity, joints, time_ns = fake_arrays(7)
    frames = features.frames_table(imu, joints, velocity, time_ns)
    assert frames.height == 7
    assert "acc_x" in frames.columns and "q_28" in frames.columns and "vel_z" in frames.columns
    assert frames["dt_ms"][0] == 5 and frames["dt_ms"][6] == 0  # 5 ms steps (200 Hz), the last frame 0


def test_window_count_and_overlap():
    imu, velocity, joints, time_ns = fake_arrays(30)
    frames = features.frames_table(imu, joints, velocity, time_ns)
    table = features.window_features(frames, window_frames=10, stride_frames=5)
    # windows end at frame 9, 14, 19, 24, 29 -> 5 full windows
    assert table["end_frame"].to_list() == [9, 14, 19, 24, 29]
    # column 0 is the window number, then the features in the order of feature_names()
    assert list(table.columns[1 : 1 + len(features.feature_names())]) == features.feature_names()


def test_window_values_match_a_plain_numpy_recompute():
    imu, velocity, joints, time_ns = fake_arrays(30)
    frames = features.frames_table(imu, joints, velocity, time_ns)
    table = features.window_features(frames, window_frames=10, stride_frames=5)
    second = table.row(1, named=True)  # frames 5..14
    part = slice(5, 15)
    assert np.isclose(second["acc_x_mean"], imu[part, 0].mean())
    # ddof=1: polars' std divides by n - 1, numpy's by n unless told
    assert np.isclose(second["acc_x_std"], imu[part, 0].std(ddof=1))
    assert np.isclose(second["gyro_z_max"], imu[part, 5].max())
    assert np.isclose(second["dq_3_absmean"], np.abs(joints[part, 3, 1]).mean())
    assert np.isclose(second["tau_7_std"], joints[part, 7, 2].std(ddof=1))
    assert np.isclose(second["vel_y"], velocity[part, 1].mean())


def test_gap_is_the_biggest_time_step_in_the_window():
    imu, velocity, joints, time_ns = fake_arrays(20)
    time_ns[12:] += 60_000_000  # a 60 ms hole between frame 11 and 12
    frames = features.frames_table(imu, joints, velocity, time_ns)
    table = features.window_features(frames, window_frames=10, stride_frames=10)
    assert table["gap_ms"].to_list() == [5, 65]  # the second window has the 5 + 60 ms step
    # the hole sits between two windows when the window border is exactly there
    table = features.window_features(frames, window_frames=12, stride_frames=12)
    assert table["gap_ms"].to_list() == [5]


def test_short_clip_gives_no_windows():
    imu, velocity, joints, time_ns = fake_arrays(4)
    frames = features.frames_table(imu, joints, velocity, time_ns)
    assert features.window_features(frames, window_frames=10, stride_frames=5).height == 0


def test_empty_frames_give_no_windows():
    frames = features.frames_table(np.zeros((0, 6)), np.zeros((0, 29, 3)))
    assert features.window_features(frames, window_frames=10, stride_frames=5).height == 0


def test_single_window_without_joints_has_only_imu_features():
    imu, _, joints, _ = fake_arrays(10)
    row = features.single_window_features(imu)
    assert row.height == 1
    assert row.select(features.imu_feature_names()).width == 24
    assert "q_0_mean" not in row.columns
    with_joints = features.single_window_features(imu, joints)
    assert with_joints.select(features.feature_names()).width == 140


def test_api_window_equals_pipeline_window():
    # the same frames must give the same numbers in the api and in training
    imu, velocity, joints, time_ns = fake_arrays(10)
    pipeline = features.window_features(features.frames_table(imu, joints, velocity, time_ns), 10, 10)
    api = features.single_window_features(imu, joints)
    names = features.feature_names()
    assert pipeline.select(names).row(0) == api.select(names).row(0)
    assert isinstance(api, pl.DataFrame)
