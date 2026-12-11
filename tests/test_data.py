import numpy as np

from g1speed import data
from tests.mock_clip import write_clip


def test_only_complete_clips_are_listed(tmp_path):
    write_clip(tmp_path / "a_walk_1", done=True)
    write_clip(tmp_path / "b_walk_2", done=False)
    assert [c.name for c in data.complete_clips(tmp_path)] == ["a_walk_1"]


def test_new_clips_skips_processed_ones(tmp_path):
    write_clip(tmp_path / "a_walk_1")
    write_clip(tmp_path / "b_walk_2")
    list_file = tmp_path / "processed.txt"
    data.mark_processed(list_file, [tmp_path / "a_walk_1"])
    assert [c.name for c in data.new_clips(tmp_path, list_file)] == ["b_walk_2"]


def test_processed_list_is_empty_when_file_is_missing(tmp_path):
    assert data.read_processed(tmp_path / "nothing.txt") == set()


def test_load_clip_picks_the_pelvis_and_splits_the_columns(tmp_path):
    folder = write_clip(tmp_path / "a_walk_1", n_frames=10)
    clip = data.load_clip(folder)
    assert clip["imu"].shape == (10, 6)
    assert clip["velocity"].shape == (10, 3)
    assert clip["joints"].shape == (10, 29, 3)
    assert clip["time_ns"].shape == (10,)


def test_good_clip_has_no_problems(tmp_path):
    clip = data.load_clip(write_clip(tmp_path / "a_walk_1"))
    assert data.check_clip(clip) == []


def test_broken_clip_lists_every_problem(tmp_path):
    clip = data.load_clip(write_clip(tmp_path / "a_walk_1", n_frames=5))
    clip["joints"] = clip["joints"][:4, :12]  # too short and only 12 joints
    clip["imu"][0, 0] = np.nan
    clip["time_ns"][2] = 0  # frame 2 is now earlier than frame 1
    problems = data.check_clip(clip)
    assert "arrays have different lengths" in problems
    assert "joints are not 29 x 3" in problems
    assert "non finite sensor values" in problems
    assert "time goes backwards" in problems


def test_empty_clip_is_not_a_problem():
    clip = {
        "imu": np.zeros((0, 6)),
        "velocity": np.zeros((0, 3)),
        "joints": np.zeros((0, 29, 3)),
        "time_ns": np.zeros(0, dtype=np.int64),
    }
    assert data.check_clip(clip) == []


def test_download_calls_hugging_face(monkeypatch, tmp_path):
    calls = []
    # a fake download that only remembers its arguments
    monkeypatch.setattr(data, "snapshot_download", lambda **kw: calls.append(kw))
    data.download_raw(tmp_path)
    assert calls[0]["repo_id"] == data.DATASET
