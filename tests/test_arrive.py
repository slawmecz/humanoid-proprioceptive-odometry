from scripts.arrive import arrive
from tests.mock_clip import write_clip


def test_arrive_copies_clips_with_the_done_marker_last(tmp_path):
    write_clip(tmp_path / "raw" / "robot1_walk_day1_1", done=False)  # the raw dataset has no done.txt
    write_clip(tmp_path / "raw" / "robot2_walk_day1_1", done=False)
    settings = {"raw_dir": str(tmp_path / "raw"), "data_dir": str(tmp_path / "landing")}
    arrived = arrive(settings, 1)
    assert [c.name for c in arrived] == ["robot1_walk_day1_1"]
    assert (tmp_path / "landing" / "robot1_walk_day1_1" / "done.txt").exists()
    # the prefix picks only robot2's clips
    assert [c.name for c in arrive(settings, 5, "robot2")] == ["robot2_walk_day1_1"]
    assert arrive(settings, 5) == []  # everything arrived already


def test_arrivals_alternate_between_sessions(tmp_path):
    # three clips of robot1's session and one of robot2's: the second arrival is robot2's, not robot1's
    for name in ["robot1_walk_day1_1", "robot1_walk_day1_2", "robot1_walk_day1_3", "robot2_walk_day1_1"]:
        write_clip(tmp_path / "raw" / name, done=False)
    settings = {"raw_dir": str(tmp_path / "raw"), "data_dir": str(tmp_path / "landing")}
    assert [c.name for c in arrive(settings, 2)] == ["robot1_walk_day1_1", "robot2_walk_day1_1"]
    assert [c.name for c in arrive(settings, 5)] == ["robot1_walk_day1_2", "robot1_walk_day1_3"]
