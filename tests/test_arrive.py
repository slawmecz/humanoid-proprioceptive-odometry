from scripts.arrive import arrive
from tests.mock_clip import write_clip


def test_arrive_copies_clips_with_the_done_marker_last(tmp_path):
    write_clip(tmp_path / "raw" / "robot1_walk_day1_1", done=False)
    write_clip(tmp_path / "raw" / "robot2_walk_day1_1", done=False)
    settings = {"raw_dir": str(tmp_path / "raw"), "data_dir": str(tmp_path / "landing")}
    arrived = arrive(settings, 1)
    assert [c.name for c in arrived] == ["robot1_walk_day1_1"]
    assert (tmp_path / "landing" / "robot1_walk_day1_1" / "done.txt").exists()
    assert [c.name for c in arrive(settings, 5, "robot2")] == ["robot2_walk_day1_1"]
    assert arrive(settings, 5) == []
