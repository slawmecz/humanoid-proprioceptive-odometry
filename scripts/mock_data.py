# this script writes a few tiny fake recordings, for the integration tests (no real data needed)
# usage: python scripts/mock_data.py <landing folder>
import sys

from tests.mock_clip import write_clip

# same name pattern as the real recordings: robot, session, number. robot3 is the test robot
CLIPS = ["robot1_walk_day1_1", "robot1_walk_day1_2", "robot2_walk_day1_1", "robot3_walk_day2_1"]

if __name__ == "__main__":
    for i, name in enumerate(CLIPS):
        # seed=i: every clip is different, but the same on every run
        write_clip(f"{sys.argv[1]}/{name}", n_frames=200, seed=i)
        print("wrote", name)
