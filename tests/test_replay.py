import httpx

from scripts import replay
from tests.mock_clip import write_clip


class FakeResponse:
    status_code = 200

    def json(self):
        return {"speed": [0.1, 0.0, 0.0]}


class FlakyClient:
    # the first call breaks like a killed pod, the second one works
    def __init__(self):
        self.calls = 0

    def post(self, url, json, timeout):
        self.calls += 1
        if self.calls == 1:
            raise httpx.ConnectError("pod died")
        return FakeResponse()

    # enter and exit make it work in a with block like the real client
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def test_replay_retries_and_reports_errors(tmp_path, monkeypatch):
    clip = write_clip(tmp_path / "robot1_walk_day1_1", n_frames=30)
    flaky = FlakyClient()
    monkeypatch.setattr(replay.httpx, "Client", lambda: flaky)
    monkeypatch.setattr(replay.time, "sleep", lambda s: None)  # no real waiting in the test
    settings = {"window_frames": 10, "stride_frames": 10}
    errors = replay.replay(clip, "http://api", per_second=100, settings=settings)
    assert len(errors) == 3 and flaky.calls == 4  # 3 windows, one extra call for the retry


def test_replay_gives_up_after_the_retries(tmp_path, monkeypatch):
    clip = write_clip(tmp_path / "robot1_walk_day1_1", n_frames=10)

    class DeadClient(FlakyClient):
        def post(self, url, json, timeout):
            raise httpx.ConnectError("gone")

    monkeypatch.setattr(replay.httpx, "Client", lambda: DeadClient())
    monkeypatch.setattr(replay.time, "sleep", lambda s: None)
    assert replay.replay(clip, "http://api", settings={"window_frames": 10, "stride_frames": 10}) == []
