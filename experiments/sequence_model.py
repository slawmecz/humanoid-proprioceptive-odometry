# experiment: a small sequence network, like the paper's but smaller, on the raw 200 Hz samples.
# two 1d convolutions, one bidirectional gru, a linear head that gives the speed at every step.
# same 7 folds and the same per-sample metric as target_variants.py, one fixed setting, no tuning.
# needs torch (cpu build is enough), it is not part of the pipeline: pip install torch
# usage: python experiments/sequence_model.py
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g1speed import data
from g1speed.settings import load_settings

RESULTS = Path("experiments/results")
WINDOW, STRIDE, STEP = 1024, 256, 9  # frames per training window, window step, conv stride 3*3
EPOCHS, BATCH, LR, SEED = 30, 32, 1e-3, 0


class SpeedNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, 64, 7, stride=3, padding=3),  # 64 filters, 7 frames wide, every 3rd frame
            nn.ReLU(),
            nn.Conv1d(64, 128, 7, stride=3, padding=3),
            nn.ReLU(),
        )
        # gru = a small recurrent net, bidirectional reads the steps both ways: 2 x 64 = 128 outputs
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, 3)

    def forward(self, x):
        # x: batch x frames x channels -> speed at every 9th frame
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)  # conv1d wants the channels before the frames
        return self.head(self.gru(h)[0])  # [0] = the outputs of every step


def channels(clip):
    # the 93 raw sensor values per frame: pelvis imu + angle, speed, torque of the 29 joints
    return np.hstack([clip["imu"], clip["joints"].reshape(len(clip["imu"]), -1)]).astype(np.float32)


def windows(x, v):
    starts = range(0, len(x) - WINDOW + 1, STRIDE)
    xs = np.stack([x[s : s + WINDOW] for s in starts])
    vs = np.stack(
        [v[s + STEP // 2 : s + WINDOW : STEP] for s in starts]
    )  # the frame each output step sits on
    return torch.tensor(xs), torch.tensor(vs)


def fit(clips, mean, std):
    torch.manual_seed(SEED)
    # zip(*...) turns the list of (x, v) pairs into one list of x and one list of v
    xs, vs = zip(*[windows((channels(c) - mean) / std, c["velocity"]) for c in clips])
    x, v = torch.cat(xs), torch.cat(vs)
    net = SpeedNet(x.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(x))  # a new random order every epoch
        for i in range(0, len(x), BATCH):
            idx = order[i : i + BATCH]
            loss = ((net(x[idx]) - v[idx]) ** 2).mean()  # mean squared error
            # the usual step: clear the old gradients, backpropagate, update the weights
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def per_sample_ave(net, clip, mean, std):
    # the whole recording goes through in one piece, the output is repeated to every frame
    x = torch.tensor((channels(clip) - mean) / std)[None]  # [None] adds the batch dimension
    with torch.no_grad():  # no gradients needed, only predicting
        pred = net(x)[0].numpy()
    pred = np.repeat(pred, STEP, axis=0)[: len(clip["velocity"])]
    # the last frames that no output step reaches get the last prediction
    pred = np.vstack([pred, np.repeat(pred[-1:], len(clip["velocity"]) - len(pred), axis=0)])
    return float(np.linalg.norm(clip["velocity"] - pred, axis=1).mean())


def main():
    settings = load_settings()
    clips = {
        c.name: data.load_clip(c)
        for c in sorted(Path(settings["data_dir"]).iterdir())
        if (c / "spec.json").exists() and not any(c.name.startswith(p) for p in settings["test_prefixes"])
    }
    sessions = {name: "_".join(name.split("_")[:3]) for name in clips}
    fold_errors = {}
    for session in sorted(set(sessions.values())):
        train_clips = [clips[n] for n in clips if sessions[n] != session]
        stacked = np.vstack([channels(c) for c in train_clips])
        mean, std = stacked.mean(axis=0), stacked.std(axis=0) + 1e-6  # + 1e-6: no division by 0
        net = fit(train_clips, mean, std)
        errors = [per_sample_ave(net, clips[n], mean, std) for n in clips if sessions[n] == session]
        fold_errors[session] = float(np.mean(errors))
        print(f"{session:40s} per-sample AVE {fold_errors[session]:.3f}", flush=True)
    result = {"per_sample_ave": float(np.mean(list(fold_errors.values()))), "per_session": fold_errors}
    print(f"sequence model, mean over sessions: {result['per_sample_ave']:.3f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "sequence_model.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
