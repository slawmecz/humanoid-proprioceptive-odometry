# this file holds the checks we run on live data without knowing the true speed:
# - is the robot standing still? (then the predicted speed should be about zero)
# - drift: do the live inputs still look like the training data? (psi)
import numpy as np

GRAVITY = 9.81
PSI_EPS = 1e-6


def is_static(imu):
    # same idea as a zero velocity detector: little change in the imu signals, gravity only.
    # on the recordings about a third of the windows pass this rule, and the robot's true speed
    # in them is a few cm/s (one window reached 0.15 m/s), so a predicted speed well above that is wrong
    acc_norm = np.linalg.norm(imu[:, 0:3], axis=1)
    gyro_norm = np.linalg.norm(imu[:, 3:6], axis=1)
    return bool(
        acc_norm.std() < 0.2
        and gyro_norm.std() < 0.05
        and gyro_norm.mean() < 0.1
        and abs(acc_norm.mean() - GRAVITY) < 0.4
    )


def psi(train_edges, live_values):
    # population stability index. the training edges are quantiles, so every bin held 10% of the
    # training data. big psi = the live data sits in other bins than the training data did
    live_values = np.asarray(live_values, dtype=float)
    if len(live_values) == 0:
        return 0.0
    # the outer edges are the min and max of the training data, a live value outside them still
    # lands in the first or the last bin. searchsorted gives the bin of every value, bincount counts
    inner_edges = np.asarray(train_edges[1:-1])
    counts = np.bincount(np.searchsorted(inner_edges, live_values), minlength=len(inner_edges) + 1)
    actual = counts / len(live_values) + PSI_EPS
    expected = 1 / (len(inner_edges) + 1) + PSI_EPS
    return float(np.sum((actual - expected) * np.log(actual / expected)))
