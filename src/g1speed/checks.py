# this file holds the checks we run on live data without knowing the true speed:
# - is the robot standing still? (then the predicted speed should be about zero)
# - drift: do the live inputs still look like the training data? (psi)
import numpy as np

GRAVITY = 9.81  # m/s^2, what the accelerometer reads when it stands still
PSI_EPS = 1e-6  # tiny number so an empty bin never gives log(0) or a division by 0


def is_static(imu):
    # same idea as a zero velocity detector: little change in the imu signals, gravity only.
    # on the recordings about a third of the windows pass this rule, and the robot's true speed
    # in them is a few cm/s (one window reached 0.15 m/s), so a predicted speed well above that is wrong
    acc_norm = np.linalg.norm(imu[:, 0:3], axis=1)  # length of the acc vector in every frame
    gyro_norm = np.linalg.norm(imu[:, 3:6], axis=1)  # how fast it turns in every frame
    return bool(
        acc_norm.std() < 0.2  # the acceleration hardly changes (m/s^2)
        and gyro_norm.std() < 0.05  # the turning speed hardly changes (rad/s)
        and gyro_norm.mean() < 0.1  # and it hardly turns at all
        and abs(acc_norm.mean() - GRAVITY) < 0.4  # the sensor feels only gravity
    )


def psi(train_edges, live_values):
    # population stability index. the training edges are quantiles, so every bin held 10% of the
    # training data. big psi = the live data sits in other bins than the training data did
    live_values = np.asarray(live_values, dtype=float)
    if len(live_values) == 0:
        return 0.0
    # the outer edges are the min and max of the training data, a live value outside them still
    # lands in the first or the last bin. searchsorted gives the bin of every value, bincount counts
    inner_edges = np.asarray(train_edges[1:-1])  # [1:-1] drops the min and the max edge
    # minlength: the bins at the end with no live value still get a 0
    counts = np.bincount(np.searchsorted(inner_edges, live_values), minlength=len(inner_edges) + 1)
    actual = counts / len(live_values) + PSI_EPS  # share of the live values in every bin
    expected = 1 / (len(inner_edges) + 1) + PSI_EPS  # every bin held the same share of the training data
    # psi = sum over the bins of (live share - training share) * log(live share / training share)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
