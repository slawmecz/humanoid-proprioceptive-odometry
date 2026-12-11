import numpy as np

from g1speed import checks


def resting_imu(n=20):
    imu = np.zeros((n, 6))
    imu[:, 2] = checks.GRAVITY  # gravity only, no rotation
    return imu


def test_resting_robot_is_static():
    assert checks.is_static(resting_imu()) is True


def test_moving_robot_is_not_static():
    imu = resting_imu()
    imu[:, 0] = np.linspace(-8, 8, 20)  # strong changing acceleration
    assert checks.is_static(imu) is False
    turning = resting_imu()
    turning[:, 5] = 0.5  # spinning around z
    assert checks.is_static(turning) is False


def test_psi_is_zero_when_live_data_matches_training():
    edges = np.linspace(0, 1, 11).tolist()  # 11 edges = 10 bins of 0.1
    live = np.linspace(0.0005, 0.9995, 1000)  # 100 values in each of the 10 bins
    assert checks.psi(edges, live) < 0.01


def test_psi_is_large_when_live_data_moved():
    edges = np.linspace(0, 1, 11).tolist()
    assert checks.psi(edges, np.full(100, 5.0)) > 1.0  # 100 times 5.0: all in the last bin


def test_psi_of_no_data_is_zero():
    assert checks.psi(np.linspace(0, 1, 11).tolist(), []) == 0.0
