# this file turns raw sensor frames into one row of features per 1-second window
# the training pipeline and the api both call this, so they compute exactly the same features
import numpy as np
import polars as pl

IMU_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
VEL_COLS = ["vel_x", "vel_y", "vel_z"]
N_JOINTS = 29


def frames_table(imu, joints=None, velocity=None, time_ns=None):
    # one row per sensor frame, one column per signal
    columns = {"frame": np.arange(len(imu))}  # 0, 1, 2, ... the windows are cut by this number
    for i, name in enumerate(IMU_COLS):
        columns[name] = imu[:, i]
    if joints is not None:
        for j in range(N_JOINTS):
            # q = joint angle (rad), dq = joint speed (rad/s), tau = motor torque (Nm)
            columns[f"q_{j}"] = joints[:, j, 0]
            columns[f"dq_{j}"] = joints[:, j, 1]
            columns[f"tau_{j}"] = joints[:, j, 2]
    if velocity is not None:
        for i, name in enumerate(VEL_COLS):
            columns[name] = velocity[:, i]
    if time_ns is not None:
        # time step to the next frame in ms, to spot holes in the recording. append repeats the last
        # time stamp, so the last frame gets 0 and the column has one value per frame
        columns["dt_ms"] = np.diff(time_ns, append=time_ns[-1:]) / 1e6
    return pl.DataFrame(columns)


def imu_feature_names():
    # the 24 features of the backup model
    # loop in a loop: acc_x_mean, acc_x_std, acc_x_min, acc_x_max, acc_y_mean, ...
    return [f"{col}_{stat}" for col in IMU_COLS for stat in ["mean", "std", "min", "max"]]


def feature_names():
    # all 140 features: the imu statistics first, then four per joint
    names = imu_feature_names()
    for j in range(N_JOINTS):
        names += [f"q_{j}_mean", f"dq_{j}_absmean", f"dq_{j}_std", f"tau_{j}_std"]
    return names


def window_aggregations(frames):
    # a list of polars expressions: nothing is computed here, they run later in group_by().agg()
    aggs = []
    for col in IMU_COLS:
        c = pl.col(col)
        aggs += [
            c.mean().alias(f"{col}_mean"),
            c.std().alias(f"{col}_std"),
            c.min().alias(f"{col}_min"),
            c.max().alias(f"{col}_max"),
        ]
    if "q_0" in frames.columns:  # only when joints were given (the backup model has none)
        for j in range(N_JOINTS):
            aggs += [
                pl.col(f"q_{j}").mean().alias(f"q_{j}_mean"),
                # abs first, otherwise the swing forward and back cancels out to about 0
                pl.col(f"dq_{j}").abs().mean().alias(f"dq_{j}_absmean"),
                pl.col(f"dq_{j}").std().alias(f"dq_{j}_std"),
                pl.col(f"tau_{j}").std().alias(f"tau_{j}_std"),
            ]
    if "vel_x" in frames.columns:
        # the target: average speed in the window
        aggs += [pl.col(col).mean().alias(col) for col in VEL_COLS]
    if "dt_ms" in frames.columns:
        # biggest hole between two frames of the window (the step after the last frame is outside)
        inside = pl.col("frame") < pl.col("frame").max()  # every frame but the last of the window
        aggs.append(pl.col("dt_ms").filter(inside).max().alias("gap_ms"))
    # pl.len() = rows in the window, to drop the ones that are not full; end_frame = its last frame
    aggs += [pl.len().alias("n_frames"), pl.col("frame").max().alias("end_frame")]
    return aggs


def window_features(frames, window_frames, stride_frames):
    # windows overlap, so a frame belongs to window_frames / stride_frames windows.
    # we give each frame a copy per window and let polars group them (runs on all cores)
    # e.g. stride 100, 2 copies: frame 250 goes to window 2 (frames 200-399) and window 1 (100-299)
    copies = window_frames // stride_frames
    stacked = pl.concat(
        [frames.with_columns(window=pl.col("frame") // stride_frames - k) for k in range(copies)]
    )
    # the shifted copies give the first frames negative window numbers, those windows would start
    # before the clip
    stacked = stacked.filter(pl.col("window") >= 0)
    # group_by gives the windows in no fixed order, sort puts them back in time order
    table = stacked.group_by("window").agg(window_aggregations(frames)).sort("window")
    # the last windows at the end of a clip are not full, drop them
    table = table.filter(pl.col("n_frames") == window_frames)
    return table.drop("n_frames")


def single_window_features(imu, joints=None):
    # for the api: the request holds exactly one window
    frames = frames_table(imu, joints)
    return window_features(frames, len(imu), len(imu))  # window = stride = all frames, so one row
