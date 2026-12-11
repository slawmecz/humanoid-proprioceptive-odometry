# this file is the http api: it takes one second of sensor data and answers with the robot speed
# start it with: uvicorn g1speed.api:create_app --factory
# (--factory: uvicorn calls create_app() to build the app, there is no ready made app object)
import json
import logging
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from g1speed import checks, features, model_store
from g1speed.settings import load_settings

log = logging.getLogger(__name__)

# prometheus metrics: Counter = only goes up, Gauge = a value that can go up and down,
# Histogram = counts the values per bucket (for p95 and medians). the list = the label names
REQUESTS = Counter("speed_requests_total", "answered predict requests", ["model", "robot"])
RESPONSES = Counter("http_responses_total", "responses by status code", ["status"])
LATENCY = Histogram("speed_request_seconds", "time to answer a predict request")
MISSING_JOINTS = Counter("speed_requests_missing_joints_total", "requests without joint data")
# buckets = the upper limits of the bins, here in m/s
PREDICTED_FORWARD = Histogram(
    "speed_predicted_forward_mps", "predicted forward speed", buckets=[-0.5, -0.2, 0, 0.2, 0.5, 1, 1.5, 2, 3]
)
INPUT_ACC_STD = Histogram(
    "speed_input_acc_std", "spread of the acceleration in the window", buckets=[0.5, 1, 2, 4, 8, 16]
)
LIVE_ERROR = Histogram(
    "speed_live_error_mps", "error against the robot's own lidar speed", buckets=[0.05, 0.1, 0.2, 0.4, 0.8]
)
SPEED_AT_REST = Gauge("speed_at_rest_mps", "predicted speed while the robot stands still", ["robot"])
# the business side: the service is a second opinion next to the lidar, so what the fleet team
# cares about is how many robots use it and how often the two opinions differ
DISAGREEMENT_MPS = 0.15  # same line as the live error alert
DISAGREEMENTS = Counter(
    "speed_disagreements_total", "answers further than 0.15 m/s from the lidar speed", ["robot"]
)
# always set to 1, the labels carry the info (grafana shows the live version from them)
MODEL_INFO = Gauge("speed_model_info", "the live model", ["version", "env"])


# pydantic checks the json body against these types, a request that does not fit gets a 422
class SpeedRequest(BaseModel):
    robot_id: str
    imu: list[list[float]]  # one row per frame: acc x y z, gyro x y z
    joints: list[list[list[float]]] | None = None  # one row per frame: 29 joints x (angle, speed, torque)
    lidar_speed: list[float] | None = None  # the robot's own estimate, when it has one


def predict_speed(model, imu, joints):
    # the backup model only needs the imu, used when the joint sensors are broken
    which = "imu" if joints is None else "full"
    row = features.single_window_features(imu, joints)
    x = row.select(model["features"][which]).to_numpy()  # same columns, same order as in training
    # one model per axis, the feature row goes back too because it is written to the request log
    return [float(m.predict(x)[0]) for m in model[which]], which, row  # [0] = the only row


LOG_LOCK = threading.Lock()  # requests are handled in threads, two of them must not mix their lines


def log_request(log_dir, record):
    # one json line per request, the monitoring job reads these later for the drift check
    log_dir.mkdir(parents=True, exist_ok=True)
    # one file per pod and hour: in kubernetes the hostname is the pod name, so pods never share a file
    name = f"{socket.gethostname()}_{datetime.now().strftime('%Y%m%d_%H')}.jsonl"
    with LOG_LOCK, open(log_dir / name, "a") as f:
        f.write(json.dumps(record) + "\n")


def create_app(settings=None):
    settings = settings or load_settings()
    app = FastAPI(title="humanoid speed api")
    # loaded once at start. a new model comes with a rolling update of the pods, not with a reload
    model = model_store.load_model(settings["model_store"])
    log_dir = Path(settings["work_dir"]) / "requests"
    MODEL_INFO.labels(version=model["version"], env=settings["env"]).set(1)
    log.info("loaded model %s for env %s", model["version"], settings["env"])

    @app.middleware("http")
    async def count_responses(request, call_next):
        # runs around every request: count the answer by status code, the error rate alert uses this
        response = await call_next(request)  # call_next runs the real endpoint
        RESPONSES.labels(status=str(response.status_code)).inc()
        return response

    @app.exception_handler(Exception)
    def count_crash(request, error):
        # a crash inside an endpoint (e.g. imu rows with 5 numbers) never comes back to count_responses
        # as an answer, it lands here. count it, so the error rate alert sees it, and answer with a 500
        RESPONSES.labels(status="500").inc()
        return Response("internal server error", status_code=500)

    @app.get("/health")  # the docker and kubernetes health checks call this
    def health():
        return {"status": "ok", "model_version": model["version"], "env": settings["env"]}

    @app.get("/metrics")
    def metrics():
        # generate_latest = all metrics as plain text in the prometheus format
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # a plain def (not async): fastapi runs it in a thread pool, so requests are answered in parallel
    @app.post("/predict")
    def predict(request: SpeedRequest):
        start = time.perf_counter()  # a precise clock for measuring durations
        imu = np.array(request.imu, dtype=np.float32)  # float32 like the training data
        joints = None if request.joints is None else np.array(request.joints, dtype=np.float32)
        speed, which, row = predict_speed(model, imu, joints)
        # a few numbers about the request and the answer, prometheus picks them up from /metrics
        REQUESTS.labels(model=which, robot=request.robot_id).inc()
        if joints is None:
            MISSING_JOINTS.inc()
        PREDICTED_FORWARD.observe(speed[0])  # speed[0] = forward (x)
        # length of the acceleration vector in every frame (norm over x y z), then its spread in the window
        INPUT_ACC_STD.observe(float(np.linalg.norm(imu[:, 0:3], axis=1).std()))
        if checks.is_static(imu):
            # a robot that stands still should get about zero, an alert watches this gauge
            SPEED_AT_REST.labels(robot=request.robot_id).set(float(np.linalg.norm(speed)))
        live_error = None
        if request.lidar_speed is not None:
            # how far apart the two speed vectors are, in m/s
            live_error = float(np.linalg.norm(np.array(speed) - np.array(request.lidar_speed)))
            LIVE_ERROR.observe(live_error)
            if live_error > DISAGREEMENT_MPS:
                DISAGREEMENTS.labels(robot=request.robot_id).inc()
        log_request(
            log_dir,
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "robot": request.robot_id,
                "model": which,
                "speed": speed,
                "live_error": live_error,
                "features": row.select(model["features"][which]).row(0, named=True),  # dict: name -> value
            },
        )
        LATENCY.observe(time.perf_counter() - start)
        log.info("robot %s model %s speed %s", request.robot_id, which, np.round(speed, 3))
        return {"speed": speed, "model": which, "model_version": model["version"]}

    return app
