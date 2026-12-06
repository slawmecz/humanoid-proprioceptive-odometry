# Humanoid proprioceptive odometry

Estimating how fast a Unitree G1 humanoid robot moves from its own body sensors (pelvis IMU and
29 joints), served as a monitored ML system: a daily training pipeline, an HTTP API on
Kubernetes, and monitoring with alerts.

Work in progress. The full description, how to run it and the results come with the final version.

## Data

Humanoid (Unitree G1) Inertial Odometry Dataset, `Open-IO/humanoid-g1-odometry` on Hugging Face,
released with Qiu et al., "SSIO: Self-Supervised Inertial Odometry", arXiv 2610.25988 (2026).
Licence CC BY 4.0. The pipeline downloads it, nothing from the dataset is stored in this repo.
