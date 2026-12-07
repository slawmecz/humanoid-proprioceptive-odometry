# Running the paper's networks on the same recordings

Optional, not part of the system the pipelines and the API run. The numbers in
`results/ssio/` were produced with the paper's own code and published checkpoints, on a CPU
(about 10 seconds per run). To reproduce them:

```
git clone https://github.com/amazon-far/SSIO.git && cd SSIO
python3.12 -m venv .venv && .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch<2.14"
.venv/bin/pip install pypose "numpy<2" scipy matplotlib hydra-core omegaconf jaxtyping beartype wandb rich "huggingface_hub[cli]"
.venv/bin/hf download Open-IO/SSIO --include "humanoid/*" --local-dir ckpts
export DATA_ROOT=/path/with/humanoid_g1      # the dataset folder, named humanoid_g1
export WANDB_MODE=disabled
.venv/bin/python evaluate.py ckpts/humanoid/airio --checkpoint best_model.pt --data Config/dataset/HumanoidOdom_Test.yaml
```

The same command with `ckpts/humanoid/<run>` for `airio_full`, `ssio`, `ssio_pgd` (IMU only) and
`airio_proprio`, `ssio_proprio` with `Config/dataset/HumanoidOdom_Joints_Test.yaml` (IMU + joints).
For the unseen robot, the yaml files `newrobot_test.yaml` and `newrobot_joints_test.yaml` in this
folder are the paper's test configs with the three recordings of robot 11083.

Each run writes `eval/best_model/result.json` next to the checkpoint; those files were copied to
`results/ssio/<run>__<test set>.json`. `compare_ssio.py` reads them and adds our model under the
same metric.
