# this file reads the config for the environment we run in (dev, test, acc or prod)
# the environment comes from the APP_ENV variable, so the same code runs everywhere
import os
from pathlib import Path

import yaml

# parents[2] = two folders up from src/g1speed, the repo root where configs/ is (in the images too)
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_settings(env=None):
    env = env or os.environ.get("APP_ENV", "dev")
    with open(CONFIG_DIR / f"{env}.yaml") as f:
        return yaml.safe_load(f)  # safe_load only makes plain dicts and lists, never python objects
